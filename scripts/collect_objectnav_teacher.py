"""Stage 2 (v5 ObjectNav): Collect 7B+Harness+Frontier teacher rollouts on Train/Val, filter & optionally supplement with ShortestPathFollower if <100 clean 7B trajectories."""
import argparse
import json
import math
import os
import sys
import cv2
import numpy as np

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim, yaw_to_quat, quat_to_yaw, slot_to_actions
from src.harness import LocalObstacleMemory, OdomAntiLoop, MIN_CLEAR, SLOT_ANGLES
from src.frontier_memory import FrontierMemory, draw_objectnav_overlay
from src.objectnav_env import (
    is_in_success_region,
    is_facing_target_close,
    build_objectnav_prompt,
    horiz_dist_to_aabb,
)
from src.vlm_agent import VLMAgent, parse_vlm_action

OUT_V5 = os.path.join(ROOT, "results", "v5_objectnav")
MODEL_7B = os.path.join(ROOT, "models", "Qwen2.5-VL-7B-Instruct")


def best_slot_toward_point(pos, yaw, target_pt, avail_slots):
    """Project a local waypoint direction onto the nearest available harness slot (1..5 or 6/7 escape)."""
    dx = float(target_pt[0]) - float(pos[0])
    dz = float(target_pt[2]) - float(pos[2])
    ang = math.atan2(-dx, -dz) - yaw
    ang = (ang + math.pi) % (2.0 * math.pi) - math.pi
    ang_deg = math.degrees(ang)
    if not avail_slots:
        return 6 if ang_deg >= 0 else 7
    if abs(ang_deg) > 75.0:
        # Need sharp turn: pick extreme left/right open slot or escape
        return max(avail_slots, key=lambda s: SLOT_ANGLES[s]) if ang_deg > 0 else min(avail_slots, key=lambda s: SLOT_ANGLES[s])
    return min(avail_slots, key=lambda s: abs(SLOT_ANGLES[s] - ang_deg))


def collect_7b_shard(split_tag, episodes_json, shard, num_shards, gpu_id):
    eps = json.load(open(episodes_json))["episodes"]
    my_eps = [e for i, e in enumerate(eps) if i % num_shards == shard]
    print(f"[ObjNav Teacher-{split_tag} shard {shard}/{num_shards} GPU:{gpu_id}] {len(my_eps)} episodes", flush=True)

    vlm = VLMAgent(MODEL_7B, device=f"cuda:{gpu_id}")
    img_root = os.path.join(OUT_V5, "teacher_frames", split_tag)
    os.makedirs(img_root, exist_ok=True)
    raw_dir = os.path.join(OUT_V5, "teacher_raw")
    os.makedirs(raw_dir, exist_ok=True)

    by_scene = {}
    for e in my_eps:
        by_scene.setdefault(e["scene_id"], []).append(e)

    raw_trajs = []
    for scene_id, s_eps in by_scene.items():
        sim = make_sim(
            scene_id,
            scene_dataset_cfg=s_eps[0]["scene_dataset_cfg"],
            navmesh_path=s_eps[0]["navmesh_path"],
            sim_gpu=-1,
        )
        for ep in s_eps:
            eid = ep["episode_id"]
            cat = ep["target_category"]
            max_steps = int(ep.get("max_steps", 80))
            ag = sim.initialize_agent(0)
            st = ag.get_state()
            st.position = np.array(ep["start_pos"], dtype=np.float32)
            st.rotation = yaw_to_quat(math.radians(ep["start_yaw_deg"]))
            ag.set_state(st)

            obs_mem = LocalObstacleMemory(max_frames=8)
            anti = OdomAntiLoop(cell_size=0.45)
            fmem = FrontierMemory(cell_size=0.5)
            collisions = 0
            reached = False
            steps_log = []

            ep_img_dir = os.path.join(img_root, eid)
            os.makedirs(ep_img_dir, exist_ok=True)

            for step in range(max_steps):
                obs = sim.get_sensor_observations()
                rgb = obs["rgb"][:, :, :3]
                depth = obs["depth"]
                st = ag.get_state()
                pos, yaw = st.position, quat_to_yaw(st.rotation)

                clear = obs_mem.update_and_query(depth, pos, yaw)
                fmem.update(depth, pos, yaw)
                safe_slots = [s for s in (1, 2, 3, 4, 5) if clear[s] >= MIN_CLEAR]
                masked_slots, spinning = anti.get_loop_masked_slots(pos, yaw, safe_slots)
                avail_slots = [s for s in safe_slots if s not in masked_slots]
                finfo = fmem.summarize_slots(pos, yaw, clear, avail_slots)

                overlay = draw_objectnav_overlay(rgb, clear, safe_slots, masked_slots, finfo["frontier_slots"])
                prompt, valid_ids = build_objectnav_prompt(
                    use_harness=True,
                    category=cat,
                    clear=clear,
                    avail_slots=avail_slots,
                    masked_slots=masked_slots,
                    spinning=spinning,
                    frontier_info=finfo,
                    step_idx=step,
                )

                in_reg, dtg, min_box = is_in_success_region(sim, pos, ep["instances"], ep["viewpoints"])
                facing_close = is_facing_target_close(pos, yaw, ep["instances"], max_dist=2.4, half_fov_deg=60.0)

                img_path = os.path.join(ep_img_dir, f"step_{step:02d}.jpg")
                cv2.imwrite(img_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

                if in_reg and facing_close:
                    reached = True
                    steps_log.append({"step": step, "image": img_path, "prompt": prompt, "label": "0", "dtg": round(dtg, 3)})
                    break

                raw_ans, _ = vlm.ask(overlay, prompt)
                chosen, _ = parse_vlm_action(raw_ans, valid_ids)

                # If 7B prematurely chose 0 outside success region, don't break rollout; pick best frontier slot to continue exploring
                if chosen == 0:
                    if in_reg:
                        reached = True
                        steps_log.append({"step": step, "image": img_path, "prompt": prompt, "label": "0", "dtg": round(dtg, 3)})
                        break
                    # Override premature stop during teacher exploration with frontier slot
                    if avail_slots:
                        chosen = max(avail_slots, key=lambda s: (finfo["frontier_scores"].get(s, 0), clear[s]))
                    else:
                        chosen = finfo["best_escape"]

                steps_log.append({"step": step, "image": img_path, "prompt": prompt, "label": str(chosen), "dtg": round(dtg, 3)})
                anti.record(pos, yaw, chosen)

                for act in slot_to_actions(chosen):
                    if act == "stop":
                        break
                    o = sim.step(act)
                    if o.get("collided", False):
                        collisions += 1

            raw_trajs.append({
                "episode_id": eid,
                "scene_id": scene_id,
                "target_category": cat,
                "source": "7B_teacher",
                "reached": reached,
                "collisions": collisions,
                "num_steps": len(steps_log),
                "steps": steps_log,
            })
            print(f"  [{eid} | {cat:12s}] reached={reached} steps={len(steps_log)} coll={collisions}", flush=True)
        sim.close()

    out_path = os.path.join(raw_dir, f"{split_tag}_shard_{shard}.json")
    with open(out_path, "w") as f:
        json.dump(raw_trajs, f)
    print(f"[ObjNav Teacher-{split_tag} shard {shard}] Saved {len(raw_trajs)} trajs to {out_path}", flush=True)


def collect_shortest_path_expert(episodes_list, split_tag, max_needed):
    """Collect clean ShortestPathFollower trajectories projected onto the exact same 6-action Harness + Frontier UI (Train/Val fallback only)."""
    import habitat_sim
    img_root = os.path.join(OUT_V5, "expert_frames", split_tag)
    os.makedirs(img_root, exist_ok=True)

    by_scene = {}
    for e in episodes_list:
        by_scene.setdefault(e["scene_id"], []).append(e)

    trajs = []
    for scene_id, s_eps in by_scene.items():
        if len(trajs) >= max_needed:
            break
        sim = make_sim(
            scene_id,
            scene_dataset_cfg=s_eps[0]["scene_dataset_cfg"],
            navmesh_path=s_eps[0]["navmesh_path"],
            sim_gpu=-1,
        )
        for ep in s_eps:
            if len(trajs) >= max_needed:
                break
            eid = ep["episode_id"]
            cat = ep["target_category"]
            max_steps = int(ep.get("max_steps", 80))
            ag = sim.initialize_agent(0)
            st = ag.get_state()
            st.position = np.array(ep["start_pos"], dtype=np.float32)
            st.rotation = yaw_to_quat(math.radians(ep["start_yaw_deg"]))
            ag.set_state(st)

            obs_mem = LocalObstacleMemory(max_frames=8)
            anti = OdomAntiLoop(cell_size=0.45)
            fmem = FrontierMemory(cell_size=0.5)
            collisions = 0
            reached = False
            steps_log = []

            ep_img_dir = os.path.join(img_root, eid)
            os.makedirs(ep_img_dir, exist_ok=True)

            for step in range(max_steps):
                obs = sim.get_sensor_observations()
                rgb = obs["rgb"][:, :, :3]
                depth = obs["depth"]
                st = ag.get_state()
                pos, yaw = st.position, quat_to_yaw(st.rotation)

                clear = obs_mem.update_and_query(depth, pos, yaw)
                fmem.update(depth, pos, yaw)
                safe_slots = [s for s in (1, 2, 3, 4, 5) if clear[s] >= MIN_CLEAR]
                masked_slots, spinning = anti.get_loop_masked_slots(pos, yaw, safe_slots)
                avail_slots = [s for s in safe_slots if s not in masked_slots]
                finfo = fmem.summarize_slots(pos, yaw, clear, avail_slots)

                overlay = draw_objectnav_overlay(rgb, clear, safe_slots, masked_slots, finfo["frontier_slots"])
                prompt, valid_ids = build_objectnav_prompt(
                    use_harness=True,
                    category=cat,
                    clear=clear,
                    avail_slots=avail_slots,
                    masked_slots=masked_slots,
                    spinning=spinning,
                    frontier_info=finfo,
                    step_idx=step,
                )

                in_reg, dtg, min_box = is_in_success_region(sim, pos, ep["instances"], ep["viewpoints"])
                facing_close = is_facing_target_close(pos, yaw, ep["instances"], max_dist=2.4, half_fov_deg=60.0)

                img_path = os.path.join(ep_img_dir, f"step_{step:02d}.jpg")
                cv2.imwrite(img_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

                if in_reg and facing_close:
                    reached = True
                    steps_log.append({"step": step, "image": img_path, "prompt": prompt, "label": "0", "dtg": round(dtg, 3)})
                    break

                # If inside success region but not facing target yet, turn toward nearest instance center
                if in_reg:
                    nearest_inst = min(ep["instances"], key=lambda ins: horiz_dist_to_aabb(pos, ins["aabb_min"], ins["aabb_max"]))
                    c = nearest_inst["center"]
                    dx, dz = c[0] - float(pos[0]), c[2] - float(pos[2])
                    ang = (math.atan2(-dx, -dz) - yaw + math.pi) % (2.0 * math.pi) - math.pi
                    ang_deg = math.degrees(ang)
                    if not avail_slots:
                        chosen = 6 if ang_deg >= 0 else 7
                    else:
                        chosen = best_slot_toward_point(pos, yaw, c, avail_slots)
                else:
                    # Query MultiGoalShortestPath next waypoint
                    path = habitat_sim.MultiGoalShortestPath()
                    path.requested_start = np.asarray(pos, dtype=np.float32)
                    path.requested_ends = [np.asarray(v, dtype=np.float32) for v in ep["viewpoints"]]
                    if sim.pathfinder.find_path(path) and len(path.points) >= 2:
                        # Pick first waypoint >= 0.45m away
                        wpt = path.points[-1]
                        for pt in path.points[1:]:
                            if math.hypot(pt[0] - pos[0], pt[2] - pos[2]) >= 0.45:
                                wpt = pt
                                break
                        chosen = best_slot_toward_point(pos, yaw, wpt, avail_slots)
                    else:
                        chosen = finfo["best_escape"] if not avail_slots else avail_slots[0]

                if chosen not in valid_ids:
                    chosen = valid_ids[1] if len(valid_ids) > 1 else valid_ids[0]

                steps_log.append({"step": step, "image": img_path, "prompt": prompt, "label": str(chosen), "dtg": round(dtg, 3)})
                anti.record(pos, yaw, chosen)

                for act in slot_to_actions(chosen):
                    if act == "stop":
                        break
                    o = sim.step(act)
                    if o.get("collided", False):
                        collisions += 1

            if reached and collisions <= 5 and len(steps_log) >= 2:
                trajs.append({
                    "episode_id": eid,
                    "scene_id": scene_id,
                    "target_category": cat,
                    "source": "shortest_path_expert",
                    "reached": True,
                    "collisions": collisions,
                    "num_steps": len(steps_log),
                    "steps": steps_log,
                })
        sim.close()

    print(f"[ShortestPath Expert-{split_tag}] Collected {len(trajs)} clean fallback trajectories", flush=True)
    return trajs


def finalize(num_shards, max_coll=5, target_train_total=150, target_val_total=24):
    raw_dir = os.path.join(OUT_V5, "teacher_raw")
    split_dir = os.path.join(OUT_V5, "splits")
    stats = {}

    for split_tag, target_total, ep_file in [
        ("train", target_train_total, os.path.join(split_dir, "train_episodes_objectnav.json")),
        ("val", target_val_total, os.path.join(split_dir, "val_episodes_objectnav.json")),
    ]:
        all_raw = []
        for sh in range(num_shards):
            p = os.path.join(raw_dir, f"{split_tag}_shard_{sh}.json")
            if os.path.exists(p):
                all_raw.extend(json.load(open(p)))

        reached_7b = [t for t in all_raw if t["reached"]]
        clean_7b = [t for t in reached_7b if t["collisions"] <= max_coll and len(t["steps"]) >= 2]
        clean_ids = {t["episode_id"] for t in clean_7b}

        expert_trajs = []
        min_7b_threshold = 100 if split_tag == "train" else 15
        if len(clean_7b) < min_7b_threshold:
            all_eps = json.load(open(ep_file))["episodes"]
            missing_eps = [e for e in all_eps if e["episode_id"] not in clean_ids]
            needed = max(0, target_total - len(clean_7b))
            print(f"[Finalize-{split_tag}] Clean 7B={len(clean_7b)} < {min_7b_threshold}; supplementing up to {needed} from ShortestPathFollower...", flush=True)
            expert_trajs = collect_shortest_path_expert(missing_eps, split_tag, max_needed=needed)

        final_trajs = clean_7b + expert_trajs
        samples = []
        act_dist = {}
        cat_dist = {}
        for t in final_trajs:
            cat_dist[t["target_category"]] = cat_dist.get(t["target_category"], 0) + 1
            for s in t["steps"]:
                lbl = str(s["label"])
                act_dist[lbl] = act_dist.get(lbl, 0) + 1
                samples.append({
                    "episode_id": t["episode_id"],
                    "scene_id": t["scene_id"],
                    "category": t["target_category"],
                    "source": t["source"],
                    "step": s["step"],
                    "image": s["image"],
                    "prompt": s["prompt"],
                    "label": lbl,
                })

        out_jsonl = os.path.join(OUT_V5, f"{split_tag}_sft.jsonl")
        with open(out_jsonl, "w") as f:
            for item in samples:
                f.write(json.dumps(item) + "\n")

        n_7b = len(clean_7b)
        n_exp = len(expert_trajs)
        n_tot = len(final_trajs)
        s_7b = sum(len(t["steps"]) for t in clean_7b)
        s_exp = sum(len(t["steps"]) for t in expert_trajs)
        stats[split_tag] = {
            "rollouts_7b_attempted": len(all_raw),
            "rollouts_7b_reached": len(reached_7b),
            "rollouts_7b_kept_clean": n_7b,
            "rollouts_shortest_path_added": n_exp,
            "total_clean_trajectories": n_tot,
            "pct_7b_trajectories": round(100.0 * n_7b / max(n_tot, 1), 2),
            "pct_shortest_path_trajectories": round(100.0 * n_exp / max(n_tot, 1), 2),
            "steps_7b": s_7b,
            "steps_shortest_path": s_exp,
            "total_step_samples": len(samples),
            "action_distribution": dict(sorted(act_dist.items())),
            "category_distribution": dict(sorted(cat_dist.items())),
        }
        print(f"[Finalize-{split_tag}] Total={n_tot} (7B={n_7b} [{stats[split_tag]['pct_7b_trajectories']}%], Expert={n_exp} [{stats[split_tag]['pct_shortest_path_trajectories']}%]) | steps={len(samples)} | acts={stats[split_tag]['action_distribution']}", flush=True)

    with open(os.path.join(OUT_V5, "data_stats_v5.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("[Stage 2] Saved data_stats_v5.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["collect", "finalize"], required=True)
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=2)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "collect":
        ep_json = os.path.join(OUT_V5, "splits", f"{args.split}_episodes_objectnav.json")
        collect_7b_shard(args.split, ep_json, args.shard, args.num_shards, args.gpu)
    else:
        finalize(args.num_shards)
