"""Stage 2: Collect 7B+Harness teacher rollouts on Train (180) & Val (30), filter & label terminal STOP."""
import argparse, json, math, os, sys
import numpy as np
import cv2

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim, geodesic_dist, yaw_to_quat, quat_to_yaw, goal_polar, slot_to_actions
from src.harness import LocalObstacleMemory, OdomAntiLoop, draw_harness_overlay, MIN_CLEAR
from src.vlm_agent import VLMAgent, build_vlm_prompt, parse_vlm_action

OUT_V4 = f"{ROOT}/results/v4_lora"
MODEL_7B = f"{ROOT}/models/Qwen2.5-VL-7B-Instruct"


def collect_shard(split_tag, episodes_json, max_steps, shard, num_shards):
    eps = json.load(open(episodes_json))["episodes"]
    my_eps = [e for i, e in enumerate(eps) if i % num_shards == shard]
    print(f"[Teacher-{split_tag} shard {shard}/{num_shards}] {len(my_eps)} episodes", flush=True)

    vlm = VLMAgent(MODEL_7B, device="cuda:0")
    img_root = os.path.join(OUT_V4, "teacher_frames", split_tag)
    os.makedirs(img_root, exist_ok=True)

    by_scene = {}
    for e in my_eps:
        by_scene.setdefault(e["scene_id"], []).append(e)

    raw_trajs = []
    for scene_id, s_eps in by_scene.items():
        sim = make_sim(scene_id, s_eps[0]["scene_dataset_cfg"], s_eps[0]["navmesh_path"], sim_gpu=-1)
        for ep in s_eps:
            ag = sim.initialize_agent(0)
            st = ag.get_state()
            st.position = np.array(ep["start_pos"], dtype=np.float32)
            st.rotation = yaw_to_quat(math.radians(ep["start_yaw_deg"]))
            ag.set_state(st)
            goal = np.array(ep["goal_pos"], dtype=np.float32)
            obs = sim.get_sensor_observations()

            odom = OdomAntiLoop(cell_size=0.45)
            obs_mem = LocalObstacleMemory(max_frames=8)
            p0 = np.array(ag.get_state().position, dtype=np.float64)
            odom.record(p0, quat_to_yaw(ag.get_state().rotation), None)

            ep_img_dir = os.path.join(img_root, ep["episode_id"])
            os.makedirs(ep_img_dir, exist_ok=True)

            steps_rec = []
            n_coll = 0
            reached = False

            for step in range(max_steps + 1):
                rgb = obs["rgb"][..., :3].copy()
                depth = obs["depth"]
                cst = ag.get_state()
                cpos = np.array(cst.position, dtype=np.float64)
                cyaw = quat_to_yaw(cst.rotation)
                cur_geo = geodesic_dist(sim, cpos, goal)
                dist_e, ang = goal_polar(cst, goal)

                clear = obs_mem.update_and_query(depth, cpos, cyaw)
                safe_slots = [s for s in (1, 2, 3, 4, 5) if clear[s] >= MIN_CLEAR]
                masked, spinning = odom.get_loop_masked_slots(cpos, cyaw, safe_slots) if (safe_slots and dist_e > 1.25) else ([], False)
                avail_slots = [s for s in safe_slots if s not in masked]

                vis = draw_harness_overlay(rgb, clear, safe_slots, masked)
                prompt, valid_ids = build_vlm_prompt(True, dist_e, ang, clear, avail_slots, masked, spinning)

                # First state entering < 1.0 m geodesic: assign supervised STOP ("0") and truncate!
                if cur_geo < 1.0:
                    img_path = os.path.join(ep_img_dir, f"st_{step:02d}.jpg")
                    cv2.imwrite(img_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    steps_rec.append({
                        "step": step, "image": img_path, "prompt": prompt,
                        "action": "0", "geo": round(cur_geo, 4), "dist_e": round(dist_e, 4), "coll_after": False
                    })
                    reached = True
                    break

                if step == max_steps:
                    break

                raw_ans, _ = vlm.ask(vis, prompt)
                slot_id, _ = parse_vlm_action(raw_ans, valid_ids)
                if slot_id == 0:
                    # Premature stop by teacher before 1.0m -> failed rollout, abort
                    break

                img_path = os.path.join(ep_img_dir, f"st_{step:02d}.jpg")
                cv2.imwrite(img_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

                coll = False
                for act in slot_to_actions(slot_id):
                    o = sim.step(act)
                    coll |= bool(o.get("collided", False))
                obs = o
                n_coll += int(coll)
                odom.record(ag.get_state().position, quat_to_yaw(ag.get_state().rotation), slot_id)

                steps_rec.append({
                    "step": step, "image": img_path, "prompt": prompt,
                    "action": str(slot_id), "geo": round(cur_geo, 4), "dist_e": round(dist_e, 4), "coll_after": coll
                })

            keep = bool(reached and n_coll <= 3)
            raw_trajs.append({
                "episode_id": ep["episode_id"], "scene_id": scene_id,
                "reached_1m": reached, "collisions": n_coll, "kept": keep,
                "num_steps": len(steps_rec), "samples": steps_rec if keep else []
            })
            print(f"[{split_tag} s{shard}] {ep['episode_id']} reached={reached} coll={n_coll} kept={keep} steps={len(steps_rec)}", flush=True)
        sim.close()

    out_file = os.path.join(OUT_V4, f"raw_teacher_{split_tag}_s{shard}.json")
    json.dump(raw_trajs, open(out_file, "w"), indent=2)
    print(f"Saved {out_file}", flush=True)


def finalize_dataset(num_shards):
    stats = {}
    for split_tag, total_expected in [("train", 180), ("val", 30)]:
        all_tr = []
        for s in range(num_shards):
            p = os.path.join(OUT_V4, f"raw_teacher_{split_tag}_s{s}.json")
            all_tr.extend(json.load(open(p)))
        all_tr.sort(key=lambda x: x["episode_id"])
        assert len(all_tr) == total_expected, f"{split_tag}: expected {total_expected}, got {len(all_tr)}"

        kept_tr = [t for t in all_tr if t["kept"]]
        reached_tr = [t for t in all_tr if t["reached_1m"]]
        jsonl_path = os.path.join(OUT_V4, f"{split_tag}_lora.jsonl")
        act_dist = {}
        n_samples = 0
        with open(jsonl_path, "w") as f:
            for t in kept_tr:
                for sm in t["samples"]:
                    # Drop single step that directly collided so student only imitates clean transitions
                    if sm["coll_after"] and sm["action"] != "0":
                        continue
                    rec = {"episode_id": t["episode_id"], "step": sm["step"],
                           "image": sm["image"], "prompt": sm["prompt"], "label": sm["action"]}
                    f.write(json.dumps(rec) + "\n")
                    act_dist[sm["action"]] = act_dist.get(sm["action"], 0) + 1
                    n_samples += 1

        stats[split_tag] = {
            "rollouts_collected": len(all_tr),
            "rollouts_reached_1m": len(reached_tr),
            "rollouts_kept_clean": len(kept_tr),
            "pass_rate_pct": round(100.0 * len(kept_tr) / len(all_tr), 2),
            "total_step_samples": n_samples,
            "action_distribution": dict(sorted(act_dist.items())),
        }
        print(f"Finalized {split_tag}: {stats[split_tag]}", flush=True)

    json.dump(stats, open(os.path.join(OUT_V4, "data_stats.json"), "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["collect", "finalize"], required=True)
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=60)
    args = ap.parse_args()
    if args.mode == "collect":
        ep_json = os.path.join(OUT_V4, "splits", f"{args.split}_episodes_replicacad.json")
        collect_shard(args.split, ep_json, args.max_steps, args.shard, args.num_shards)
    else:
        finalize_dataset(args.num_shards)
