"""v6 Step 1: Closed-loop online failure mining (FP_STOP, FN_STOP, COLL_DETOUR) + matched offline DPO control builder."""
import argparse
import json
import math
import os
import random
import re
import sys
import cv2
import numpy as np

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim, yaw_to_quat, quat_to_yaw, slot_to_actions
from src.harness import LocalObstacleMemory, OdomAntiLoop, MIN_CLEAR, SLOT_ANGLES, FWD_STEP
from src.frontier_memory import FrontierMemory, draw_objectnav_overlay
from src.objectnav_env import (
    is_in_success_region,
    is_facing_target_close,
    build_objectnav_prompt,
    multi_goal_geodesic,
    horiz_dist_to_aabb,
)
from src.vlm_agent import VLMAgent, parse_vlm_action

V4_SPLITS = os.path.join(ROOT, "results", "v4_lora", "splits", "scene_splits.json")
OUT_V5 = os.path.join(ROOT, "results", "v5_objectnav")
OUT_V6 = os.path.join(ROOT, "results", "v6_online_dpo")


def verify_zero_leakage(episodes, expected_split):
    v4 = json.load(open(V4_SPLITS))
    tr, va, te = set(v4["train_scenes"]), set(v4["val_scenes"]), set(v4["unseen_test_scenes"])
    assert len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0, "Scene split leakage!"
    allowed = tr if expected_split == "train" else va
    for e in episodes:
        assert e["scene_id"] in allowed, f"Episode {e['episode_id']} scene {e['scene_id']} not in {expected_split}!"


def shortest_path_slot(sim, pos, yaw, ep, avail_slots, finfo):
    """Side-effect-free ShortestPathFollower projection onto current valid non-stop slots."""
    import habitat_sim
    in_reg, _, _ = is_in_success_region(sim, pos, ep["instances"], ep["viewpoints"])
    if in_reg:
        nearest = min(ep["instances"], key=lambda ins: horiz_dist_to_aabb(pos, ins["aabb_min"], ins["aabb_max"]))
        target_pt = nearest["center"]
    else:
        path = habitat_sim.MultiGoalShortestPath()
        path.requested_start = np.asarray(pos, dtype=np.float32)
        path.requested_ends = [np.asarray(v, dtype=np.float32) for v in ep["viewpoints"]]
        if sim.pathfinder.find_path(path) and len(path.points) >= 2:
            target_pt = path.points[-1]
            for pt in path.points[1:]:
                if math.hypot(pt[0] - pos[0], pt[2] - pos[2]) >= 0.45:
                    target_pt = pt
                    break
        else:
            return finfo["best_escape"] if not avail_slots else avail_slots[0]

    dx, dz = float(target_pt[0]) - float(pos[0]), float(target_pt[2]) - float(pos[2])
    ang = (math.atan2(-dx, -dz) - yaw + math.pi) % (2.0 * math.pi) - math.pi
    ang_deg = math.degrees(ang)
    if not avail_slots:
        return 6 if ang_deg >= 0 else 7
    if abs(ang_deg) > 75.0:
        return max(avail_slots, key=lambda s: SLOT_ANGLES[s]) if ang_deg > 0 else min(avail_slots, key=lambda s: SLOT_ANGLES[s])
    return min(avail_slots, key=lambda s: abs(SLOT_ANGLES[s] - ang_deg))


def find_clean_dtg_reducing_slot(sim, pos, yaw, dtg_before, clear, avail_slots, viewpoints, wpt_slot):
    """Pure pathfinder query (zero physics side effects): find collision-free slot that strictly reduces geodesic DTG."""
    if not avail_slots:
        return None
    pf = sim.pathfinder
    best_s = None
    best_score = (float("inf"), 1)
    for s in avail_slots:
        if clear.get(s, 0.0) < MIN_CLEAR:
            continue
        th = yaw + math.radians(SLOT_ANGLES[s])
        cand_end = np.array([
            float(pos[0]) - FWD_STEP * math.sin(th),
            float(pos[1]),
            float(pos[2]) - FWD_STEP * math.cos(th),
        ], dtype=np.float32)
        filt_end = pf.try_step(np.asarray(pos, dtype=np.float32), cand_end)
        moved = float(np.linalg.norm(filt_end - np.asarray(pos, dtype=np.float32)))
        if moved < 0.42:
            continue
        dtg_after = multi_goal_geodesic(sim, filt_end, viewpoints)
        if dtg_after < dtg_before - 0.08:
            score = (dtg_after, 0 if s == wpt_slot else 1)
            if score < best_score:
                best_score = score
                best_s = s
    return best_s


def mine_shard(round_idx, model_dir, split_tag, shard, num_shards, gpu_id, max_scenes=6):
    ep_json = os.path.join(OUT_V5, "splits", f"{split_tag}_episodes_objectnav.json")
    eps = json.load(open(ep_json))["episodes"]
    verify_zero_leakage(eps, split_tag)

    my_eps = [e for i, e in enumerate(eps) if i % num_shards == shard]
    img_root = os.path.join(OUT_V6, f"frames_r{round_idx}", split_tag)
    raw_dir = os.path.join(OUT_V6, "raw_shards")
    os.makedirs(img_root, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    out_p = os.path.join(raw_dir, f"r{round_idx}_{split_tag}_shard_{shard}.json")

    pairs = []
    ep_summaries = []
    done_eids = set()
    if os.path.exists(out_p):
        prev = json.load(open(out_p))
        pairs = prev.get("pairs", [])
        ep_summaries = prev.get("episodes", [])
        done_eids = {e["episode_id"] for e in ep_summaries}

    todo_eps = [e for e in my_eps if e["episode_id"] not in done_eids]
    if not todo_eps:
        print(f"[v6 Mine R{round_idx} {split_tag} shard {shard}] ALL {len(my_eps)} DONE! REMAINING_EPS=0", flush=True)
        return

    by_scene = {}
    for e in todo_eps:
        by_scene.setdefault(e["scene_id"], []).append(e)
    scene_items = list(by_scene.items())[:max_scenes]
    print(f"[v6 Mine R{round_idx} {split_tag} shard {shard}/{num_shards} GPU:{gpu_id}] {len(done_eids)}/{len(my_eps)} done, running {len(scene_items)} scenes...", flush=True)

    vlm = VLMAgent(model_dir, device=f"cuda:{gpu_id}")

    for scene_id, s_eps in scene_items:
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

            ep_img_dir = os.path.join(img_root, eid)
            os.makedirs(ep_img_dir, exist_ok=True)

            fn_count_ep = 0
            cd_count_ep = 0
            seen_cd_cells = set()
            auto_succ = 0
            prem_stop = 0
            ep_colls = 0

            for step in range(max_steps):
                obs = sim.get_sensor_observations()
                rgb = obs["rgb"][:, :, :3]
                depth = obs["depth"]
                st = ag.get_state()
                pos = np.array(st.position, dtype=np.float32)
                yaw = quat_to_yaw(st.rotation)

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

                raw_ans, _ = vlm.ask(overlay, prompt)
                chosen, _ = parse_vlm_action(raw_ans, valid_ids)

                in_reg_before, dtg_before, _ = is_in_success_region(sim, pos, ep["instances"], ep["viewpoints"])
                facing_close = is_facing_target_close(pos, yaw, ep["instances"], max_dist=2.4, half_fov_deg=60.0)
                wpt_slot = shortest_path_slot(sim, pos, yaw, ep, avail_slots, finfo)
                clean_red_slot = find_clean_dtg_reducing_slot(
                    sim, pos, yaw, dtg_before, clear, avail_slots, ep["viewpoints"], wpt_slot
                )

                def save_frame():
                    p = os.path.join(ep_img_dir, f"step_{step:02d}.jpg")
                    if not os.path.exists(p):
                        cv2.imwrite(p, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    return p

                if chosen == 0:
                    if in_reg_before:
                        auto_succ = 1
                    else:
                        prem_stop = 1
                        y_exp = clean_red_slot if clean_red_slot is not None else wpt_slot
                        if y_exp != 0 and y_exp in valid_ids:
                            pairs.append({
                                "round": round_idx,
                                "split": split_tag,
                                "episode_id": eid,
                                "scene_id": scene_id,
                                "category": cat,
                                "step": step,
                                "image": save_frame(),
                                "prompt": prompt,
                                "y_chosen": str(y_exp),
                                "y_rejected": "0",
                                "failure_type": "FP_STOP",
                                "weight": 2.0,
                                "dtg": round(dtg_before, 3),
                            })
                    break

                if in_reg_before and facing_close and chosen != 0 and fn_count_ep < 3:
                    pairs.append({
                        "round": round_idx,
                        "split": split_tag,
                        "episode_id": eid,
                        "scene_id": scene_id,
                        "category": cat,
                        "step": step,
                        "image": save_frame(),
                        "prompt": prompt,
                        "y_chosen": "0",
                        "y_rejected": str(chosen),
                        "failure_type": "FN_STOP",
                        "weight": 1.5,
                        "dtg": round(dtg_before, 3),
                    })
                    fn_count_ep += 1

                anti.record(pos, yaw, chosen)
                step_coll = False
                for act in slot_to_actions(chosen):
                    if act == "stop":
                        break
                    o = sim.step(act)
                    if o.get("collided", False):
                        step_coll = True
                        ep_colls += 1

                if not (in_reg_before and facing_close) and clean_red_slot is not None and clean_red_slot != chosen:
                    new_pos = ag.get_state().position
                    dtg_after = multi_goal_geodesic(sim, new_pos, ep["viewpoints"])
                    cell_key = (int(math.floor(pos[0] / 0.6)), int(math.floor(pos[2] / 0.6)), chosen)
                    if (step_coll or (dtg_after - dtg_before) > 0.20) and cd_count_ep < 3 and cell_key not in seen_cd_cells:
                        seen_cd_cells.add(cell_key)
                        pairs.append({
                            "round": round_idx,
                            "split": split_tag,
                            "episode_id": eid,
                            "scene_id": scene_id,
                            "category": cat,
                            "step": step,
                            "image": save_frame(),
                            "prompt": prompt,
                            "y_chosen": str(clean_red_slot),
                            "y_rejected": str(chosen),
                            "failure_type": "COLL_DETOUR",
                            "weight": 1.0,
                            "dtg": round(dtg_before, 3),
                        })
                        cd_count_ep += 1

            ep_summaries.append({
                "episode_id": eid,
                "auto_succ": auto_succ,
                "prem_stop": prem_stop,
                "collisions": ep_colls,
            })
            print(f"  [R{round_idx}-{split_tag} {eid} | {cat:12s}] succ={auto_succ} prem={prem_stop} coll={ep_colls} mined_total={len(pairs)}", flush=True)
        sim.close()
        with open(out_p + ".tmp", "w") as f:
            json.dump({"pairs": pairs, "episodes": ep_summaries}, f)
        os.replace(out_p + ".tmp", out_p)

    rem = len(my_eps) - len(ep_summaries)
    print(f"[v6 Mine R{round_idx} {split_tag} shard {shard}] Saved {len(pairs)} pairs ({len(ep_summaries)}/{len(my_eps)} eps) REMAINING_EPS={rem}", flush=True)


def parse_valid_options_from_prompt(prompt):
    opts = []
    in_opts = False
    for line in prompt.splitlines():
        if line.strip() == "Options:":
            in_opts = True
            continue
        if in_opts:
            m = re.match(r"^(\d):", line.strip())
            if m:
                opts.append(m.group(1))
    return opts


def build_offline_dpo_control(target_train_n, target_val_n, seed=42):
    rng = random.Random(seed)
    for split_tag, target_n in [("train", target_train_n), ("val", target_val_n)]:
        sft_path = os.path.join(OUT_V5, f"{split_tag}_sft.jsonl")
        sft_items = [json.loads(line) for line in open(sft_path) if line.strip()]
        candidates = []
        for it in sft_items:
            opts = parse_valid_options_from_prompt(it["prompt"])
            wrong = [o for o in opts if o != str(it["label"])]
            if wrong:
                candidates.append((it, wrong))
        rng.shuffle(candidates)
        chosen_slice = candidates[:min(target_n, len(candidates))]
        while len(chosen_slice) < target_n and candidates:
            chosen_slice.append(candidates[len(chosen_slice) % len(candidates)])

        out_jsonl = os.path.join(OUT_V6, f"offline_{split_tag}_dpo.jsonl")
        with open(out_jsonl, "w") as f:
            for it, wrong in chosen_slice:
                y_rej = rng.choice(wrong)
                rec = {
                    "round": 0,
                    "split": split_tag,
                    "episode_id": it["episode_id"],
                    "scene_id": it["scene_id"],
                    "category": it["category"],
                    "step": it["step"],
                    "image": it["image"],
                    "prompt": it["prompt"],
                    "y_chosen": str(it["label"]),
                    "y_rejected": str(y_rej),
                    "failure_type": "OFFLINE_RANDOM",
                    "weight": 1.0,
                }
                f.write(json.dumps(rec) + "\n")
        print(f"[Offline DPO Control-{split_tag}] Saved {len(chosen_slice)} matched pairs to {out_jsonl}", flush=True)


def finalize_round(round_idx, num_shards):
    raw_dir = os.path.join(OUT_V6, "raw_shards")
    stats_path = os.path.join(OUT_V6, "online_mining_stats.json")
    all_stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}

    r_stats = {}
    for split_tag in ("train", "val"):
        merged_pairs = []
        merged_eps = []
        for sh in range(num_shards):
            p = os.path.join(raw_dir, f"r{round_idx}_{split_tag}_shard_{sh}.json")
            d = json.load(open(p))
            merged_pairs.extend(d["pairs"])
            merged_eps.extend(d["episodes"])

        out_jsonl = os.path.join(OUT_V6, f"r{round_idx}_{split_tag}_dpo.jsonl")
        with open(out_jsonl, "w") as f:
            for item in merged_pairs:
                f.write(json.dumps(item) + "\n")

        by_type = {"FP_STOP": 0, "FN_STOP": 0, "COLL_DETOUR": 0}
        for item in merged_pairs:
            by_type[item["failure_type"]] = by_type.get(item["failure_type"], 0) + 1
        tot = max(len(merged_pairs), 1)
        r_stats[split_tag] = {
            "num_rollouts": len(merged_eps),
            "rollout_auto_sr_pct": round(100.0 * sum(e["auto_succ"] for e in merged_eps) / max(len(merged_eps), 1), 2),
            "rollout_premature_stop_pct": round(100.0 * sum(e["prem_stop"] for e in merged_eps) / max(len(merged_eps), 1), 2),
            "rollout_mean_collisions": round(sum(e["collisions"] for e in merged_eps) / max(len(merged_eps), 1), 2),
            "total_pairs": len(merged_pairs),
            "counts_by_type": by_type,
            "pct_by_type": {k: round(100.0 * v / tot, 2) for k, v in by_type.items()},
        }
        print(f"[Finalize R{round_idx}-{split_tag}] Rollout SR={r_stats[split_tag]['rollout_auto_sr_pct']}% PremStop={r_stats[split_tag]['rollout_premature_stop_pct']}% | Pairs={len(merged_pairs)}: {by_type}", flush=True)

    all_stats[f"round_{round_idx}"] = r_stats
    with open(stats_path, "w") as f:
        json.dump(all_stats, f, indent=2)

    if round_idx == 1:
        build_offline_dpo_control(
            target_train_n=r_stats["train"]["total_pairs"],
            target_val_n=r_stats["val"]["total_pairs"],
            seed=42,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mine", "finalize"], required=True)
    ap.add_argument("--round", type=int, choices=[1, 2], required=True)
    ap.add_argument("--model_dir", type=str, default="")
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=2)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max_scenes", type=int, default=6)
    args = ap.parse_args()

    if args.mode == "mine":
        mine_shard(args.round, args.model_dir, args.split, args.shard, args.num_shards, args.gpu, args.max_scenes)
    else:
        finalize_round(args.round, args.num_shards)
    sys.stdout.flush()
    os._exit(0)
