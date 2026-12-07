"""v10 Part A1: Chunked collector for 600-720 stratified fixed closed-loop probe states across 6 geodesic distance bins."""
import argparse
import glob
import json
import math
import os
import pickle
import random
import sys
import cv2
import numpy as np

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim, yaw_to_quat, quat_to_yaw, slot_to_actions
from src.harness import LocalObstacleMemory, OdomAntiLoop, MIN_CLEAR
from src.frontier_memory import FrontierMemory, draw_objectnav_overlay
from src.objectnav_env import is_in_success_region, build_objectnav_prompt
from src.vlm_agent import VLMAgent, parse_vlm_action

OUT_V5 = os.path.join(ROOT, "results", "v5_objectnav")
OUT_V6 = os.path.join(ROOT, "results", "v6_online_dpo")
OUT_V10 = os.path.join(ROOT, "results", "v10_mechanism_stats")
SHARD_DIR = os.path.join(OUT_V10, "probe_shards")
IMG_DIR = os.path.join(OUT_V10, "probe_imgs")
os.makedirs(SHARD_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

SOURCE_MODELS = {
    "O7_online_dpo_r2": os.path.join(OUT_V6, "models", "o7_online_dpo_r2_merged"),
    "O6_online_dpo_r1": os.path.join(OUT_V6, "models", "o6_online_dpo_r1_merged"),
    "O4_sft_v5": os.path.join(OUT_V6, "models", "sft_v5_merged"),
}


def assign_bin(dtg, is_succ):
    if is_succ:
        return 0
    if dtg <= 1.0:
        return 1
    if dtg <= 2.0:
        return 2
    if dtg <= 4.0:
        return 3
    if dtg <= 6.0:
        return 4
    return 5


def run_collect(source_name, chunk_idx, scenes_per_chunk, gpu):
    import torch
    torch.cuda.set_device(gpu)
    device = f"cuda:{gpu}"

    eps = json.load(open(os.path.join(OUT_V5, "splits", "test_episodes_objectnav.json")))["episodes"]
    by_scene = {}
    for ep in eps:
        by_scene.setdefault(ep["scene_id"], []).append(ep)
    scene_list = list(by_scene.items())
    sub = scene_list[chunk_idx * scenes_per_chunk : (chunk_idx + 1) * scenes_per_chunk]
    if not sub:
        return

    out_pkl = os.path.join(SHARD_DIR, f"shard_{source_name}_c{chunk_idx}.pkl")
    if os.path.exists(out_pkl):
        print(f"[Probe Shard] {out_pkl} already exists, skipping.", flush=True)
        return

    print(f"[Probe Shard] {source_name} chunk={chunk_idx} ({len(sub)} scenes) on {device}...", flush=True)
    vlm = VLMAgent(SOURCE_MODELS[source_name], device=device)
    collected = []
    seen_keys = set()

    for scene_id, items in sub:
        sim = make_sim(
            scene_id,
            scene_dataset_cfg=items[0]["scene_dataset_cfg"],
            navmesh_path=items[0]["navmesh_path"],
            sim_gpu=-1,
        )
        for ep in items:
            cat = ep["target_category"]
            ag = sim.initialize_agent(0)
            st = ag.get_state()
            st.position = np.array(ep["start_pos"], dtype=np.float32)
            st.rotation = yaw_to_quat(math.radians(ep["start_yaw_deg"]))
            ag.set_state(st)

            obs_mem = LocalObstacleMemory(max_frames=8)
            anti = OdomAntiLoop(cell_size=0.45)
            fmem = FrontierMemory(cell_size=0.5)

            for step in range(int(ep.get("max_steps", 80))):
                obs = sim.get_sensor_observations()
                rgb, depth = obs["rgb"][:, :, :3], obs["depth"]
                st = ag.get_state()
                pos, yaw = st.position, quat_to_yaw(st.rotation)
                in_reg, dtg, _ = is_in_success_region(sim, pos, ep["instances"], ep["viewpoints"])
                if not np.isfinite(dtg):
                    dtg = 12.0

                clear = obs_mem.update_and_query(depth, pos, yaw)
                fmem.update(depth, pos, yaw)
                safe_slots = [s for s in (1, 2, 3, 4, 5) if clear[s] >= MIN_CLEAR]
                masked_slots, spinning = anti.get_loop_masked_slots(pos, yaw, safe_slots)
                avail_slots = [s for s in safe_slots if s not in masked_slots]
                finfo = fmem.summarize_slots(pos, yaw, clear, avail_slots)

                vis_img = draw_objectnav_overlay(rgb, clear, safe_slots, masked_slots, finfo["frontier_slots"])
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
                dedup_key = (ep["episode_id"], round(float(pos[0]) * 4), round(float(pos[2]) * 4), int(round(math.degrees(yaw) / 30.0)))
                b = assign_bin(dtg, in_reg)
                if dedup_key not in seen_keys and (b in (0, 1) or step % 2 == 0):
                    seen_keys.add(dedup_key)
                    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    if ok:
                        collected.append({
                            "dedup_key": dedup_key,
                            "episode_id": ep["episode_id"],
                            "scene_id": ep["scene_id"],
                            "category": cat,
                            "source_policy": source_name,
                            "step": step,
                            "geodesic_dist": round(float(dtg), 4),
                            "is_success_zone": int(bool(in_reg)),
                            "y_true_stop": int(bool(in_reg)),
                            "dist_bin": b,
                            "valid_actions": valid_ids,
                            "prompt": prompt,
                            "jpg_bytes": jpg.tobytes(),
                        })

                raw_ans, _ = vlm.ask(vis_img, prompt)
                chosen, _ = parse_vlm_action(raw_ans, valid_ids)
                anti.record(pos, yaw, chosen)
                if chosen == 0:
                    break
                for act in slot_to_actions(chosen):
                    if act == "stop":
                        break
                    sim.step(act)
        sim.close()

    with open(out_pkl, "wb") as f:
        pickle.dump(collected, f)
    print(f"[Probe Shard DONE] {out_pkl}: {len(collected)} candidate states", flush=True)


def run_finalize(target_per_bin=120):
    pools = {b: [] for b in range(6)}
    seen = set()
    for p in sorted(glob.glob(os.path.join(SHARD_DIR, "shard_*.pkl"))):
        for it in pickle.load(open(p, "rb")):
            dk = it.pop("dedup_key")
            if dk in seen:
                continue
            seen.add(dk)
            pools[it["dist_bin"]].append(it)

    rng = random.Random(42)
    selected = []
    for b in range(6):
        cand = pools[b]
        rng.shuffle(cand)
        take = cand[:target_per_bin]
        selected.extend(take)
        print(f"  Bin {b}: available={len(cand)} -> selected={len(take)}", flush=True)

    jsonl_path = os.path.join(OUT_V10, "fixed_probe_states.jsonl")
    with open(jsonl_path, "w") as f:
        for idx, item in enumerate(selected):
            sid = f"probe_{idx:04d}"
            img_path = os.path.join(IMG_DIR, f"{sid}.jpg")
            with open(img_path, "wb") as imf:
                imf.write(item.pop("jpg_bytes"))
            item["state_id"] = sid
            item["image_path"] = img_path
            f.write(json.dumps(item) + "\n")
    print(f"[Probe Finalize DONE] Saved {len(selected)} fixed states to {jsonl_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["collect", "finalize"], required=True)
    ap.add_argument("--source", choices=list(SOURCE_MODELS.keys()), default="O7_online_dpo_r2")
    ap.add_argument("--chunk_idx", type=int, default=0)
    ap.add_argument("--scenes_per_chunk", type=int, default=10)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--target_per_bin", type=int, default=120)
    args = ap.parse_args()

    if args.mode == "collect":
        run_collect(args.source, args.chunk_idx, args.scenes_per_chunk, args.gpu)
    else:
        run_finalize(args.target_per_bin)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
