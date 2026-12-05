"""v6 Step 3: Evaluate merged DPO models (O5, O6, O7) on the exact frozen 60 unseen ObjectNav test episodes."""
import argparse
import json
import math
import os
import sys
import time
import cv2
import numpy as np

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim, yaw_to_quat, quat_to_yaw, slot_to_actions, annotate_frame
from src.harness import LocalObstacleMemory, OdomAntiLoop, MIN_CLEAR
from src.frontier_memory import FrontierMemory, draw_objectnav_overlay
from src.objectnav_env import (
    is_in_success_region,
    build_objectnav_prompt,
    compute_objectnav_metrics,
    aggregate_objectnav_metrics,
)
from src.vlm_agent import VLMAgent, parse_vlm_action

OUT_V5 = os.path.join(ROOT, "results", "v5_objectnav")
OUT_V6 = os.path.join(ROOT, "results", "v6_online_dpo")

MODEL_PATHS = {
    "O5_offline_dpo": os.path.join(OUT_V6, "models", "o5_offline_dpo_merged"),
    "O6_online_dpo_r1": os.path.join(OUT_V6, "models", "o6_online_dpo_r1_merged"),
    "O7_online_dpo_r2": os.path.join(OUT_V6, "models", "o7_online_dpo_r2_merged"),
}


def run_episode_harness_vlm(sim, group, vlm, ep, max_steps, frame_dir=None):
    cat = ep["target_category"]
    ag = sim.initialize_agent(0)
    st = ag.get_state()
    st.position = np.array(ep["start_pos"], dtype=np.float32)
    st.rotation = yaw_to_quat(math.radians(ep["start_yaw_deg"]))
    ag.set_state(st)

    geo_start = float(ep["geodesic_dist"])
    obs_mem = LocalObstacleMemory(max_frames=8)
    anti = OdomAntiLoop(cell_size=0.45)
    fmem = FrontierMemory(cell_size=0.5)

    traj = [[round(float(st.position[0]), 3), round(float(st.position[2]), 3)]]
    path_len = 0.0
    path_at_first_reach = None
    ever_in_success = False
    in_success_at_stop = False
    min_dtg = geo_start
    collisions = 0
    stopped = False
    vlm_calls = 0
    intervened_steps = 0
    step_lats = []

    if frame_dir:
        os.makedirs(frame_dir, exist_ok=True)

    for step in range(max_steps):
        obs = sim.get_sensor_observations()
        rgb = obs["rgb"][:, :, :3]
        depth = obs["depth"]
        st = ag.get_state()
        pos, yaw = st.position, quat_to_yaw(st.rotation)

        in_reg, dtg, _ = is_in_success_region(sim, pos, ep["instances"], ep["viewpoints"])
        if dtg < min_dtg:
            min_dtg = dtg
        if in_reg and not ever_in_success:
            ever_in_success = True
            path_at_first_reach = path_len

        t_step = time.time()
        clear = obs_mem.update_and_query(depth, pos, yaw)
        fmem.update(depth, pos, yaw)
        safe_slots = [s for s in (1, 2, 3, 4, 5) if clear[s] >= MIN_CLEAR]
        masked_slots, spinning = anti.get_loop_masked_slots(pos, yaw, safe_slots)
        avail_slots = [s for s in safe_slots if s not in masked_slots]
        finfo = fmem.summarize_slots(pos, yaw, clear, avail_slots)

        if len(safe_slots) < 5 or len(masked_slots) > 0:
            intervened_steps += 1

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
        raw_ans, _ = vlm.ask(vis_img, prompt)
        vlm_calls += 1
        chosen, _ = parse_vlm_action(raw_ans, valid_ids)
        step_lats.append(time.time() - t_step)

        if frame_dir:
            ann = annotate_frame(
                vis_img,
                [
                    f"{group} | {ep['episode_id']} | Target: {cat} | step={step:02d} act={chosen}",
                    f"DTG={dtg:.2f}m | Area={finfo['explored_area_m2']:.1f}m2 | coll={collisions}",
                ],
            )
            cv2.imwrite(
                os.path.join(frame_dir, f"step_{step:02d}.jpg"),
                cv2.cvtColor(ann, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 88],
            )

        anti.record(pos, yaw, chosen)

        if chosen == 0:
            stopped = True
            in_success_at_stop = in_reg
            break

        prev_pos = np.array(pos, dtype=np.float32)
        for act in slot_to_actions(chosen):
            if act == "stop":
                break
            o = sim.step(act)
            if o.get("collided", False):
                collisions += 1
        new_pos = ag.get_state().position
        path_len += float(np.linalg.norm(new_pos - prev_pos))
        traj.append([round(float(new_pos[0]), 3), round(float(new_pos[2]), 3)])

    st = ag.get_state()
    final_in_reg, final_dtg, _ = is_in_success_region(sim, st.position, ep["instances"], ep["viewpoints"])
    if final_dtg < min_dtg:
        min_dtg = final_dtg
    if final_in_reg and not ever_in_success:
        ever_in_success = True
        path_at_first_reach = path_len

    m = compute_objectnav_metrics(
        geo_start=geo_start,
        final_dtg=final_dtg,
        min_dtg=min_dtg,
        stopped=stopped,
        in_success_at_stop=in_success_at_stop,
        ever_in_success=ever_in_success,
        path_length=path_len,
        path_at_first_reach=path_at_first_reach,
        collisions=collisions,
        steps=len(step_lats),
        vlm_calls=vlm_calls,
        skipped_steps=0,
        intervened_steps=intervened_steps,
        step_latencies=step_lats,
    )
    m.update({
        "episode_id": ep["episode_id"],
        "scene_id": ep["scene_id"],
        "target_category": cat,
        "geo_start": round(geo_start, 4),
        "explored_area_m2": finfo["explored_area_m2"],
        "trajectory": traj,
    })
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=list(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--save_frames_n", type=int, default=15)
    ap.add_argument("--max_scenes", type=int, default=6)
    args = ap.parse_args()

    import torch
    torch.cuda.set_device(args.gpu)
    torch.cuda.reset_peak_memory_stats(args.gpu)
    device = f"cuda:{args.gpu}"

    ep_path = os.path.join(OUT_V5, "splits", "test_episodes_objectnav.json")
    eps = json.load(open(ep_path))["episodes"]
    out_dir = os.path.join(OUT_V6, "eval", args.group)
    os.makedirs(out_dir, exist_ok=True)
    part_path = os.path.join(out_dir, "partial_results.json")

    results = []
    peak_vram_saved = 0.0
    if os.path.exists(part_path):
        pdata = json.load(open(part_path))
        results = pdata.get("results", [])
        peak_vram_saved = float(pdata.get("peak_vram_gb", 0.0))
    done_eids = {r["episode_id"] for r in results}

    todo = [(idx, e) for idx, e in enumerate(eps) if e["episode_id"] not in done_eids]
    if not todo:
        print(f"[Eval v6 DPO] {args.group} already has all {len(results)} episodes! REMAINING_EPS=0", flush=True)
        return

    by_scene = {}
    for idx, e in todo:
        by_scene.setdefault(e["scene_id"], []).append((idx, e))
    scene_items = list(by_scene.items())[:args.max_scenes]

    mdir = MODEL_PATHS[args.group]
    print(f"[Eval v6 DPO] Group={args.group} | GPU={args.gpu} | {len(results)}/{len(eps)} done, running {len(scene_items)} scenes...", flush=True)
    vlm = VLMAgent(mdir, device=device)

    for scene_id, items in scene_items:
        sim = make_sim(
            scene_id,
            scene_dataset_cfg=items[0][1]["scene_dataset_cfg"],
            navmesh_path=items[0][1]["navmesh_path"],
            sim_gpu=-1,
        )
        for idx, ep in items:
            fdir = os.path.join(out_dir, "frames", ep["episode_id"]) if idx < args.save_frames_n else None
            r = run_episode_harness_vlm(sim, args.group, vlm, ep, int(ep.get("max_steps", 80)), frame_dir=fdir)
            results.append(r)
            print(
                f"  [{ep['episode_id']} | {ep['target_category']:12s}] AutoSR={r['autonomous_success']} "
                f"OraSR={r['oracle_stop_success']} PremStop={r['premature_stop']} SoftSPL={r['soft_spl']:.2f} "
                f"DTG={r['final_dtg']:.2f}m coll={r['collisions']} steps={r['steps']}",
                flush=True,
            )
        sim.close()
        peak_vram_saved = max(peak_vram_saved, vlm.peak_vram_gb())
        with open(part_path + ".tmp", "w") as f:
            json.dump({"results": results, "peak_vram_gb": peak_vram_saved}, f)
        os.replace(part_path + ".tmp", part_path)

    rem = len(eps) - len(results)
    print(f"[Eval v6 Chunk] {args.group}: {len(results)}/{len(eps)} done, REMAINING_EPS={rem}", flush=True)
    if rem == 0:
        results.sort(key=lambda r: r["episode_id"])
        overall = aggregate_objectnav_metrics(results, peak_vram_saved)
        by_cat = {}
        for cat in sorted(set(r["target_category"] for r in results)):
            sub = [r for r in results if r["target_category"] == cat]
            by_cat[cat] = aggregate_objectnav_metrics(sub, peak_vram_saved)

        summary = {"group": args.group, "overall": overall, "by_category": by_cat}
        with open(os.path.join(out_dir, "episodes_results.json"), "w") as f:
            json.dump(results, f, indent=2)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[Eval v6 DONE] {args.group} -> Overall: {overall}", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
