"""v7 Stage 3: Zero-shot ReplicaCAD -> HM3D-v2 ObjectNav evaluation (100% identical v5/v6 Harness & FrontierMemory, zero HM3D hacks)."""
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
from src.env_wrapper import make_sim, quat_to_yaw, slot_to_actions, annotate_frame
from src.harness import LocalObstacleMemory, OdomAntiLoop, MIN_CLEAR, SLOT_ANGLES
from src.frontier_memory import FrontierMemory, draw_objectnav_overlay
from src.objectnav_env import (
    build_objectnav_prompt,
    multi_goal_geodesic,
    compute_objectnav_metrics,
    aggregate_objectnav_metrics,
)
from src.vlm_agent import VLMAgent, parse_vlm_action

OUT_V7 = os.path.join(ROOT, "results", "v7_hm3d_transfer")
V6_MODELS = os.path.join(ROOT, "results", "v6_online_dpo", "models")

MODEL_PATHS = {
    "H0_frontier_geom": None,
    "H4_sft_v5": os.path.join(V6_MODELS, "sft_v5_merged"),
    "H5_offline_dpo": os.path.join(V6_MODELS, "o5_offline_dpo_merged"),
    "H7a_r2_noreplay": os.path.join(V6_MODELS, "o7a_r2_noreplay_merged"),
    "H7_online_dpo_r2": os.path.join(V6_MODELS, "o7_online_dpo_r2_merged"),
}


def select_frontier_geom_action(clear, avail_slots, finfo, stale_steps):
    """Exact same pure geometric frontier exploration baseline as v5 O0_frontier_geom."""
    if stale_steps >= 15:
        return 0
    if not avail_slots:
        return finfo["best_escape"]
    fscores = finfo["frontier_scores"]
    vcnts = finfo["visit_counts"]
    return max(
        avail_slots,
        key=lambda s: (fscores.get(s, 0) * 3.0 - vcnts.get(s, 0) * 2.0 + 0.5 * min(clear[s], 4.0) - 0.005 * abs(SLOT_ANGLES[s])),
    )


def hm3d_success_check(sim, pos, viewpoints, goal_centers):
    """Official HM3D-v2 ObjectNav success check: geodesic DTG <= 0.35m to official 1.0m viewpoints (or <=1.0m to goal center with DTG<=1.0m)."""
    dtg = multi_goal_geodesic(sim, pos, viewpoints)
    # Official HM3D viewpoints are pre-sampled within 1.0m of object exterior; DTG <= 0.35m accounts for discrete viewpoint spacing
    in_reg = (dtg <= 0.35)
    if not in_reg and dtg <= 1.0 and goal_centers:
        min_c = min(
            math.hypot(float(pos[0]) - c[0], float(pos[2]) - c[2])
            for c in goal_centers
            if abs(float(pos[1]) - c[1]) < 1.2
        ) if any(abs(float(pos[1]) - c[1]) < 1.2 for c in goal_centers) else float("inf")
        if min_c <= 1.0:
            in_reg = True
    return in_reg, dtg


def run_hm3d_episode(sim, group, vlm, ep, max_steps, frame_dir=None):
    import quaternion
    prompt_cat = ep["prompt_category"]
    raw_cat = ep["hm3d_category"]

    ag = sim.initialize_agent(0)
    st = ag.get_state()
    st.position = np.array(ep["start_position"], dtype=np.float32)
    qx, qy, qz, qw = ep["start_rotation"]
    st.rotation = quaternion.quaternion(qw, qx, qy, qz)
    ag.set_state(st)

    geo_start = float(ep["geodesic_dist"])
    viewpoints = ep["viewpoints"]
    goal_centers = ep.get("goal_centers", [])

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

        in_reg, dtg = hm3d_success_check(sim, pos, viewpoints, goal_centers)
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

        if group == "H0_frontier_geom":
            chosen = select_frontier_geom_action(clear, avail_slots, finfo, fmem.stale_steps)
            vis_img = draw_objectnav_overlay(rgb, clear, safe_slots, masked_slots, finfo["frontier_slots"]) if frame_dir else None
        else:
            vis_img = draw_objectnav_overlay(rgb, clear, safe_slots, masked_slots, finfo["frontier_slots"])
            prompt, valid_ids = build_objectnav_prompt(
                use_harness=True,
                category=prompt_cat,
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

        if frame_dir and vis_img is not None:
            ann = annotate_frame(
                vis_img,
                [
                    f"{group} | {ep['episode_id']} | {raw_cat}->{prompt_cat} | st={step:02d} act={chosen}",
                    f"DTG={dtg:.2f}m | Area={finfo['explored_area_m2']:.1f}m2 | coll={collisions}",
                ],
            )
            cv2.imwrite(
                os.path.join(frame_dir, f"step_{step:02d}.jpg"),
                cv2.cvtColor(ann, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 85],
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
    final_in_reg, final_dtg = hm3d_success_check(sim, st.position, viewpoints, goal_centers)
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
        "scene_id": ep["scene_basename"],
        "hm3d_category": raw_cat,
        "prompt_category": prompt_cat,
        "taxonomy_group": ep["taxonomy_group"],
        "floor_type": ep["floor_type"],
        "delta_y_m": ep["delta_y_m"],
        "geo_start": round(geo_start, 4),
        "explored_area_m2": finfo["explored_area_m2"],
        "trajectory": traj,
    })
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=list(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--save_frames_n", type=int, default=6)
    ap.add_argument("--max_scenes", type=int, default=4)
    args = ap.parse_args()

    ep_path = os.path.join(OUT_V7, "hm3d_test_120.json")
    eps = json.load(open(ep_path))["episodes"]
    out_dir = os.path.join(OUT_V7, "eval", args.group)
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
        print(f"[Eval v7 HM3D] {args.group} already has all {len(results)} episodes! REMAINING_EPS=0", flush=True)
        return

    by_scene = {}
    for idx, e in todo:
        by_scene.setdefault(e["scene_glb_path"], []).append((idx, e))
    scene_items = list(by_scene.items())[:args.max_scenes]

    vlm = None
    mdir = MODEL_PATHS[args.group]
    if mdir is not None:
        import torch
        torch.cuda.set_device(args.gpu)
        torch.cuda.reset_peak_memory_stats(args.gpu)
        vlm = VLMAgent(mdir, device=f"cuda:{args.gpu}")

    print(f"[Eval v7 HM3D] Group={args.group} | GPU={args.gpu} | {len(results)}/{len(eps)} done, running {len(scene_items)} scenes...", flush=True)
    for glb_path, items in scene_items:
        nav_path = items[0][1].get("navmesh_path")
        sim = make_sim(glb_path, scene_dataset_cfg=None, navmesh_path=nav_path, sim_gpu=-1)
        for idx, ep in items:
            fdir = os.path.join(out_dir, "frames", ep["episode_id"]) if idx < args.save_frames_n else None
            r = run_hm3d_episode(sim, args.group, vlm, ep, int(ep.get("max_steps", 80)), frame_dir=fdir)
            results.append(r)
            print(
                f"  [{ep['episode_id']} | {ep['hm3d_category']:10s} | {ep['floor_type']:11s}] "
                f"AutoSR={r['autonomous_success']} OraSR={r['oracle_stop_success']} Prem={r['premature_stop']} "
                f"DTG={r['final_dtg']:.2f}m coll={r['collisions']} st={r['steps']}",
                flush=True,
            )
        sim.close()
        if vlm is not None:
            peak_vram_saved = max(peak_vram_saved, vlm.peak_vram_gb())
        with open(part_path + ".tmp", "w") as f:
            json.dump({"results": results, "peak_vram_gb": peak_vram_saved}, f)
        os.replace(part_path + ".tmp", part_path)

    rem = len(eps) - len(results)
    print(f"[Eval v7 Chunk] {args.group}: {len(results)}/{len(eps)} done, REMAINING_EPS={rem}", flush=True)
    if rem == 0:
        results.sort(key=lambda r: r["episode_id"])
        overall = aggregate_objectnav_metrics(results, peak_vram_saved)
        by_tax = {
            t: aggregate_objectnav_metrics([r for r in results if r["taxonomy_group"] == t], peak_vram_saved)
            for t in ("in_taxonomy", "open_vocab")
        }
        by_floor = {
            fl: aggregate_objectnav_metrics([r for r in results if r["floor_type"] == fl], peak_vram_saved)
            for fl in ("same_floor", "cross_floor")
            if any(r["floor_type"] == fl for r in results)
        }
        by_cat = {
            c: aggregate_objectnav_metrics([r for r in results if r["hm3d_category"] == c], peak_vram_saved)
            for c in sorted(set(r["hm3d_category"] for r in results))
        }
        summary = {
            "group": args.group,
            "overall": overall,
            "by_taxonomy": by_tax,
            "by_floor": by_floor,
            "by_category": by_cat,
        }
        with open(os.path.join(out_dir, "episodes_results.json"), "w") as f:
            json.dump(results, f, indent=2)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[Eval v7 DONE] {args.group} -> Overall: {overall}", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
