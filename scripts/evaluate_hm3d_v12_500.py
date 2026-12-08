"""v12 Part A2: Evaluate H4, H5, H7 on 500 HM3D-v2 episodes (36 houses, max_steps=250, 'TV' prompt, strict official viewpoint <=0.35m)."""
import argparse
import json
import os
import sys
import time
import numpy as np

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim, quat_to_yaw, slot_to_actions
from src.harness import LocalObstacleMemory, OdomAntiLoop, MIN_CLEAR
from src.frontier_memory import FrontierMemory, draw_objectnav_overlay
from src.objectnav_env import (
    build_objectnav_prompt,
    multi_goal_geodesic,
    compute_objectnav_metrics,
    aggregate_objectnav_metrics,
)
from src.vlm_agent import VLMAgent, parse_vlm_action

OUT_V12 = os.path.join(ROOT, "results", "v12_hm3d500_vlfm")
V6_MODELS = os.path.join(ROOT, "results", "v6_online_dpo", "models")

MODEL_PATHS = {
    "H4_sft_v5_500": os.path.join(V6_MODELS, "sft_v5_merged"),
    "H5_offline_dpo_500": os.path.join(V6_MODELS, "o5_offline_dpo_merged"),
    "H7_online_dpo_r2_500": os.path.join(V6_MODELS, "o7_online_dpo_r2_merged"),
}


def run_ep_strict(sim, vlm, ep, max_steps=250):
    import quaternion
    raw_cat = ep["hm3d_category"]
    prompt_cat = "TV" if raw_cat == "tv_monitor" else ep["prompt_category"]

    ag = sim.initialize_agent(0)
    st = ag.get_state()
    st.position = np.array(ep["start_position"], dtype=np.float32)
    qx, qy, qz, qw = ep["start_rotation"]
    st.rotation = quaternion.quaternion(qw, qx, qy, qz)
    ag.set_state(st)

    geo_start = float(ep["geodesic_dist"])
    viewpoints = ep["viewpoints"]

    obs_mem = LocalObstacleMemory(max_frames=8)
    anti = OdomAntiLoop(cell_size=0.45)
    fmem = FrontierMemory(cell_size=0.5)

    path_len = 0.0
    path_at_first_reach = None
    first_reach_step = None
    ever_in_success = False
    in_success_at_stop = False
    min_dtg = geo_start
    collisions = 0
    stopped = False
    vlm_calls = 0
    intervened_steps = 0
    step_lats = []

    for step in range(max_steps):
        obs = sim.get_sensor_observations()
        rgb, depth = obs["rgb"][:, :, :3], obs["depth"]
        st = ag.get_state()
        pos, yaw = st.position, quat_to_yaw(st.rotation)

        # Strict official Habitat viewpoint criterion (<= 0.35m, ZERO custom goal_center fallback)
        dtg = multi_goal_geodesic(sim, pos, viewpoints)
        in_reg = (dtg <= 0.35)
        if dtg < min_dtg:
            min_dtg = dtg
        if in_reg and not ever_in_success:
            ever_in_success = True
            path_at_first_reach = path_len
            first_reach_step = step + 1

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

    st = ag.get_state()
    final_dtg = multi_goal_geodesic(sim, st.position, viewpoints)
    final_in_reg = (final_dtg <= 0.35)
    if final_dtg < min_dtg:
        min_dtg = final_dtg
    if final_in_reg and not ever_in_success:
        ever_in_success = True
        path_at_first_reach = path_len
        first_reach_step = len(step_lats)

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
        "stopped": bool(stopped),
        "first_reach_step": first_reach_step,
    })
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=list(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=250)
    ap.add_argument("--max_scenes", type=int, default=2)
    args = ap.parse_args()

    eps = json.load(open(os.path.join(OUT_V12, "hm3d_test_500.json")))["episodes"]
    out_dir = os.path.join(OUT_V12, "eval", args.group)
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
        print(f"[Eval v12-500] {args.group} already has all {len(results)} episodes! REMAINING_EPS=0", flush=True)
        return

    by_scene = {}
    for idx, e in todo:
        by_scene.setdefault(e["scene_glb_path"], []).append((idx, e))
    scene_items = list(by_scene.items())[:args.max_scenes]

    import torch
    torch.cuda.set_device(args.gpu)
    torch.cuda.reset_peak_memory_stats(args.gpu)
    vlm = VLMAgent(MODEL_PATHS[args.group], device=f"cuda:{args.gpu}")

    print(f"[Eval v12-500] Group={args.group} | GPU={args.gpu} | {len(results)}/{len(eps)} done, running {len(scene_items)} scenes...", flush=True)
    for glb_path, items in scene_items:
        nav_path = items[0][1].get("navmesh_path")
        sim = make_sim(glb_path, scene_dataset_cfg=None, navmesh_path=nav_path, sim_gpu=-1)
        for idx, ep in items:
            r = run_ep_strict(sim, vlm, ep, args.max_steps)
            results.append(r)
            if True or len(results) == len(eps):
                peak_vram_saved = max(peak_vram_saved, vlm.peak_vram_gb())
                with open(part_path + ".tmp", "w") as f:
                    json.dump({"results": results, "peak_vram_gb": peak_vram_saved}, f)
                os.replace(part_path + ".tmp", part_path)
            if len(results) % 10 == 0 or len(results) == len(eps):
                cur_sr = 100.0 * sum(int(x["autonomous_success"]) for x in results) / len(results)
                print(f"  [{args.group} | {len(results):3d}/500 | running AutoSR={cur_sr:.1f}%] last={ep['episode_id']} ({ep['hm3d_category']}) SR={r['autonomous_success']} st={r['steps']}", flush=True)
        sim.close()
        peak_vram_saved = max(peak_vram_saved, vlm.peak_vram_gb())
        with open(part_path + ".tmp", "w") as f:
            json.dump({"results": results, "peak_vram_gb": peak_vram_saved}, f)
        os.replace(part_path + ".tmp", part_path)

    rem = len(eps) - len(results)
    print(f"[Eval v12-500 Chunk] {args.group}: {len(results)}/{len(eps)} done, REMAINING_EPS={rem}", flush=True)
    if rem == 0:
        results.sort(key=lambda r: r["episode_id"])
        overall = aggregate_objectnav_metrics(results, peak_vram_saved)
        by_tax = {t: aggregate_objectnav_metrics([r for r in results if r["taxonomy_group"] == t], peak_vram_saved) for t in ("in_taxonomy", "open_vocab")}
        by_floor = {fl: aggregate_objectnav_metrics([r for r in results if r["floor_type"] == fl], peak_vram_saved) for fl in ("same_floor", "cross_floor")}
        by_cat = {c: aggregate_objectnav_metrics([r for r in results if r["hm3d_category"] == c], peak_vram_saved) for c in sorted(set(r["hm3d_category"] for r in results))}
        summary = {"group": args.group, "max_steps": args.max_steps, "overall": overall, "by_taxonomy": by_tax, "by_floor": by_floor, "by_category": by_cat}
        with open(os.path.join(out_dir, "episodes_results.json"), "w") as f:
            json.dump(results, f, indent=2)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[Eval v12-500 DONE] {args.group} -> Overall: {overall}", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
