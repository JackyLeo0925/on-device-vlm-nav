"""Stage 4: Fair 5-group benchmark (90 fixed episodes) + Depth-Noise Stress Test (60 unseen episodes)."""
import argparse, json, math, os, sys, time
import numpy as np
import cv2

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import (
    make_sim, geodesic_dist, yaw_to_quat, quat_to_yaw,
    goal_polar, slot_to_actions, inject_depth_noise, annotate_frame
)
from src.harness import LocalObstacleMemory, OdomAntiLoop, draw_harness_overlay, MIN_CLEAR
from src.vlm_agent import VLMAgent, build_vlm_prompt, parse_vlm_action
from src.geom_baseline import PureGeometricAgent
from src.metrics import compute_episode_metrics, aggregate_group_metrics

OUT_V4 = f"{ROOT}/results/v4_lora"
GROUPS = ["G0_geom_baseline", "G1_3B_free", "G2_3B_harness", "G3_7B_harness", "G4_3B_harness_lora"]


def run_single_episode(sim, group, vlm, geom_agent, ep, max_steps, noisy_depth, frame_dir):
    use_harness = group in ("G2_3B_harness", "G3_7B_harness", "G4_3B_harness_lora")
    ag = sim.initialize_agent(0)
    st = ag.get_state()
    st.position = np.array(ep["start_pos"], dtype=np.float32)
    st.rotation = yaw_to_quat(math.radians(ep["start_yaw_deg"]))
    ag.set_state(st)

    goal = np.array(ep["goal_pos"], dtype=np.float32)
    geo_start = float(ep["geodesic_dist"])
    obs = sim.get_sensor_observations()

    odom = OdomAntiLoop(cell_size=0.45)
    obs_mem = LocalObstacleMemory(max_frames=8)
    if geom_agent:
        geom_agent.reset()
    p0 = np.array(ag.get_state().position, dtype=np.float64)
    y0 = quat_to_yaw(ag.get_state().rotation)
    odom.record(p0, y0, None)

    traj = [[round(float(p0[0]), 3), round(float(p0[1]), 3), round(float(p0[2]), 3), round(math.degrees(y0), 1)]]
    min_geo = geo_start
    path_len = 0.0
    path_at_first_reach = 0.0 if geo_start < 1.0 else None
    n_coll, vlm_calls, skipped, intervened = 0, 0, 0, 0
    step_lats = []
    stopped = False
    last_slot, last_coll, consec_skips = None, False, 0
    noise_rng = np.random.default_rng(abs(hash(ep["episode_id"])) % (2**31))

    for step in range(max_steps):
        t0 = time.time()
        rgb = obs["rgb"][..., :3].copy()
        depth = inject_depth_noise(obs["depth"], noise_rng, 0.05, 0.10) if noisy_depth else obs["depth"]
        cst = ag.get_state()
        cpos = np.array(cst.position, dtype=np.float64)
        cyaw = quat_to_yaw(cst.rotation)
        dist_e, ang = goal_polar(cst, goal)

        if group == "G0_geom_baseline":
            slot_id, raw, dt, interv = geom_agent.act(depth, dist_e, ang, cpos, cyaw)
            vis = rgb
            intervened += int(interv)
        else:
            if use_harness:
                clear = obs_mem.update_and_query(depth, cpos, cyaw)
                safe_slots = [s for s in (1, 2, 3, 4, 5) if clear[s] >= MIN_CLEAR]
                masked, spinning = odom.get_loop_masked_slots(cpos, cyaw, safe_slots) if (safe_slots and dist_e > 1.25) else ([], False)
                avail_slots = [s for s in safe_slots if s not in masked]
                vis = draw_harness_overlay(rgb, clear, safe_slots, masked)
                step_interv = (len(safe_slots) < 5) or bool(masked)
            else:
                clear, safe_slots, masked, spinning, avail_slots = {}, [1, 2, 3, 4, 5], [], False, [1, 2, 3, 4, 5]
                vis = rgb
                step_interv = False

            can_skip = (
                use_harness and step > 0 and last_slot == 3 and (not last_coll)
                and consec_skips < 2 and (3 in avail_slots)
                and clear.get(3, 0) > 1.5 and clear.get(2, 0) > 0.72 and clear.get(4, 0) > 0.72
                and dist_e > 1.45 and abs(ang) <= 45.0
                and odom.projected_visits(cpos, cyaw, 3) < 2
            )
            if can_skip:
                slot_id, raw, dt = 3, "SKIP(3)", time.time() - t0
                skipped += 1
                consec_skips += 1
                step_interv = True
            else:
                prompt, valid_ids = build_vlm_prompt(use_harness, dist_e, ang, clear, avail_slots, masked, spinning)
                raw, dt = vlm.ask(vis, prompt)
                slot_id, _ = parse_vlm_action(raw, valid_ids)
                vlm_calls += 1
                consec_skips = 0
            intervened += int(step_interv)

        step_lats.append(dt)
        seq = slot_to_actions(slot_id)
        coll = False
        if seq == ["stop"]:
            stopped = True
        else:
            for act in seq:
                o = sim.step(act)
                coll |= bool(o.get("collided", False))
            obs = o

        nst = ag.get_state()
        npos = np.array(nst.position, dtype=np.float64)
        nyaw = quat_to_yaw(nst.rotation)
        path_len += float(np.hypot(npos[0] - cpos[0], npos[2] - cpos[2]))
        geo_after = geodesic_dist(sim, npos, goal)
        if geo_after < min_geo:
            min_geo = geo_after
        if path_at_first_reach is None and geo_after < 1.0:
            path_at_first_reach = path_len

        n_coll += int(coll)
        last_slot, last_coll = slot_id, coll
        odom.record(npos, nyaw, slot_id)
        traj.append([round(float(npos[0]), 3), round(float(npos[1]), 3), round(float(npos[2]), 3), round(math.degrees(nyaw), 1)])

        if frame_dir:
            ann = annotate_frame(vis, [
                f"{ep['episode_id']} | {group} | st {step:02d} | dist_e {dist_e:.2f}m @ {ang:+.0f}deg",
                f"act:{slot_id} ({raw[:14]}) | coll:{coll} | geo:{geo_after:.2f}m | {dt*1000:.0f}ms"
            ])
            cv2.imwrite(os.path.join(frame_dir, f"st_{step:02d}.jpg"), cv2.cvtColor(ann, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        if stopped:
            break

    final_geo = geodesic_dist(sim, ag.get_state().position, goal)
    m = compute_episode_metrics(
        geo_start, final_geo, min_geo, stopped, path_len, path_at_first_reach,
        n_coll, len(step_lats), vlm_calls, skipped, intervened, step_lats
    )
    m.update({
        "episode_id": ep["episode_id"], "domain": ep["domain"], "scene_id": ep["scene_id"],
        "geo_start": round(geo_start, 4), "stopped": int(stopped), "trajectory": traj
    })
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=GROUPS, required=True)
    ap.add_argument("--noise", action="store_true", help="Run noisy depth stress test on 60 ReplicaCAD unseen eps")
    ap.add_argument("--max_steps", type=int, default=60)
    args = ap.parse_args()

    rcad_eps = json.load(open(f"{OUT_V4}/splits/test_episodes_replicacad.json"))["episodes"]
    cd_eps = [] if args.noise else json.load(open(f"{OUT_V4}/splits/test_episodes_crossdomain.json"))["episodes"]
    all_eps = rcad_eps + cd_eps

    vlm, geom = None, None
    if args.group == "G0_geom_baseline":
        geom = PureGeometricAgent()
        peak_vram = 0.0
    else:
        mdir = f"{ROOT}/models/Qwen2.5-VL-7B-Instruct" if args.group == "G3_7B_harness" else f"{ROOT}/models/Qwen2.5-VL-3B-Instruct"
        ldir = f"{OUT_V4}/checkpoints/best_lora" if args.group == "G4_3B_harness_lora" else None
        vlm = VLMAgent(mdir, lora_dir=ldir, device="cuda:0")

    tag = f"{args.group}_noise" if args.noise else args.group
    out_dir = os.path.join(OUT_V4, "eval", tag)
    os.makedirs(out_dir, exist_ok=True)

    # Save frames for first 8 rcad + first 8 cd episodes for qualitative plots
    keep_frame_ids = set([e["episode_id"] for e in rcad_eps[:10]] + [e["episode_id"] for e in cd_eps[:10]])

    by_scene = {}
    for e in all_eps:
        by_scene.setdefault((e["scene_id"], e["scene_dataset_cfg"], e["navmesh_path"]), []).append(e)

    results = []
    for (sc_id, ds_cfg, nav_p), s_eps in by_scene.items():
        sim = make_sim(sc_id, ds_cfg, nav_p, sim_gpu=-1)
        for ep in s_eps:
            fdir = os.path.join(out_dir, "frames", ep["episode_id"]) if (not args.noise and ep["episode_id"] in keep_frame_ids) else None
            if fdir:
                os.makedirs(fdir, exist_ok=True)
            r = run_single_episode(sim, args.group, vlm, geom, ep, args.max_steps, args.noise, fdir)
            results.append(r)
            print(f"[{tag}] {r['episode_id']} ({r['domain']}) autoSR={r['autonomous_success']} oraSR={r['oracle_stop_success']} "
                  f"fin={r['final_geo']:.2f} coll={r['collisions']} steps={r['steps']}", flush=True)
        sim.close()

    results.sort(key=lambda x: x["episode_id"])
    peak_vram = vlm.peak_vram_gb() if vlm else 0.0
    rc_sub = [r for r in results if r["domain"] == "replicacad"]
    cd_sub = [r for r in results if r["domain"] == "cross_domain"]
    summ = {
        "group": args.group, "noisy_depth": args.noise,
        "overall": aggregate_group_metrics(results, peak_vram),
        "replicacad_unseen": aggregate_group_metrics(rc_sub, peak_vram),
        "cross_domain": aggregate_group_metrics(cd_sub, peak_vram) if cd_sub else {},
    }
    json.dump(results, open(os.path.join(out_dir, "episodes_results.json"), "w"), indent=2)
    json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    print(f"[{tag}] DONE summary={json.dumps(summ['replicacad_unseen'])}", flush=True)


if __name__ == "__main__":
    main()
