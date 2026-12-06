"""v9 Clean Single-GPU Zero-Concurrency Latency Benchmark for B1_vlmnav_7b & B2_frontier_owlv2 (5 warmup + 20 timed steps)."""
import gc
import json
import os
import sys
import time
import numpy as np

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim, quat_to_yaw, slot_to_actions
from src.harness import LocalObstacleMemory, OdomAntiLoop, MIN_CLEAR
from src.frontier_memory import FrontierMemory
from src.objectnav_env import CATEGORY_DISPLAY
from src.vlm_agent import VLMAgent, parse_vlm_action
from scripts.evaluate_v9_baselines import (
    MODEL_7B, MODEL_OWLV2, OWLv2Detector,
    draw_vlmnav_markers, build_vlmnav_prompt, choose_owlv2_action,
)

OUT_V7 = os.path.join(ROOT, "results", "v7_hm3d_transfer")
OUT_V9 = os.path.join(ROOT, "results", "v9_external_baselines")


def bench_one(group, ep, gpu=0):
    import torch
    import quaternion
    torch.cuda.set_device(gpu)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(gpu)
    device = f"cuda:{gpu}"

    agent = VLMAgent(MODEL_7B, device=device) if group == "B1_vlmnav_7b" else OWLv2Detector(MODEL_OWLV2, device=device)
    sim = make_sim(ep["scene_glb_path"], scene_dataset_cfg=None, navmesh_path=ep.get("navmesh_path"), sim_gpu=-1)
    ag = sim.initialize_agent(0)
    st = ag.get_state()
    st.position = np.array(ep["start_position"], dtype=np.float32)
    qx, qy, qz, qw = ep["start_rotation"]
    st.rotation = quaternion.quaternion(qw, qx, qy, qz)
    ag.set_state(st)

    raw_cat = ep["hm3d_category"]
    prompt_cat = "TV" if raw_cat == "tv_monitor" else ep["prompt_category"]
    target_name = CATEGORY_DISPLAY.get(prompt_cat, prompt_cat)

    obs_mem = LocalObstacleMemory(max_frames=8)
    anti = OdomAntiLoop(cell_size=0.45)
    fmem = FrontierMemory(cell_size=0.5)

    step_lats, model_lats = [], []
    for step in range(25):
        obs = sim.get_sensor_observations()
        rgb, depth = obs["rgb"][:, :, :3], obs["depth"]
        st = ag.get_state()
        pos, yaw = st.position, quat_to_yaw(st.rotation)

        torch.cuda.synchronize(gpu)
        t0 = time.time()
        clear = obs_mem.update_and_query(depth, pos, yaw)
        safe_slots = [s for s in (1, 2, 3, 4, 5) if clear[s] >= MIN_CLEAR]
        masked_slots, spinning = anti.get_loop_masked_slots(pos, yaw, safe_slots)
        avail_slots = [s for s in safe_slots if s not in masked_slots]

        if group == "B1_vlmnav_7b":
            vis_img = draw_vlmnav_markers(rgb, avail_slots, clear)
            prompt, valid_ids = build_vlmnav_prompt(target_name, avail_slots)
            torch.cuda.synchronize(gpu)
            tm0 = time.time()
            raw_ans, _ = agent.ask(vis_img, prompt)
            torch.cuda.synchronize(gpu)
            tm = time.time() - tm0
            chosen, _ = parse_vlm_action(raw_ans, valid_ids)
        else:
            fmem.update(depth, pos, yaw)
            finfo = fmem.summarize_slots(pos, yaw, clear, avail_slots)
            torch.cuda.synchronize(gpu)
            tm0 = time.time()
            det = agent.detect(rgb, target_name)
            torch.cuda.synchronize(gpu)
            tm = time.time() - tm0
            chosen = choose_owlv2_action(det, depth, clear, avail_slots, finfo)

        torch.cuda.synchronize(gpu)
        ts = time.time() - t0
        if step >= 5:
            step_lats.append(ts)
            model_lats.append(tm)

        anti.record(pos, yaw, chosen)
        if chosen == 0:
            chosen = avail_slots[0] if avail_slots else 6
        for act in slot_to_actions(chosen):
            if act == "stop":
                break
            sim.step(act)

    vram = agent.peak_vram_gb()
    sim.close()
    del agent
    gc.collect()
    torch.cuda.empty_cache()

    mean_s = float(np.mean(step_lats))
    mean_m = float(np.mean(model_lats))
    res = {
        "group": group,
        "warmup_steps": 5,
        "timed_steps": len(step_lats),
        "mean_step_latency_s": round(mean_s, 4),
        "mean_model_latency_s": round(mean_m, 4),
        "fps": round(1.0 / max(mean_s, 1e-6), 2),
        "peak_vram_gb": round(vram, 2),
    }
    print(f"[Clean Latency v9] {group}: step={res['mean_step_latency_s']}s ({res['fps']} Hz) | model={res['mean_model_latency_s']}s | VRAM={res['peak_vram_gb']} GB", flush=True)
    return res


def main():
    eps = json.load(open(os.path.join(OUT_V7, "hm3d_test_120.json")))["episodes"]
    ep0 = eps[0]
    os.makedirs(OUT_V9, exist_ok=True)
    out = {}
    for g in ("B1_vlmnav_7b", "B2_frontier_owlv2"):
        out[g] = bench_one(g, ep0, gpu=0)
    out_path = os.path.join(OUT_V9, "clean_latency_v9.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("Saved", out_path, flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
