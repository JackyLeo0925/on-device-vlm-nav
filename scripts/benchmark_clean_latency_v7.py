"""v7 Clean Latency Benchmark: single GPU, zero concurrency, 5 warmup + 20 timed steps on identical HM3D episode."""
import json
import os
import sys
import time
import numpy as np
import torch

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim, quat_to_yaw, slot_to_actions
from src.harness import LocalObstacleMemory, OdomAntiLoop, MIN_CLEAR
from src.frontier_memory import FrontierMemory, draw_objectnav_overlay
from src.objectnav_env import build_objectnav_prompt
from src.vlm_agent import VLMAgent, parse_vlm_action

OUT_V7 = os.path.join(ROOT, "results", "v7_hm3d_transfer")
V6_MODELS = os.path.join(ROOT, "results", "v6_online_dpo", "models")

MODELS = {
    "H4_sft_v5": os.path.join(V6_MODELS, "sft_v5_merged"),
    "H5_offline_dpo": os.path.join(V6_MODELS, "o5_offline_dpo_merged"),
    "H7_online_dpo_r2": os.path.join(V6_MODELS, "o7_online_dpo_r2_merged"),
}


def bench_one(name, mdir, ep, gpu=0):
    import quaternion
    torch.cuda.set_device(gpu)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(gpu)
    vlm = VLMAgent(mdir, device=f"cuda:{gpu}")
    sim = make_sim(ep["scene_glb_path"], scene_dataset_cfg=None, navmesh_path=ep.get("navmesh_path"), sim_gpu=-1)
    ag = sim.initialize_agent(0)
    st = ag.get_state()
    st.position = np.array(ep["start_position"], dtype=np.float32)
    qx, qy, qz, qw = ep["start_rotation"]
    st.rotation = quaternion.quaternion(qw, qx, qy, qz)
    ag.set_state(st)

    obs_mem = LocalObstacleMemory(max_frames=8)
    anti = OdomAntiLoop(cell_size=0.45)
    fmem = FrontierMemory(cell_size=0.5)

    step_lats, vlm_lats = [], []
    for step in range(25):
        obs = sim.get_sensor_observations()
        rgb, depth = obs["rgb"][:, :, :3], obs["depth"]
        st = ag.get_state()
        pos, yaw = st.position, quat_to_yaw(st.rotation)

        t0 = time.time()
        clear = obs_mem.update_and_query(depth, pos, yaw)
        fmem.update(depth, pos, yaw)
        safe_slots = [s for s in (1, 2, 3, 4, 5) if clear[s] >= MIN_CLEAR]
        masked_slots, spinning = anti.get_loop_masked_slots(pos, yaw, safe_slots)
        avail_slots = [s for s in safe_slots if s not in masked_slots]
        finfo = fmem.summarize_slots(pos, yaw, clear, avail_slots)
        vis_img = draw_objectnav_overlay(rgb, clear, safe_slots, masked_slots, finfo["frontier_slots"])
        prompt, valid_ids = build_objectnav_prompt(
            use_harness=True, category=ep["prompt_category"], clear=clear,
            avail_slots=avail_slots, masked_slots=masked_slots, spinning=spinning,
            frontier_info=finfo, step_idx=step,
        )
        raw_ans, dt_vlm = vlm.ask(vis_img, prompt)
        chosen, _ = parse_vlm_action(raw_ans, valid_ids)
        dt_step = time.time() - t0

        if step >= 5:
            step_lats.append(dt_step)
            vlm_lats.append(dt_vlm)
        # Keep moving during benchmark even if chosen==0 so all 25 steps run on identical frames
        act_exec = chosen if chosen != 0 else (avail_slots[0] if avail_slots else 6)
        anti.record(pos, yaw, act_exec)
        for act in slot_to_actions(act_exec):
            if act != "stop":
                sim.step(act)

    vram = round(vlm.peak_vram_gb(), 2)
    sim.close()
    del vlm
    torch.cuda.empty_cache()
    res = {
        "warmup_steps": 5,
        "timed_steps": len(step_lats),
        "mean_step_latency_s": round(float(np.mean(step_lats)), 4),
        "mean_vlm_latency_s": round(float(np.mean(vlm_lats)), 4),
        "peak_vram_gb": vram,
    }
    print(f"[Clean Latency] {name}: step={res['mean_step_latency_s']:.4f}s | vlm={res['mean_vlm_latency_s']:.4f}s | VRAM={vram:.2f} GB", flush=True)
    return res


def main():
    eps = json.load(open(os.path.join(OUT_V7, "hm3d_test_120.json")))["episodes"]
    ep0 = eps[0]
    out = {"episode_id": ep0["episode_id"], "scene": ep0["scene_basename"], "results": {}}
    for name, mdir in MODELS.items():
        out["results"][name] = bench_one(name, mdir, ep0, gpu=0)
    with open(os.path.join(OUT_V7, "clean_latency_v7.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("Saved clean_latency_v7.json", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
