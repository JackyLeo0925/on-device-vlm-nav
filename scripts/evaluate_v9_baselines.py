"""v9 External Open-Source Baselines on HM3D-v2 (N=120, max_steps=250, 'TV' prompt alignment, strict official viewpoint criterion):
  - B1_vlmnav_7b: Zero-shot VLMnav visual-action-marker paradigm on Qwen2.5-VL-7B-Instruct
  - B2_frontier_owlv2: Modular CoW/FBE-Detector paradigm (FrontierMemory + OWLv2 open-vocab detection + depth-median approach & <=1.2m stop)
"""
import argparse
import json
import math
import os
import sys
import time
import cv2
import numpy as np
from PIL import Image

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT)
from src.env_wrapper import make_sim, quat_to_yaw, slot_to_actions
from src.harness import LocalObstacleMemory, OdomAntiLoop, MIN_CLEAR, SLOT_ANGLES, RES, FOC, CAM_H, COS_A, SIN_A
from src.frontier_memory import FrontierMemory
from src.objectnav_env import (
    CATEGORY_DISPLAY,
    multi_goal_geodesic,
    compute_objectnav_metrics,
    aggregate_objectnav_metrics,
)
from src.vlm_agent import VLMAgent, parse_vlm_action

OUT_V7 = os.path.join(ROOT, "results", "v7_hm3d_transfer")
OUT_V9 = os.path.join(ROOT, "results", "v9_external_baselines")
MODEL_7B = os.path.join(ROOT, "models", "Qwen2.5-VL-7B-Instruct")
MODEL_OWLV2 = os.path.join(ROOT, "models", "owlv2-base-patch16-ensemble")

OWLV2_SCORE_THRESH = 0.25
OWLV2_STOP_DEPTH_M = 1.20


def strict_hm3d_viewpoint_check(sim, pos, viewpoints):
    """Strict official Habitat HM3D-v2 viewpoint criterion (DTG <= 0.35m to pre-sampled 1.0m viewpoints, zero fallback)."""
    dtg = multi_goal_geodesic(sim, pos, viewpoints)
    return (dtg <= 0.35), dtg


def draw_vlmnav_markers(rgb, avail_slots, clear):
    """VLMnav-style visual action annotation: project navigable candidate waypoints on floor with numbered circles."""
    img = rgb.copy()
    cx, cy = RES / 2.0, RES / 2.0
    for sid in avail_slots:
        th = math.radians(SLOT_ANGLES[sid])
        # Project waypoint at min(clear[sid]*0.6, 1.35m) onto ground plane (h_rel = 0)
        dist_w = min(max(clear[sid] * 0.55, 0.75), 1.35)
        xb = -dist_w * math.sin(th)
        zb = dist_w * math.cos(th)
        # Body (xb, h=0, zb) -> camera frame (xc=xb, yc = -CAM_H*COS_A + zb*SIN_A, zc = CAM_H*SIN_A + zb*COS_A)
        yc = -CAM_H * COS_A + zb * SIN_A
        zc = CAM_H * SIN_A + zb * COS_A
        if zc <= 0.1:
            continue
        u = int(np.clip(cx + (xb * FOC) / zc, 28, RES - 28))
        v = int(np.clip(cy - (yc * FOC) / zc, 28, RES - 28))
        # Draw VLMnav arrow from bottom-center toward waypoint + numbered circle
        cv2.arrowedLine(img, (int(cx), RES - 12), (u, v), (0, 230, 120), 2, tipLength=0.14)
        cv2.circle(img, (u, v), 18, (255, 255, 255), -1)
        cv2.circle(img, (u, v), 18, (0, 180, 60), 3)
        cv2.putText(img, str(sid), (u - 7, v + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (15, 15, 15), 2, cv2.LINE_AA)
    return img


def build_vlmnav_prompt(target_name, avail_slots):
    """Faithful zero-shot VLMnav action-selection prompt."""
    lines = [
        f"You are an indoor navigation robot searching for a {target_name} using your front camera.",
        "Navigable candidate waypoints are drawn on the floor as numbered white circles with green arrows.",
        f"Task: Find and move close to a {target_name}.",
        f"- If a {target_name} is clearly visible right in front of you within ~1.0 m (you have reached it), choose 0 (STOP).",
        f"- Otherwise, pick the numbered waypoint on the image that best explores new rooms or moves closer to the {target_name}.",
        "Options:",
        f"0: STOP (only if the {target_name} is clearly right in front of you within ~1 m)",
    ]
    valid = [0] + list(avail_slots)
    desc = {
        1: "waypoint 1 (sharp left 40 deg)",
        2: "waypoint 2 (slight left 20 deg)",
        3: "waypoint 3 (straight ahead)",
        4: "waypoint 4 (slight right 20 deg)",
        5: "waypoint 5 (sharp right 40 deg)",
    }
    if avail_slots:
        for s in avail_slots:
            lines.append(f"{s}: move toward {desc[s]}")
    else:
        valid.extend([6, 7])
        lines.append("6: rotate left 60 deg in place (path ahead is blocked)")
        lines.append("7: rotate right 60 deg in place (path ahead is blocked)")
    lines.append("Respond with ONLY the single option digit.")
    return "\n".join(lines), valid


class OWLv2Detector:
    def __init__(self, model_dir, device="cuda:0"):
        import torch
        from transformers import Owlv2Processor, Owlv2ForObjectDetection
        self.torch = torch
        self.device = device
        self.proc = Owlv2Processor.from_pretrained(model_dir)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_dir, dtype=torch.float16).to(device).eval()

    def detect(self, rgb, target_name):
        img = Image.fromarray(rgb)
        texts = [[f"a photo of a {target_name}"]]
        inputs = self.proc(text=texts, images=img, return_tensors="pt").to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.torch.float16)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        target_sizes = self.torch.tensor([[rgb.shape[0], rgb.shape[1]]], device=self.device)
        res = self.proc.post_process_grounded_object_detection(
            outputs=outputs, target_sizes=target_sizes, threshold=OWLV2_SCORE_THRESH
        )[0]
        scores = res["scores"]
        if len(scores) == 0:
            return None
        best_i = int(self.torch.argmax(scores).item())
        return {
            "score": float(scores[best_i].item()),
            "box": [float(v) for v in res["boxes"][best_i].tolist()],  # [x1, y1, x2, y2]
        }

    def peak_vram_gb(self):
        return float(self.torch.cuda.max_memory_allocated(self.device) / (1024 ** 3))


def select_frontier_explore_action(clear, avail_slots, finfo):
    """Pure frontier exploration without artificial premature stopping (for B2_frontier_owlv2)."""
    if not avail_slots:
        return finfo["best_escape"]
    fscores = finfo["frontier_scores"]
    vcnts = finfo["visit_counts"]
    return max(
        avail_slots,
        key=lambda s: (fscores.get(s, 0) * 3.0 - vcnts.get(s, 0) * 2.0 + 0.5 * min(clear[s], 4.0) - 0.005 * abs(SLOT_ANGLES[s])),
    )


def choose_owlv2_action(det, depth, clear, avail_slots, finfo):
    """Modular CoW/FBE-Detector policy: if OWLv2 sees target >= 0.25, stop if depth<=1.2m else approach; else explore frontier."""
    if det is not None:
        x1, y1, x2, y2 = det["box"]
        x1i, y1i = max(0, int(x1)), max(0, int(y1))
        x2i, y2i = min(RES, int(x2)), min(RES, int(y2))
        if x2i > x1i and y2i > y1i:
            # Central 50% crop of bounding box for robust object depth estimate
            dx, dy = int(0.25 * (x2i - x1i)), int(0.25 * (y2i - y1i))
            cx1, cx2 = x1i + dx, max(x1i + dx + 1, x2i - dx)
            cy1, cy2 = y1i + dy, max(y1i + dy + 1, y2i - dy)
            patch = depth[cy1:cy2, cx1:cx2]
            valid_d = patch[(patch > 0.08) & (patch < 10.0)]
            if len(valid_d) > 0:
                obj_depth = float(np.median(valid_d))
                if obj_depth <= OWLV2_STOP_DEPTH_M:
                    return 0
        # Approach toward horizontal bearing of detected box center
        u_cx = 0.5 * (x1 + x2)
        ang_deg = -math.degrees(math.atan2(u_cx - RES / 2.0, FOC))  # + left, - right
        if avail_slots:
            return min(avail_slots, key=lambda s: abs(SLOT_ANGLES[s] - ang_deg))
        return 6 if ang_deg >= 0 else 7
    return select_frontier_explore_action(clear, avail_slots, finfo)


def run_v9_episode(sim, group, agent, ep, max_steps=250):
    import quaternion
    raw_cat = ep["hm3d_category"]
    prompt_cat = "TV" if raw_cat == "tv_monitor" else ep["prompt_category"]
    target_name = CATEGORY_DISPLAY.get(prompt_cat, prompt_cat)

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
    model_calls = 0
    intervened_steps = 0
    step_lats = []

    for step in range(max_steps):
        obs = sim.get_sensor_observations()
        rgb = obs["rgb"][:, :, :3]
        depth = obs["depth"]
        st = ag.get_state()
        pos, yaw = st.position, quat_to_yaw(st.rotation)

        in_reg, dtg = strict_hm3d_viewpoint_check(sim, pos, viewpoints)
        if dtg < min_dtg:
            min_dtg = dtg
        if in_reg and not ever_in_success:
            ever_in_success = True
            path_at_first_reach = path_len
            first_reach_step = step + 1

        t_step = time.time()
        clear = obs_mem.update_and_query(depth, pos, yaw)
        safe_slots = [s for s in (1, 2, 3, 4, 5) if clear[s] >= MIN_CLEAR]
        masked_slots, spinning = anti.get_loop_masked_slots(pos, yaw, safe_slots)
        avail_slots = [s for s in safe_slots if s not in masked_slots]
        if len(safe_slots) < 5 or len(masked_slots) > 0:
            intervened_steps += 1

        if group == "B1_vlmnav_7b":
            vis_img = draw_vlmnav_markers(rgb, avail_slots, clear)
            prompt, valid_ids = build_vlmnav_prompt(target_name, avail_slots)
            raw_ans, _ = agent.ask(vis_img, prompt)
            model_calls += 1
            chosen, _ = parse_vlm_action(raw_ans, valid_ids)
        else:
            fmem.update(depth, pos, yaw)
            finfo = fmem.summarize_slots(pos, yaw, clear, avail_slots)
            det = agent.detect(rgb, target_name)
            model_calls += 1
            chosen = choose_owlv2_action(det, depth, clear, avail_slots, finfo)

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
    final_in_reg, final_dtg = strict_hm3d_viewpoint_check(sim, st.position, viewpoints)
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
        vlm_calls=model_calls,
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
    ap.add_argument("--group", choices=["B1_vlmnav_7b", "B2_frontier_owlv2"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=250)
    ap.add_argument("--max_scenes", type=int, default=4)
    args = ap.parse_args()

    ep_path = os.path.join(OUT_V7, "hm3d_test_120.json")
    eps = json.load(open(ep_path))["episodes"]
    out_dir = os.path.join(OUT_V9, "eval", args.group)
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
        print(f"[Eval v9] {args.group} already has all {len(results)} episodes! REMAINING_EPS=0", flush=True)
        return

    by_scene = {}
    for idx, e in todo:
        by_scene.setdefault(e["scene_glb_path"], []).append((idx, e))
    scene_items = list(by_scene.items())[:args.max_scenes]

    import torch
    torch.cuda.set_device(args.gpu)
    torch.cuda.reset_peak_memory_stats(args.gpu)
    device = f"cuda:{args.gpu}"
    if args.group == "B1_vlmnav_7b":
        agent = VLMAgent(MODEL_7B, device=device)
    else:
        agent = OWLv2Detector(MODEL_OWLV2, device=device)

    print(f"[Eval v9] Group={args.group} | GPU={args.gpu} | max_steps={args.max_steps} | {len(results)}/{len(eps)} done, running {len(scene_items)} scenes...", flush=True)
    for glb_path, items in scene_items:
        nav_path = items[0][1].get("navmesh_path")
        sim = make_sim(glb_path, scene_dataset_cfg=None, navmesh_path=nav_path, sim_gpu=-1)
        for idx, ep in items:
            r = run_v9_episode(sim, args.group, agent, ep, args.max_steps)
            results.append(r)
            print(
                f"  [{ep['episode_id']} | {ep['hm3d_category']:10s} | {ep['floor_type']:11s}] "
                f"AutoSR={r['autonomous_success']} OraSR={r['oracle_stop_success']} Prem={r['premature_stop']} "
                f"DTG={r['final_dtg']:.2f}m coll={r['collisions']} st={r['steps']} (reach={r['first_reach_step']})",
                flush=True,
            )
        sim.close()
        peak_vram_saved = max(peak_vram_saved, agent.peak_vram_gb())
        with open(part_path + ".tmp", "w") as f:
            json.dump({"results": results, "peak_vram_gb": peak_vram_saved}, f)
        os.replace(part_path + ".tmp", part_path)

    rem = len(eps) - len(results)
    print(f"[Eval v9 Chunk] {args.group}: {len(results)}/{len(eps)} done, REMAINING_EPS={rem}", flush=True)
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
            "max_steps": args.max_steps,
            "overall": overall,
            "by_taxonomy": by_tax,
            "by_floor": by_floor,
            "by_category": by_cat,
        }
        with open(os.path.join(out_dir, "episodes_results.json"), "w") as f:
            json.dump(results, f, indent=2)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[Eval v9 DONE] {args.group} -> Overall: {overall}", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
