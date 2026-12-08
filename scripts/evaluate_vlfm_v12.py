"""v12 Part B: Faithful VLFM (ICRA 2024) external SOTA evaluation in isolated 'vlfm' conda env.
Uses official VLFM ObstacleMap, ValueMap, ObjectPointCloudMap, AcyclicEnforcer + BLIP-2 ITM + GroundingDINO + MobileSAM.
Strictly zero-oracle navigation (2D A* on depth-built ObstacleMap) under identical HM3D-v2 protocol:
  - max_steps=250, 'TV' prompt for tv_monitor, strict official Habitat Viewpoint (DTG <= 0.35m, zero fallback).
"""
import argparse
import heapq
import json
import math
import os
import sys
import time
import numpy as np
import cv2
import torch
from PIL import Image

ROOT = os.environ.get("NAV_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
VLFM_ROOT = os.path.join(ROOT, "third_party", "vlfm")
os.environ["HF_HOME"] = os.path.join(VLFM_ROOT, "data", "hf_cache")
os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
os.environ.setdefault("MAGNUM_LOG", "quiet")

sys.path.insert(0, VLFM_ROOT)
sys.path.insert(0, ROOT)

from vlfm.mapping.obstacle_map import ObstacleMap
from vlfm.mapping.value_map import ValueMap
from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
from vlfm.policy.utils.acyclic_enforcer import AcyclicEnforcer
from vlfm.utils.geometry_utils import xyz_yaw_to_tf_matrix, closest_point_within_threshold, wrap_heading

from src.harness import CAM_H, PITCH_DEG, HFOV, RES
from src.env_wrapper import quat_to_yaw
from src.objectnav_env import multi_goal_geodesic, compute_objectnav_metrics, aggregate_objectnav_metrics

OUT_V12 = os.path.join(ROOT, "results", "v12_hm3d500_vlfm")
SAM_CKPT = os.path.join(VLFM_ROOT, "data", "mobile_sam.pt")

MIN_DEPTH = 0.5
MAX_DEPTH = 5.0
FWD_STEP_VLFM = 0.25
TURN_DEG_VLFM = 30.0
POINTNAV_STOP_RADIUS = 0.90
GDINO_THRESH = 0.40


def make_sim_vlfm(scene_id, navmesh_path=None, sim_gpu=-1):
    import habitat_sim
    sc = habitat_sim.SimulatorConfiguration()
    sc.scene_id = scene_id
    sc.enable_physics = False
    sc.gpu_device_id = sim_gpu

    sensors = []
    for uuid, st in [("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)]:
        s = habitat_sim.CameraSensorSpec()
        s.uuid, s.sensor_type, s.resolution = uuid, st, [RES, RES]
        s.position = [0.0, CAM_H, 0.0]
        s.orientation = [math.radians(PITCH_DEG), 0.0, 0.0]
        s.hfov = HFOV
        sensors.append(s)

    A, U = habitat_sim.agent.ActionSpec, habitat_sim.agent.ActuationSpec
    actions = {
        "move_forward": A("move_forward", U(amount=FWD_STEP_VLFM)),
        "turn_left_30": A("turn_left", U(amount=TURN_DEG_VLFM)),
        "turn_right_30": A("turn_right", U(amount=TURN_DEG_VLFM)),
    }
    ac = habitat_sim.agent.AgentConfiguration()
    ac.sensor_specifications = sensors
    ac.action_space = actions
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sc, [ac]))
    if navmesh_path and os.path.exists(navmesh_path) and not sim.pathfinder.is_loaded:
        sim.pathfinder.load_nav_mesh(navmesh_path)
    if not sim.pathfinder.is_loaded:
        ns = habitat_sim.NavMeshSettings()
        ns.set_defaults()
        sim.recompute_navmesh(sim.pathfinder, ns)
    return sim


class VLFMModels:
    def __init__(self, device="cuda:0"):
        from transformers import AutoProcessor, Blip2ForImageTextRetrieval, AutoModelForZeroShotObjectDetection
        from mobile_sam import sam_model_registry, SamPredictor

        self.device = torch.device(device)
        print("[VLFM] Loading BLIP-2 ITM (Salesforce/blip2-itm-vit-g)...", flush=True)
        self.blip_proc = AutoProcessor.from_pretrained("Salesforce/blip2-itm-vit-g")
        self.blip_model = Blip2ForImageTextRetrieval.from_pretrained(
            "Salesforce/blip2-itm-vit-g", torch_dtype=torch.float16
        ).to(self.device).eval()

        print("[VLFM] Loading GroundingDINO (IDEA-Research/grounding-dino-base)...", flush=True)
        self.gdino_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
        self.gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            "IDEA-Research/grounding-dino-base"
        ).to(self.device).eval()

        print("[VLFM] Loading MobileSAM (vit_t)...", flush=True)
        sam = sam_model_registry["vit_t"](checkpoint=SAM_CKPT).to(self.device).eval()
        self.sam_pred = SamPredictor(sam)
        print("[VLFM] All 3 foundation models loaded!", flush=True)

    @torch.inference_mode()
    def blip2_cosine(self, rgb_np, text):
        pil = Image.fromarray(rgb_np)
        inputs = self.blip_proc(images=pil, text=text, return_tensors="pt").to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
        out = self.blip_model(**inputs, use_image_text_matching_head=False)
        return float(out.logits_per_image.squeeze().item())

    @torch.inference_mode()
    def detect_and_segment(self, rgb_np, target_name, thresh=GDINO_THRESH):
        pil = Image.fromarray(rgb_np)
        text = f"{target_name.lower()}."
        inputs = self.gdino_proc(images=pil, text=text, return_tensors="pt").to(self.device)
        outputs = self.gdino_model(**inputs)
        H, W = rgb_np.shape[:2]
        res = self.gdino_proc.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=thresh, text_threshold=thresh, target_sizes=[(H, W)]
        )[0]
        scores = res["scores"].detach().cpu().numpy()
        boxes = res["boxes"].detach().cpu().numpy()
        if len(scores) == 0:
            return None, 0.0
        best_i = int(np.argmax(scores))
        box = boxes[best_i]
        score = float(scores[best_i])
        self.sam_pred.set_image(rgb_np)
        masks, _, _ = self.sam_pred.predict(box=box, multimask_output=False)
        return masks[0].astype(np.uint8), score


def astar_grid(nav_map, start_rc, goal_rc, stride=2, max_expansions=4000):
    """Fast 8-connected A* on downsampled ObstacleMap._navigable_map."""
    H, W = nav_map.shape
    h, w = H // stride, W // stride
    grid = nav_map[::stride, ::stride]
    sr, sc = np.clip(start_rc[0] // stride, 0, h - 1), np.clip(start_rc[1] // stride, 0, w - 1)
    gr, gc = np.clip(goal_rc[0] // stride, 0, h - 1), np.clip(goal_rc[1] // stride, 0, w - 1)

    if not grid[gr, gc]:
        ys, xs = np.where(grid[max(0, gr - 8):min(h, gr + 9), max(0, gc - 8):min(w, gc + 9)])
        if len(ys) > 0:
            ys = ys + max(0, gr - 8)
            xs = xs + max(0, gc - 8)
            idx = int(np.argmin((ys - gr) ** 2 + (xs - gc) ** 2))
            gr, gc = int(ys[idx]), int(xs[idx])

    pq = [(abs(gr - sr) + abs(gc - sc), 0.0, sr, sc)]
    came = {}
    gscore = {(sr, sc): 0.0}
    best_node = (sr, sc)
    best_h = math.hypot(gr - sr, gc - sc)
    dirs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]

    exp = 0
    while pq and exp < max_expansions:
        _, g, r, c = heapq.heappop(pq)
        if (r, c) == (gr, gc):
            best_node = (r, c)
            break
        exp += 1
        d_goal = math.hypot(gr - r, gc - c)
        if d_goal < best_h:
            best_h = d_goal
            best_node = (r, c)
        for dr, dc, cost in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and (grid[nr, nc] or (nr, nc) == (gr, gc)):
                ng = g + cost
                if ng < gscore.get((nr, nc), 1e9):
                    gscore[(nr, nc)] = ng
                    came[(nr, nc)] = (r, c)
                    heapq.heappush(pq, (ng + math.hypot(gr - nr, gc - nc), ng, nr, nc))

    path = []
    cur = best_node
    while cur in came:
        path.append((cur[0] * stride, cur[1] * stride))
        cur = came[cur]
    path.reverse()
    return path


def habitat_to_episodic(pos, yaw, p0, yaw0):
    """Convert Habitat world (x, y, z) & yaw to VLFM episodic (x_fwd, y_left) & rel_yaw."""
    dx = float(pos[0] - p0[0])
    dz = float(pos[2] - p0[2])
    fwd = -math.sin(yaw0) * dx - math.cos(yaw0) * dz
    left = -math.cos(yaw0) * dx + math.sin(yaw0) * dz
    rel_yaw = wrap_heading(yaw - yaw0)
    return np.array([fwd, left], dtype=np.float64), float(rel_yaw)


def make_pitch_tf(pitch_deg):
    """Camera pitch down (negative pitch_deg) -> +theta rotation around +Y in X-fwd, Y-left, Z-up."""
    p = math.radians(-pitch_deg)
    c, s = math.cos(p), math.sin(p)
    return np.array([
        [c, 0.0, s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-s, 0.0, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


PITCH_TF = make_pitch_tf(PITCH_DEG)


def run_vlfm_episode(sim, models, ep, max_steps=250):
    import quaternion
    raw_cat = ep["hm3d_category"]
    prompt_cat = "TV" if raw_cat == "tv_monitor" else ep["prompt_category"]
    text_prompt = f"Seems like there is a {prompt_cat} ahead."

    ag = sim.initialize_agent(0)
    st = ag.get_state()
    st.position = np.array(ep["start_position"], dtype=np.float32)
    qx, qy, qz, qw = ep["start_rotation"]
    st.rotation = quaternion.quaternion(qw, qx, qy, qz)
    ag.set_state(st)

    p0 = np.array(st.position, dtype=np.float64)
    yaw0 = float(quat_to_yaw(st.rotation))
    geo_start = float(ep["geodesic_dist"])
    viewpoints = ep["viewpoints"]

    fov_rad = math.radians(HFOV)
    fx = fy = RES / (2.0 * math.tan(fov_rad / 2.0))

    obs_map = ObstacleMap(
        min_height=0.61,
        max_height=0.88,
        agent_radius=0.18,
        area_thresh=1.5,
        hole_area_thresh=100000,
    )
    val_map = ValueMap(
        value_channels=1,
        use_max_confidence=False,
        obstacle_map=obs_map,
    )
    obj_map = ObjectPointCloudMap(erosion_size=5)
    acyclic = AcyclicEnforcer()

    last_frontier = np.zeros(2)
    last_value = float("-inf")
    blocked_cells = set()

    path_len = 0.0
    path_at_first_reach = None
    first_reach_step = None
    ever_in_success = False
    in_success_at_stop = False
    min_dtg = geo_start
    collisions = 0
    stopped = False
    vlm_calls = 0
    step_lats = []
    stuck_count = 0

    for step in range(max_steps):
        obs = sim.get_sensor_observations()
        rgb = obs["rgb"][:, :, :3]
        depth_m = obs["depth"]
        st = ag.get_state()
        pos, yaw = st.position, quat_to_yaw(st.rotation)

        dtg = multi_goal_geodesic(sim, pos, viewpoints)
        in_reg = (dtg <= 0.35)
        if dtg < min_dtg:
            min_dtg = dtg
        if in_reg and not ever_in_success:
            ever_in_success = True
            path_at_first_reach = path_len
            first_reach_step = step + 1

        t0 = time.time()
        robot_xy, rel_yaw = habitat_to_episodic(pos, yaw, p0, yaw0)
        cam_pos = np.array([robot_xy[0], robot_xy[1], CAM_H], dtype=np.float64)
        tf_cam_horiz = xyz_yaw_to_tf_matrix(cam_pos, rel_yaw)
        tf_cam_pitched = tf_cam_horiz @ PITCH_TF

        depth_norm = np.clip((depth_m - MIN_DEPTH) / (MAX_DEPTH - MIN_DEPTH), 0.0, 1.0).astype(np.float32)
        depth_norm[depth_m <= 0.0] = 0.0

        obs_map.update_map(
            depth_norm, tf_cam_pitched, MIN_DEPTH, MAX_DEPTH, fx, fy, fov_rad
        )
        obs_map.update_agent_traj(robot_xy, rel_yaw)
        frontiers = obs_map.frontiers

        itm_score = models.blip2_cosine(rgb, text_prompt)
        vlm_calls += 1
        val_map.update_map(
            np.array([itm_score]), depth_norm, tf_cam_horiz, MIN_DEPTH, MAX_DEPTH, fov_rad
        )

        mask, det_score = models.detect_and_segment(rgb, prompt_cat, thresh=GDINO_THRESH)
        if mask is not None and mask.any():
            try:
                obj_map.update_map(
                    prompt_cat, depth_norm, mask, tf_cam_pitched, MIN_DEPTH, MAX_DEPTH, fx, fy
                )
            except Exception as e:
                print(f"[VLFM WARN] obj_map.update_map error: {e}", flush=True)
        obj_map.update_explored(tf_cam_horiz, MAX_DEPTH, fov_rad)

        action = None
        if step < 12 and not obj_map.has_object(prompt_cat):
            action = "turn_left_30"
        elif obj_map.has_object(prompt_cat):
            target_pt = obj_map.get_best_object(prompt_cat, robot_xy)[:2]
            dist_to_obj = float(np.linalg.norm(target_pt - robot_xy))
            if dist_to_obj <= POINTNAV_STOP_RADIUS:
                action = "stop"
            else:
                goal_xy = target_pt
        else:
            if len(frontiers) == 0:
                action = "stop"
            else:
                sorted_pts, sorted_vals = val_map.sort_waypoints(frontiers, 0.5)
                top_two = tuple(sorted_vals[:2]) if len(sorted_vals) >= 2 else (sorted_vals[0], 0.0)
                best_idx = None
                if not np.array_equal(last_frontier, np.zeros(2)):
                    ci = closest_point_within_threshold(sorted_pts, last_frontier, threshold=0.5)
                    if ci != -1 and sorted_vals[ci] + 0.01 > last_value:
                        best_idx = ci
                if best_idx is None:
                    for idx, fpt in enumerate(sorted_pts):
                        if not acyclic.check_cyclic(robot_xy, fpt, top_two):
                            best_idx = idx
                            break
                if best_idx is None:
                    best_idx = int(np.argmax([np.linalg.norm(f - robot_xy) for f in sorted_pts]))
                goal_xy = sorted_pts[best_idx]
                last_frontier = goal_xy
                last_value = float(sorted_vals[best_idx])
                acyclic.add_state_action(robot_xy, goal_xy, top_two)

        if action is None:
            nav = obs_map._navigable_map.copy()
            for (br, bc) in blocked_cells:
                nav[max(0, br - 2):min(nav.shape[0], br + 3), max(0, bc - 2):min(nav.shape[1], bc + 3)] = False
            s_px = obs_map._xy_to_px(robot_xy.reshape(1, 2))[0]
            g_px = obs_map._xy_to_px(goal_xy.reshape(1, 2))[0]
            path = astar_grid(nav, (int(s_px[1]), int(s_px[0])), (int(g_px[1]), int(g_px[0])))
            if len(path) >= 3:
                la = path[min(5, len(path) - 1)]
                la_xy = obs_map._px_to_xy(np.array([[la[1], la[0]]]))[0]
            else:
                la_xy = goal_xy

            vec = la_xy - robot_xy
            target_yaw = math.atan2(vec[1], vec[0])
            ang_err = wrap_heading(target_yaw - rel_yaw)
            if stuck_count >= 3:
                action = "turn_left_30" if (step % 2 == 0) else "turn_right_30"
                stuck_count = 0
            elif ang_err > math.radians(22.0):
                action = "turn_left_30"
            elif ang_err < -math.radians(22.0):
                action = "turn_right_30"
            else:
                action = "move_forward"

        step_lats.append(time.time() - t0)

        if action == "stop":
            stopped = True
            in_success_at_stop = in_reg
            break

        prev_pos = np.array(pos, dtype=np.float32)
        o = sim.step(action)
        if o.get("collided", False):
            collisions += 1
        new_pos = ag.get_state().position
        moved = float(np.linalg.norm(new_pos - prev_pos))
        path_len += moved
        if action == "move_forward" and moved < 0.08:
            stuck_count += 1
            fwd_xy = robot_xy + np.array([math.cos(rel_yaw), math.sin(rel_yaw)]) * 0.35
            b_px = obs_map._xy_to_px(fwd_xy.reshape(1, 2))[0]
            blocked_cells.add((int(b_px[1]), int(b_px[0])))
        else:
            stuck_count = 0

    st = ag.get_state()
    final_dtg = multi_goal_geodesic(sim, st.position, viewpoints)
    final_in_reg = (final_dtg <= 0.35)
    if final_in_reg and not ever_in_success:
        ever_in_success = True
        path_at_first_reach = path_len
        first_reach_step = len(step_lats)
    if final_dtg < min_dtg:
        min_dtg = final_dtg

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
        intervened_steps=0,
        step_latencies=step_lats,
    )
    m.update({
        "episode_id": ep["episode_id"],
        "scene_id": ep.get("scene_id", ep.get("scene_basename")),
        "hm3d_category": raw_cat,
        "prompt_category": prompt_cat,
        "taxonomy_group": ep.get("taxonomy_group", "in_taxonomy" if raw_cat in ("chair", "couch", "plant", "tv_monitor") else "open_vocab"),
        "floor_type": ep.get("floor_type", "same_floor"),
        "delta_y_m": ep.get("delta_y_m", 0.0),
        "geo_start": round(geo_start, 4),
        "stopped": bool(stopped),
        "first_reach_step": first_reach_step,
        "eval_criterion": "strict_official_viewpoint_0.35m",
        "method": "VLFM_icra24",
    })
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--episodes_json", default=os.path.join(ROOT, "results", "v7_hm3d_transfer", "hm3d_test_120.json"))
    ap.add_argument("--out_name", default="VLFM_icra24")
    ap.add_argument("--max_steps", type=int, default=250)
    ap.add_argument("--max_scenes", type=int, default=1)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--latency_bench", action="store_true")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    raw_eps = json.load(open(args.episodes_json)); eps = raw_eps["episodes"] if isinstance(raw_eps, dict) else raw_eps

    if args.latency_bench:
        torch.cuda.reset_peak_memory_stats()
        t_load = time.time()
        models = VLFMModels(device="cuda:0")
        load_s = time.time() - t_load
        ep = eps[0]
        sim = make_sim_vlfm(ep.get("scene_glb", ep.get("scene_glb_path")), navmesh_path=ep["navmesh_path"], sim_gpu=-1)
        import quaternion
        ag = sim.initialize_agent(0)
        st = ag.get_state()
        st.position = np.array(ep["start_position"], dtype=np.float32)
        qx, qy, qz, qw = ep["start_rotation"]
        st.rotation = quaternion.quaternion(qw, qx, qy, qz)
        ag.set_state(st)
        raw_cat = ep["hm3d_category"]
        prompt_cat = "TV" if raw_cat == "tv_monitor" else ep["prompt_category"]
        text_prompt = f"Seems like there is a {prompt_cat} ahead."

        lats = []
        for i in range(25):
            obs = sim.get_sensor_observations()
            rgb = obs["rgb"][:, :, :3]
            torch.cuda.synchronize()
            t0 = time.time()
            _ = models.blip2_cosine(rgb, text_prompt)
            _ = models.detect_and_segment(rgb, prompt_cat, thresh=GDINO_THRESH)
            torch.cuda.synchronize()
            dt = time.time() - t0
            if i >= 5:
                lats.append(dt)
            sim.step("turn_left_30")
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        out = {
            "method": "VLFM_icra24",
            "models": ["Salesforce/blip2-itm-vit-g (fp16)", "IDEA-Research/grounding-dino-base", "MobileSAM (vit_t)"],
            "load_time_s": round(load_s, 2),
            "warmup_steps": 5,
            "timed_steps": len(lats),
            "mean_step_s": round(float(np.mean(lats)), 4),
            "std_step_s": round(float(np.std(lats)), 4),
            "fps": round(1.0 / float(np.mean(lats)), 2),
            "peak_vram_gb": round(float(peak_gb), 2),
        }
        out_path = os.path.join(OUT_V12, "vlfm_clean_latency.json")
        os.makedirs(OUT_V12, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print("[VLFM Clean Latency]", json.dumps(out, indent=2), flush=True)
        os._exit(0)

    if args.smoke > 0:
        models = VLFMModels(device="cuda:0")
        smoke_eps = eps[:args.smoke]
        by_scene = {}
        for ep in smoke_eps:
            by_scene.setdefault(ep.get("scene_id", ep.get("scene_basename")), []).append(ep)
        res = []
        for sid, seps in by_scene.items():
            sim = make_sim_vlfm(seps[0].get("scene_glb", seps[0].get("scene_glb_path")), navmesh_path=seps[0]["navmesh_path"], sim_gpu=-1)
            for ep in seps:
                r = run_vlfm_episode(sim, models, ep, max_steps=args.max_steps)
                res.append(r)
                print(
                    f"[VLFM Smoke] {r['episode_id']} ({r['hm3d_category']}) SR={r.get('auto_success', r.get('success', 0))} "
                    f"OracleSR={r.get('oracle_success', 0)} st={r['steps']} dtg={r['final_dtg']:.2f}m "
                    f"lat={r.get('mean_step_s', 0.0):.3f}s",
                    flush=True,
                )
            sim.close()
        agg = aggregate_objectnav_metrics(res, round(torch.cuda.max_memory_allocated() / (1024**3), 2))
        print("[VLFM Smoke Summary]", json.dumps(agg, indent=2), flush=True)
        os._exit(0)

    out_dir = os.path.join(OUT_V12, "eval", args.out_name)
    os.makedirs(out_dir, exist_ok=True)
    partial_path = os.path.join(out_dir, "partial_results.json")
    done_results = json.load(open(partial_path)) if os.path.exists(partial_path) else []
    done_ids = {r["episode_id"] for r in done_results}

    if len(done_ids) >= len(eps):
        agg = aggregate_objectnav_metrics(done_results, round(torch.cuda.max_memory_allocated() / (1024**3), 2))
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump({"method": args.out_name, "summary": agg}, f, indent=2)
        with open(os.path.join(out_dir, "episodes_results.json"), "w") as f:
            json.dump(done_results, f, indent=2)
        print(f"[VLFM Eval] {args.out_name} COMPLETE! AutoSR={agg['auto_sr']*100:.1f}% REMAINING_EPS=0", flush=True)
        os._exit(0)

    models = VLFMModels(device="cuda:0")
    by_scene = {}
    for ep in eps:
        if ep["episode_id"] not in done_ids:
            by_scene.setdefault(ep.get("scene_id", ep.get("scene_basename")), []).append(ep)

    print(f"[VLFM Eval] {args.out_name} | GPU={args.gpu} | {len(done_ids)}/{len(eps)} done, running {args.max_scenes} scenes...", flush=True)
    scenes_run = 0
    for sid, seps in sorted(by_scene.items()):
        if scenes_run >= args.max_scenes:
            break
        sim = make_sim_vlfm(seps[0].get("scene_glb", seps[0].get("scene_glb_path")), navmesh_path=seps[0]["navmesh_path"], sim_gpu=-1)
        for ep in seps:
            r = run_vlfm_episode(sim, models, ep, max_steps=args.max_steps)
            done_results.append(r)
            done_ids.add(ep["episode_id"])
            if True:
                with open(partial_path, "w") as f:
                    json.dump(done_results, f, indent=2)
            if len(done_results) % 5 == 0 or len(done_results) == len(eps):
                cur_sr = sum(1 for x in done_results if x.get('auto_success', x.get('success', 0))) / len(done_results) * 100
                print(
                    f"  [{args.out_name} | {len(done_results):3d}/{len(eps)} | running AutoSR={cur_sr:.1f}%] "
                    f"last={r['episode_id']} ({r['hm3d_category']}) SR={r.get('auto_success', r.get('success', 0))} st={r['steps']} dtg={r['final_dtg']:.2f}m",
                    flush=True,
                )
        sim.close()
        with open(partial_path, "w") as f:
            json.dump(done_results, f, indent=2)
        scenes_run += 1

    rem = len(eps) - len(done_ids)
    if rem == 0:
        agg = aggregate_objectnav_metrics(done_results, round(torch.cuda.max_memory_allocated() / (1024**3), 2))
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump({"method": args.out_name, "summary": agg}, f, indent=2)
        with open(os.path.join(out_dir, "episodes_results.json"), "w") as f:
            json.dump(done_results, f, indent=2)
        print(f"[VLFM Eval] {args.out_name} FINISHED! AutoSR={agg['auto_sr']*100:.1f}% SPL={agg['auto_spl']*100:.1f}% REMAINING_EPS=0", flush=True)
    else:
        print(f"[VLFM Eval Chunk] {args.out_name}: {len(done_ids)}/{len(eps)} done, REMAINING_EPS={rem}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
