"""Coordinate-free Semantic ObjectNav utilities: ReplicaCAD object extraction, AABB viewpoints, metrics & prompts."""
import math
import re
import numpy as np
from .harness import SLOT_ANGLES
from .vlm_agent import SLOT_DESC

# Target furniture categories mapped from ReplicaCAD rigid & articulated object handles
CATEGORY_PATTERNS = {
    "sofa": [r"frl_apartment_sofa"],
    "chair": [r"frl_apartment_chair_"],
    "table": [r"frl_apartment_table_"],
    "tv_stand": [r"frl_apartment_tvstand"],
    "potted_plant": [r"frl_apartment_indoor_plant_"],
    "refrigerator": [r"^fridge_"],
}

CATEGORY_DISPLAY = {
    "sofa": "sofa",
    "chair": "chair",
    "table": "table",
    "tv_stand": "TV stand",
    "potted_plant": "potted plant",
    "refrigerator": "refrigerator",
}


def map_handle_to_category(handle):
    low = handle.lower()
    for cat, pats in CATEGORY_PATTERNS.items():
        for p in pats:
            if re.search(p, low):
                return cat
    return None


def _transformed_aabb(local_bb, transform_mat):
    """Transform a Magnum Range3D bounding box by a 4x4 matrix into world-space (min_xyz, max_xyz)."""
    mn = np.array([local_bb.min[0], local_bb.min[1], local_bb.min[2]], dtype=np.float64)
    mx = np.array([local_bb.max[0], local_bb.max[1], local_bb.max[2]], dtype=np.float64)
    if np.allclose(mn, 0.0) and np.allclose(mx, 0.0):
        return None
    corners = np.array([
        [mn[0], mn[1], mn[2], 1.0],
        [mn[0], mn[1], mx[2], 1.0],
        [mn[0], mx[1], mn[2], 1.0],
        [mn[0], mx[1], mx[2], 1.0],
        [mx[0], mn[1], mn[2], 1.0],
        [mx[0], mn[1], mx[2], 1.0],
        [mx[0], mx[1], mn[2], 1.0],
        [mx[0], mx[1], mx[2], 1.0],
    ], dtype=np.float64)
    mat = np.array(transform_mat, dtype=np.float64)
    wc = (mat @ corners.T).T[:, :3]
    return wc.min(axis=0), wc.max(axis=0)


def extract_scene_objects(sim, target_categories=None):
    """Extract target furniture instances with world 3D AABBs from Habitat-Sim rigid & articulated managers."""
    allowed = set(target_categories) if target_categories else set(CATEGORY_PATTERNS.keys())
    by_cat = {c: [] for c in allowed}

    rom = sim.get_rigid_object_manager()
    for h in rom.get_object_handles():
        cat = map_handle_to_category(h)
        if cat not in allowed:
            continue
        obj = rom.get_object_by_handle(h)
        bb = obj.root_scene_node.cumulative_bb
        res = _transformed_aabb(bb, obj.transformation)
        if res is None:
            t = np.array(obj.translation, dtype=np.float64)
            mn, mx = t - 0.3, t + 0.3
        else:
            mn, mx = res
        by_cat[cat].append({
            "handle": h,
            "category": cat,
            "aabb_min": [round(float(x), 4) for x in mn],
            "aabb_max": [round(float(x), 4) for x in mx],
            "center": [round(float(x), 4) for x in (0.5 * (mn + mx))],
        })

    if "refrigerator" in allowed:
        aom = sim.get_articulated_object_manager()
        for h in aom.get_object_handles():
            cat = map_handle_to_category(h)
            if cat not in allowed:
                continue
            obj = aom.get_object_by_handle(h)
            mins, maxs = [], []
            for lid in range(-1, obj.num_links):
                node = obj.get_link_scene_node(lid)
                if node is not None:
                    res = _transformed_aabb(node.cumulative_bb, node.absolute_transformation())
                    if res is not None:
                        mins.append(res[0])
                        maxs.append(res[1])
            if mins:
                mn = np.min(np.vstack(mins), axis=0)
                mx = np.max(np.vstack(maxs), axis=0)
            else:
                t = np.array(obj.translation, dtype=np.float64)
                mn = np.array([t[0] - 0.45, 0.0, t[2] - 0.45])
                mx = np.array([t[0] + 0.45, 1.85, t[2] + 0.45])
            by_cat[cat].append({
                "handle": h,
                "category": cat,
                "aabb_min": [round(float(x), 4) for x in mn],
                "aabb_max": [round(float(x), 4) for x in mx],
                "center": [round(float(x), 4) for x in (0.5 * (mn + mx))],
            })

    return by_cat


def horiz_dist_to_aabb(pos, aabb_min, aabb_max):
    """2D horizontal distance from agent (x, z) to an object's 3D AABB exterior."""
    x, z = float(pos[0]), float(pos[2])
    dx = max(aabb_min[0] - x, 0.0, x - aabb_max[0])
    dz = max(aabb_min[2] - z, 0.0, z - aabb_max[2])
    return math.hypot(dx, dz)


def sample_instance_viewpoints(sim, inst, margin=1.0, step=0.25, floor_y=0.0):
    """Sample valid navigable viewpoints within `margin` (1.0m) of an object's 3D AABB exterior."""
    pf = sim.pathfinder
    mn, mx = inst["aabb_min"], inst["aabb_max"]
    xs = np.arange(mn[0] - margin, mx[0] + margin + 1e-6, step)
    zs = np.arange(mn[2] - margin, mx[2] + margin + 1e-6, step)
    vps = []
    seen = set()
    for x in xs:
        for z in zs:
            d_ext = horiz_dist_to_aabb((x, floor_y, z), mn, mx)
            if d_ext > margin:
                continue
            cand = np.array([x, floor_y, z], dtype=np.float32)
            snapped = pf.snap_point(cand)
            if np.any(np.isnan(snapped)):
                continue
            if abs(float(snapped[1]) - floor_y) > 0.45:
                continue
            if horiz_dist_to_aabb(snapped, mn, mx) > margin + 0.05:
                continue
            if pf.distance_to_closest_obstacle(snapped) < 0.08:
                continue
            key = (round(float(snapped[0]) * 5), round(float(snapped[2]) * 5))
            if key not in seen:
                seen.add(key)
                vps.append([round(float(snapped[0]), 4), round(float(snapped[1]), 4), round(float(snapped[2]), 4)])
    return vps


def multi_goal_geodesic(sim, pos, viewpoints):
    """Exact Habitat ObjectNav geodesic distance to the nearest valid target viewpoint."""
    import habitat_sim
    if not viewpoints:
        return float("inf")
    path = habitat_sim.MultiGoalShortestPath()
    path.requested_start = np.asarray(pos, dtype=np.float32)
    path.requested_ends = [np.asarray(v, dtype=np.float32) for v in viewpoints]
    if sim.pathfinder.find_path(path):
        return float(path.geodesic_distance)
    return float("inf")


def is_in_success_region(sim, pos, instances, viewpoints, success_radius=1.0):
    """Habitat ObjectNav success check: within 1.0m of any target AABB exterior AND geodesically reachable nearby (no cross-wall false positive)."""
    dtg = multi_goal_geodesic(sim, pos, viewpoints)
    min_box = min(horiz_dist_to_aabb(pos, inst["aabb_min"], inst["aabb_max"]) for inst in instances)
    # Must be geodesically near a valid viewpoint (<= 0.35m) OR (within 1.0m of AABB and geodesic <= 1.0m to viewpoint)
    in_region = (dtg <= 0.35) or (min_box <= success_radius and dtg <= 1.0)
    return in_region, dtg, min_box


def is_facing_target_close(pos, yaw, instances, max_dist=4.0, half_fov_deg=42.0):
    """Check if agent at (pos, yaw) is closely facing any instance of target category (used to prevent trivial step-0 spawns)."""
    for inst in instances:
        c = inst["center"]
        dx = c[0] - float(pos[0])
        dz = c[2] - float(pos[2])
        dist = math.hypot(dx, dz)
        if dist > max_dist:
            continue
        ang = math.atan2(-dx, -dz) - yaw
        ang = (ang + math.pi) % (2.0 * math.pi) - math.pi
        if abs(math.degrees(ang)) <= half_fov_deg:
            return True
    return False


def build_objectnav_prompt(use_harness, category, clear, avail_slots, masked_slots, spinning, frontier_info=None, step_idx=0):
    """Coordinate-free ObjectNav prompt (ZERO goal distance, ZERO bearing, ZERO map ground truth)."""
    cat_name = CATEGORY_DISPLAY.get(category, category)
    lines = [
        "You are an indoor mobile robot searching for a target object using only your front camera.",
        f"Target object: {cat_name}.",
        f"Rule: explore rooms until the {cat_name} is clearly visible right in front of you within ~1 m, then choose 0 (stop). "
        f"Do NOT choose 0 if you do not clearly see the {cat_name} at close range.",
    ]
    if use_harness:
        lines.append(
            "Visual markers: fixed slots 1=L40, 2=L20, 3=Straight, 4=R20, 5=R40; "
            "cyan circle = open toward unexplored frontier, green circle = open corridor, orange = visited, red X = blocked."
        )
        if frontier_info is not None:
            f_slots = frontier_info.get("frontier_slots", [])
            v_slots = frontier_info.get("visited_slots", [])
            area = frontier_info.get("explored_area_m2", 0.0)
            mem_parts = [f"Explored area: {area:.1f} m^2 (step {step_idx})."]
            if f_slots:
                mem_parts.append(f"Unexplored frontier slots: {f_slots}.")
            if v_slots:
                mem_parts.append(f"Recently visited slots: {v_slots}.")
            if not avail_slots:
                be = frontier_info.get("best_escape", 6)
                mem_parts.append(f"All forward slots 1-5 blocked; escape turn {be} faces more unexplored area.")
            if masked_slots:
                mem_parts.append(f"Loop-masked slots (disabled): {masked_slots}.")
            if spinning:
                mem_parts.append("Recent motion looped in place; prefer an unexplored frontier slot.")
            lines.append("Exploration memory: " + " ".join(mem_parts))

    lines.append("Options:")
    lines.append(f"0: stop (ONLY when you clearly see the {cat_name} within ~1 m)")
    if not use_harness:
        valid = [0, 1, 2, 3, 4, 5]
        for s in (1, 2, 3, 4, 5):
            lines.append(f"{s}: {SLOT_DESC[s]}")
    else:
        valid = [0] + list(avail_slots)
        if avail_slots:
            tags = (frontier_info or {}).get("slot_tags", {})
            for s in avail_slots:
                tag = tags.get(s, "open")
                lines.append(f"{s}: {SLOT_DESC[s]} (free {min(clear[s], 4.5):.1f} m, {tag})")
        else:
            valid.extend([6, 7])
            lines.append("6: rotate left 60 deg in place (escape blocked view)")
            lines.append("7: rotate right 60 deg in place (escape blocked view)")

    lines.append("Reply with ONLY the single option digit.")
    return "\n".join(lines), valid


def compute_objectnav_metrics(
    geo_start,
    final_dtg,
    min_dtg,
    stopped,
    in_success_at_stop,
    ever_in_success,
    path_length,
    path_at_first_reach,
    collisions,
    steps,
    vlm_calls,
    skipped_steps,
    intervened_steps,
    step_latencies,
):
    auto_succ = bool(stopped and in_success_at_stop)
    oracle_succ = bool(ever_in_success)
    premature_stop = bool(stopped and not in_success_at_stop)

    denom = max(path_length, geo_start, 1e-6)
    auto_spl = float(geo_start / denom) if auto_succ else 0.0
    if oracle_succ and path_at_first_reach is not None:
        oracle_spl = float(geo_start / max(path_at_first_reach, geo_start, 1e-6))
    else:
        oracle_spl = 0.0

    # Standard Habitat ObjectNav Soft-SPL
    progress = max(0.0, 1.0 - min(float(final_dtg), float(geo_start)) / max(float(geo_start), 1e-6))
    soft_spl = float(progress * (geo_start / denom))

    return {
        "autonomous_success": int(auto_succ),
        "autonomous_spl": round(auto_spl, 6),
        "oracle_stop_success": int(oracle_succ),
        "oracle_stop_spl": round(oracle_spl, 6),
        "soft_spl": round(soft_spl, 6),
        "final_dtg": round(float(final_dtg), 4),
        "min_dtg": round(float(min_dtg), 4),
        "path_length": round(float(path_length), 4),
        "collisions": int(collisions),
        "premature_stop": int(premature_stop),
        "steps": int(steps),
        "vlm_calls": int(vlm_calls),
        "skipped_steps": int(skipped_steps),
        "intervened_steps": int(intervened_steps),
        "intervention_rate": round(float(intervened_steps) / max(steps, 1), 4),
        "mean_step_latency_s": round(float(np.mean(step_latencies)) if step_latencies else 0.0, 5),
    }


def aggregate_objectnav_metrics(episodes_list, peak_vram_gb):
    if not episodes_list:
        return {}
    n = len(episodes_list)
    total_steps = sum(r["steps"] for r in episodes_list)
    total_interv = sum(r["intervened_steps"] for r in episodes_list)
    return {
        "num_episodes": n,
        "autonomous_sr_pct": round(100.0 * float(np.mean([r["autonomous_success"] for r in episodes_list])), 2),
        "autonomous_spl_pct": round(100.0 * float(np.mean([r["autonomous_spl"] for r in episodes_list])), 2),
        "oracle_stop_sr_pct": round(100.0 * float(np.mean([r["oracle_stop_success"] for r in episodes_list])), 2),
        "oracle_stop_spl_pct": round(100.0 * float(np.mean([r["oracle_stop_spl"] for r in episodes_list])), 2),
        "soft_spl_pct": round(100.0 * float(np.mean([r["soft_spl"] for r in episodes_list])), 2),
        "mean_final_dtg_m": round(float(np.mean([r["final_dtg"] for r in episodes_list])), 3),
        "mean_min_dtg_m": round(float(np.mean([r["min_dtg"] for r in episodes_list])), 3),
        "collisions_per_ep": round(float(np.mean([r["collisions"] for r in episodes_list])), 3),
        "premature_stop_pct": round(100.0 * float(np.mean([r["premature_stop"] for r in episodes_list])), 2),
        "avg_latency_s": round(float(np.mean([r["mean_step_latency_s"] for r in episodes_list])), 4),
        "peak_vram_gb": round(float(peak_vram_gb), 2),
        "harness_intervention_pct": round(100.0 * total_interv / max(total_steps, 1), 2),
        "total_skip_count": int(sum(r["skipped_steps"] for r in episodes_list)),
        "vlm_calls_per_ep": round(float(np.mean([r["vlm_calls"] for r in episodes_list])), 2),
        "steps_per_ep": round(float(np.mean([r["steps"] for r in episodes_list])), 2),
    }
