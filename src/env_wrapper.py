"""Habitat-Sim environment wrapper supporting ReplicaCAD & Cross-Domain GLB scenes + depth noise."""
import os
import math
os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
os.environ.setdefault("MAGNUM_LOG", "quiet")
import numpy as np
import cv2
from .harness import FWD_STEP, CAM_H, PITCH_DEG, HFOV, RES, SLOT_ANGLES


def make_sim(scene_id, scene_dataset_cfg=None, navmesh_path=None, sim_gpu=-1):
    import habitat_sim
    sc = habitat_sim.SimulatorConfiguration()
    sc.scene_id = scene_id
    if scene_dataset_cfg:
        sc.scene_dataset_config_file = scene_dataset_cfg
        sc.enable_physics = True  # Required so ReplicaCAD URDF furniture (fridge/counter/doors) renders in RGB+Depth
    else:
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
    actions = {"move_forward": A("move_forward", U(amount=FWD_STEP))}
    for d in (20, 40, 60):
        actions[f"turn_left_{d}"] = A("turn_left", U(amount=float(d)))
        actions[f"turn_right_{d}"] = A("turn_right", U(amount=float(d)))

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


def geodesic_dist(sim, a, b):
    import habitat_sim
    p = habitat_sim.ShortestPath()
    p.requested_start = np.asarray(a, dtype=np.float32)
    p.requested_end = np.asarray(b, dtype=np.float32)
    return float(p.geodesic_distance) if sim.pathfinder.find_path(p) else float("inf")


def yaw_to_quat(yaw_rad):
    import quaternion
    return quaternion.quaternion(math.cos(yaw_rad / 2.0), 0.0, math.sin(yaw_rad / 2.0), 0.0)


def quat_to_yaw(rot):
    from habitat_sim.utils.common import quat_rotate_vector
    f = quat_rotate_vector(rot, np.array([0.0, 0.0, -1.0]))
    return math.atan2(-f[0], -f[2])


def goal_polar(state, goal):
    v = np.asarray(goal) - np.asarray(state.position)
    ang = math.atan2(-v[0], -v[2]) - quat_to_yaw(state.rotation)
    ang = (ang + math.pi) % (2.0 * math.pi) - math.pi
    return float(np.hypot(v[0], v[2])), math.degrees(ang)


def slot_to_actions(slot_id):
    if slot_id == 0:
        return ["stop"]
    if slot_id == 6:
        return ["turn_left_60"]
    if slot_id == 7:
        return ["turn_right_60"]
    th = SLOT_ANGLES[slot_id]
    if th == 0:
        return ["move_forward"]
    return [f"turn_{'left' if th > 0 else 'right'}_{abs(th)}", "move_forward"]


def inject_depth_noise(depth, rng, sigma=0.05, drop_prob=0.10):
    """Gaussian depth noise (sigma=0.05m) + 10% random pixel dropout to zero."""
    noisy = depth.astype(np.float32) + rng.normal(0.0, sigma, size=depth.shape).astype(np.float32)
    noisy = np.clip(noisy, 0.0, None)
    drop_mask = rng.random(size=depth.shape) < drop_prob
    noisy[drop_mask] = 0.0
    return noisy


def annotate_frame(img, lines):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (RES, 20 * len(lines) + 8), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(out, line, (6, 18 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
    return out
