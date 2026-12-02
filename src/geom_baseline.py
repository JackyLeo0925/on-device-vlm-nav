"""G0 Pure Geometric Baseline: depth obstacle filtering + PointGoal bearing follower (no VLM, no map GT)."""
import math
import time
from .harness import SLOT_ANGLES, MIN_CLEAR, single_frame_clearance, OdomAntiLoop


class PureGeometricAgent:
    """Classical local geometric baseline using ONLY current depth, PointGoal (dist_e, ang) & own odometry."""

    def __init__(self):
        self.odom = None

    def reset(self):
        self.odom = OdomAntiLoop(cell_size=0.45)

    def act(self, depth, dist_e, ang_deg, cur_pos, cur_yaw):
        t0 = time.time()
        self.odom.record(cur_pos, cur_yaw, None)

        # 1. Stop rule based purely on onboard PointGoal Euclidean sensor
        if dist_e < 1.00:
            return 0, "GEOM_STOP", time.time() - t0, False

        # 2. Single-frame depth clearance along unified 1..5 corridors
        clear = single_frame_clearance(depth)
        safe_slots = [s for s in (1, 2, 3, 4, 5) if clear[s] >= MIN_CLEAR]
        intervened = len(safe_slots) < 5

        if not safe_slots:
            # Escape turn toward goal bearing side (unified rule when 1..5 all blocked)
            esc = 6 if ang_deg >= 0.0 else 7
            return esc, f"GEOM_ESC({esc})", time.time() - t0, True

        # Avoid revisiting immediate dead-end cells if alternatives exist
        masked, _ = self.odom.get_loop_masked_slots(cur_pos, cur_yaw, safe_slots)
        candidates = [s for s in safe_slots if s not in masked] or safe_slots
        if masked:
            intervened = True

        # Score candidates: align with goal bearing while preferring safer clearance
        def score(s):
            ang_diff = abs(((SLOT_ANGLES[s] - ang_deg + 180.0) % 360.0) - 180.0)
            clear_bonus = min(clear[s], 3.0) * 6.0
            return -ang_diff + clear_bonus

        best = max(candidates, key=score)
        return best, f"GEOM({best})", time.time() - t0, intervened
