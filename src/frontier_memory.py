"""Lightweight sensor-only 2D explored-grid & frontier memory (0.5m resolution, zero map ground truth)."""
import math
import numpy as np
import cv2
from .harness import CAM_H, COS_A, SIN_A, RES, FOC, SLOT_ANGLES, FWD_STEP, project_floor


class FrontierMemory:
    """Tracks visited cells and depth-observed free/explored cells purely from self-odometry & RGB-D."""

    def __init__(self, cell_size=0.5, max_obs_range=3.5):
        self.cell_size = float(cell_size)
        self.max_obs_range = float(max_obs_range)
        self.visited = {}        # (gx, gz) -> visit count
        self.explored = set()    # set of (gx, gz) observed by depth camera
        self.stale_steps = 0     # consecutive steps with 0 newly explored cells

    def _cell(self, x, z):
        return (int(math.floor(x / self.cell_size)), int(math.floor(z / self.cell_size)))

    def update(self, depth, pos, yaw):
        """Update visited & explored 2D grid from current pose and depth frame."""
        cx, cz = self._cell(pos[0], pos[2])
        self.visited[(cx, cz)] = self.visited.get((cx, cz), 0) + 1
        prev_n = len(self.explored)
        self.explored.add((cx, cz))

        # Project downsampled depth pixels to horizontal ego coordinates
        d = depth[::8, ::8]
        vs, us = np.mgrid[0:RES:8, 0:RES:8]
        z, u, v = d.reshape(-1), us.reshape(-1), vs.reshape(-1)
        ok = (z > 0.15) & (z < self.max_obs_range)
        z, u, v = z[ok], u[ok], v[ok]
        if len(z) > 0:
            xc = (u - RES / 2) * z / FOC
            yc = -(v - RES / 2) * z / FOC
            z_hor = yc * SIN_A + z * COS_A
            valid = (z_hor > 0.15) & (z_hor < self.max_obs_range)
            xb, zb = xc[valid], z_hor[valid]
            if len(xb) > 0:
                cy, sy = math.cos(yaw), math.sin(yaw)
                # Mark endpoints and midpoints along observed rays as explored
                for frac in (0.4, 0.75, 1.0):
                    xw = pos[0] + (xb * frac) * cy - (zb * frac) * sy
                    zw = pos[2] - (xb * frac) * sy - (zb * frac) * cy
                    gxs = np.floor(xw / self.cell_size).astype(int)
                    gzs = np.floor(zw / self.cell_size).astype(int)
                    for gx, gz in zip(gxs.tolist(), gzs.tolist()):
                        self.explored.add((gx, gz))

        newly_explored = len(self.explored) - prev_n
        if newly_explored == 0:
            self.stale_steps += 1
        else:
            self.stale_steps = 0
        return newly_explored

    def _ray_frontier_score(self, pos, yaw, angle_deg, max_dist):
        """Count unexplored cells along and just beyond a candidate direction."""
        th = yaw + math.radians(angle_deg)
        unexplored = 0
        # Sample along the ray from 0.75m to min(max_dist + 1.0, 4.0)
        reach = min(max(max_dist, 0.75) + 1.0, 4.0)
        dist = 0.75
        seen = set()
        while dist <= reach:
            nx = pos[0] - dist * math.sin(th)
            nz = pos[2] - dist * math.cos(th)
            c = self._cell(nx, nz)
            if c not in seen:
                seen.add(c)
                if c not in self.explored:
                    unexplored += 1
            dist += self.cell_size
        return unexplored

    def _next_step_visits(self, pos, yaw, slot_id):
        th = yaw + math.radians(SLOT_ANGLES[slot_id])
        nx = pos[0] - FWD_STEP * math.sin(th)
        nz = pos[2] - FWD_STEP * math.cos(th)
        return self.visited.get(self._cell(nx, nz), 0)

    def summarize_slots(self, pos, yaw, clear, avail_slots):
        """Classify candidate slots into unexplored frontier vs visited vs explored."""
        frontier_scores = {}
        visit_counts = {}
        slot_tags = {}
        frontier_slots = []
        visited_slots = []

        for s in avail_slots:
            fscore = self._ray_frontier_score(pos, yaw, SLOT_ANGLES[s], clear.get(s, 1.5))
            vcnt = self._next_step_visits(pos, yaw, s)
            frontier_scores[s] = fscore
            visit_counts[s] = vcnt
            if fscore >= 2 and vcnt == 0:
                slot_tags[s] = "unexplored frontier"
                frontier_slots.append(s)
            elif vcnt >= 1:
                slot_tags[s] = "visited"
                visited_slots.append(s)
            elif fscore >= 1:
                slot_tags[s] = "unexplored frontier"
                frontier_slots.append(s)
            else:
                slot_tags[s] = "explored"

        # Choose better escape turn (6=left 60, 7=right 60) based on unexplored cells in each sector
        left_score = (
            self._ray_frontier_score(pos, yaw, 60, 2.5)
            + self._ray_frontier_score(pos, yaw, 90, 2.5)
        )
        right_score = (
            self._ray_frontier_score(pos, yaw, -60, 2.5)
            + self._ray_frontier_score(pos, yaw, -90, 2.5)
        )
        best_escape = 6 if left_score >= right_score else 7

        return {
            "frontier_scores": frontier_scores,
            "visit_counts": visit_counts,
            "slot_tags": slot_tags,
            "frontier_slots": frontier_slots,
            "visited_slots": visited_slots,
            "best_escape": best_escape,
            "left_frontier_score": left_score,
            "right_frontier_score": right_score,
            "explored_area_m2": round(len(self.explored) * (self.cell_size ** 2), 1),
        }


def draw_objectnav_overlay(rgb, clear, safe_slots, masked_slots, frontier_slots=None):
    """Draw fixed slots 1..5 (cyan ring = unexplored frontier, green = open, orange = visited, red X = blocked) + 6/7 escape."""
    frontier_set = set(frontier_slots or [])
    img = rgb.copy()
    for sid, th in SLOT_ANGLES.items():
        if sid not in safe_slots:
            u, v = project_floor(th, D=1.35)
            cv2.drawMarker(img, (u, v), (235, 40, 40), cv2.MARKER_TILTED_CROSS, 20, 3)
        else:
            d_proj = float(np.clip(clear[sid] - 0.25, 1.15, 2.0))
            u, v = project_floor(th, D=d_proj)
            if sid in masked_slots:
                color = (220, 150, 20)
            elif sid in frontier_set:
                color = (0, 180, 220)  # Cyan-blue for unexplored frontier
            else:
                color = (0, 195, 60)   # Green for open explored corridor
            cv2.circle(img, (u, v), 18, color, -1)
            cv2.circle(img, (u, v), 18, (255, 255, 255), 2)
            cv2.putText(img, str(sid), (u - 8, v + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2)
    if len(safe_slots) == 0:
        for x0, x1, txt in [(14, 214, "<< 6: LEFT 60"), (RES - 214, RES - 14, "7: RIGHT 60 >>")]:
            y0, y1 = 225, 285
            cv2.rectangle(img, (x0, y0), (x1, y1), (20, 130, 220), -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 3)
            cv2.putText(img, txt, (x0 + 12, y0 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 255, 255), 2)
    return img
