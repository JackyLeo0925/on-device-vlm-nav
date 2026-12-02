"""Physical-Visual Harness: tilted depth projection, 8-frame ego obstacle memory, fixed-slot UI & anti-loop."""
import math
import numpy as np
import cv2

FWD_STEP = 0.5
CAM_H = 1.15
PITCH_DEG = -15.0
ALPHA = math.radians(15.0)
COS_A, SIN_A = math.cos(ALPHA), math.sin(ALPHA)
HFOV = 90.0
RES = 512
FOC = (RES / 2) / math.tan(math.radians(HFOV / 2))

CORRIDOR_HALF_W = 0.18
MIN_CLEAR = 0.72
SLOT_ANGLES = {1: 40, 2: 20, 3: 0, 4: -20, 5: -40}


def depth_to_body_obstacles(depth):
    d = depth[::4, ::4]
    vs, us = np.mgrid[0:RES:4, 0:RES:4]
    z, u, v = d.reshape(-1), us.reshape(-1), vs.reshape(-1)
    ok = (z > 0.08) & (z < 8.0)
    z, u, v = z[ok], u[ok], v[ok]
    xc = (u - RES / 2) * z / FOC
    yc = -(v - RES / 2) * z / FOC
    h_rel = CAM_H + yc * COS_A - z * SIN_A
    z_hor = yc * SIN_A + z * COS_A
    m = (h_rel > 0.12) & (h_rel < 1.45) & (z_hor > 0.05)
    return xc[m], z_hor[m], u[m]


def single_frame_clearance(depth):
    xb, zb, u_obs = depth_to_body_obstacles(depth)
    left_edge = float(zb[u_obs < 56].min()) if np.any(u_obs < 56) else 1.5
    right_edge = float(zb[u_obs > RES - 56].min()) if np.any(u_obs > RES - 56) else 1.5
    out = {}
    for sid, th in SLOT_ANGLES.items():
        t = math.radians(th)
        along = -xb * math.sin(t) + zb * math.cos(t)
        lat = np.abs(xb * math.cos(t) + zb * math.sin(t))
        sel = (along > 0.05) & (lat < CORRIDOR_HALF_W)
        c = float(along[sel].min()) if np.any(sel) else 4.5
        if sid == 1 and left_edge < 0.68:
            c = min(c, left_edge)
        if sid == 5 and right_edge < 0.68:
            c = min(c, right_edge)
        out[sid] = c
    return out


class LocalObstacleMemory:
    def __init__(self, max_frames=8):
        self.frames = []
        self.max_frames = max_frames

    def update_and_query(self, depth, pos, yaw):
        xb, zb, u_obs = depth_to_body_obstacles(depth)
        if len(xb) > 500:
            idx = np.linspace(0, len(xb) - 1, 500, dtype=int)
            xb_s, zb_s = xb[idx], zb[idx]
        else:
            xb_s, zb_s = xb, zb
        cy, sy = math.cos(yaw), math.sin(yaw)
        xw = pos[0] + xb_s * cy - zb_s * sy
        zw = pos[2] - xb_s * sy - zb_s * cy
        self.frames.append((xw, zw))
        if len(self.frames) > self.max_frames:
            self.frames.pop(0)

        all_xw = np.concatenate([f[0] for f in self.frames]) if self.frames else np.empty(0)
        all_zw = np.concatenate([f[1] for f in self.frames]) if self.frames else np.empty(0)
        dx, dz = all_xw - pos[0], all_zw - pos[2]
        x_mem = dx * cy - dz * sy
        z_mem = -dx * sy - dz * cy
        X = np.concatenate([xb, x_mem])
        Z = np.concatenate([zb, z_mem])

        left_edge = float(zb[u_obs < 56].min()) if np.any(u_obs < 56) else 1.5
        right_edge = float(zb[u_obs > RES - 56].min()) if np.any(u_obs > RES - 56) else 1.5
        out = {}
        for sid, th in SLOT_ANGLES.items():
            t = math.radians(th)
            along = -X * math.sin(t) + Z * math.cos(t)
            lat = np.abs(X * math.cos(t) + Z * math.sin(t))
            sel = (along > 0.05) & (lat < CORRIDOR_HALF_W)
            c = float(along[sel].min()) if np.any(sel) else 4.5
            if sid == 1 and left_edge < 0.68:
                c = min(c, left_edge)
            if sid == 5 and right_edge < 0.68:
                c = min(c, right_edge)
            out[sid] = c
        return out


class OdomAntiLoop:
    def __init__(self, cell_size=0.45):
        self.cell_size = cell_size
        self.visits = {}
        self.history = []

    def _cell(self, x, z):
        return (int(math.floor(x / self.cell_size)), int(math.floor(z / self.cell_size)))

    def record(self, pos, yaw, action=None):
        c = self._cell(pos[0], pos[2])
        self.visits[c] = self.visits.get(c, 0) + 1
        self.history.append((float(pos[0]), float(pos[2]), float(yaw), action))

    def projected_visits(self, pos, yaw, slot_id):
        th = yaw + math.radians(SLOT_ANGLES[slot_id])
        nx = pos[0] - FWD_STEP * math.sin(th)
        nz = pos[2] - FWD_STEP * math.cos(th)
        return self.visits.get(self._cell(nx, nz), 0)

    def get_loop_masked_slots(self, pos, yaw, safe_slots):
        revisited = [s for s in safe_slots if self.projected_visits(pos, yaw, s) >= 2]
        if len(revisited) >= len(safe_slots):
            revisited = []
        spinning = False
        if len(self.history) >= 4:
            x0, z0 = self.history[-4][0], self.history[-4][1]
            x1, z1 = self.history[-1][0], self.history[-1][1]
            if math.hypot(x1 - x0, z1 - z0) < 0.35:
                spinning = True
        return revisited, spinning


def project_floor(th_deg, D=1.6):
    t = math.radians(th_deg)
    xb, zb, dy = -D * math.sin(t), D * math.cos(t), -CAM_H
    zc = zb * COS_A - dy * SIN_A
    yc = zb * SIN_A + dy * COS_A
    u = int(np.clip(RES / 2 + FOC * xb / zc, 26, RES - 26))
    v = int(np.clip(RES / 2 - FOC * yc / zc, 55, RES - 28))
    return u, v


def draw_harness_overlay(rgb, clear, safe_slots, masked_slots):
    """Fixed slots 1..5 without oracle arrival cues, plus 6/7 escape badges when 1..5 are all blocked."""
    img = rgb.copy()
    for sid, th in SLOT_ANGLES.items():
        if sid not in safe_slots:
            u, v = project_floor(th, D=1.35)
            cv2.drawMarker(img, (u, v), (235, 40, 40), cv2.MARKER_TILTED_CROSS, 20, 3)
        else:
            d_proj = float(np.clip(clear[sid] - 0.25, 1.15, 2.0))
            u, v = project_floor(th, D=d_proj)
            color = (220, 150, 20) if sid in masked_slots else (0, 195, 60)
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
