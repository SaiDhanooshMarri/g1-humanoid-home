"""Head-camera perception for the floor pick: where is the mug?

Camera: an RGB-D camera in the G1's head, pitched 47.6 deg down with a 58 deg vertical field of view (the robot's own
depth camera has about this mount and view). Images are 176 x 104 at 10 Hz.
Network: a small convolutional encoder-decoder that finds the mug centre as a soft-argmax over a heat map plus a
depth, and says how sure it is (Laplace scale). About 0.4 M weights. The handle is only 1-2 pixels wide in this image;
its direction could not be learned reliably and is not needed (the grasp works with the handle under any finger).
Tracking: the mug stands still on the floor, so the estimates of all frames are fused, weighted by their certainty,
until the fingertips touch. At the grasp the finger contacts correct the estimate; after it the mug pose follows from
the hand (joint angles only).

Concepts used: domain randomisation (Tobin et al.); soft-argmax keypoints (spatial softmax, Levine et al.);
encoder-decoder with skip connections (Ronneberger et al.); heteroscedastic regression (Kendall and Gal).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np

import home_scene as hs

HERE = Path(__file__).resolve().parent
W, H, FOVY, PITCH = 176, 104, 58.0, 47.6
CAM_POS = np.array([0.058, 0.0175, 0.43])
F = 0.5 * H / np.tan(np.radians(FOVY / 2))          # focal length in pixels
NET = os.environ.get("MUG_NET", str(HERE / "runs" / "mug_net.pt"))
MUG_START = np.array([*hs.MUG_FLOOR_XY, hs.MUG_HH])  # where mugs are usually left (prior before the first look)


# ------------------------------------------------------------------ camera and look of the scene
def cam_rot(pitch_deg):
    a = np.radians(pitch_deg)
    z = np.array([-np.cos(a), 0, np.sin(a)])
    x = np.array([0, -1.0, 0])
    return np.column_stack([x, np.cross(z, x), z])


def randomize_look(m, base, rng, strength=1.0):
    """Random lights, surface textures and colours (rendering only, the physics is untouched)."""
    s = strength
    m.light_diffuse[:] = np.clip(base["light"] * rng.uniform(1 - 0.55 * s, 1 + 0.6 * s, (m.nlight, 1))
                                 * (1 + 0.12 * s * rng.uniform(-1, 1, (m.nlight, 3))), 0, 1)
    m.light_pos[:] = base["lpos"] + s * rng.uniform(-0.5, 0.5, (m.nlight, 3)) * [1, 1, 0.3]
    m.vis.headlight.ambient[:] = 0.28 * rng.uniform(1 - 0.5 * s, 1 + 0.8 * s)
    m.mat_texid[:] = base["texid"]
    m.mat_rgba[:] = base["rgba"]
    for name in ("floor", "wood_light", "wood_dark"):
        k = m.material(name).id
        if rng.random() < 0.6 * s:
            m.mat_texid[k] = base["texid"][m.material(str(rng.choice(TEXTURED))).id]
        m.mat_rgba[k, :3] = np.clip(base["rgba"][k, :3] * (1 + s * rng.uniform(-0.45, 0.25)
                                                           + 0.15 * s * rng.uniform(-1, 1, 3)), 0.05, 1)
    k = m.material("mug_green").id
    if rng.random() < 0.85 * s:
        m.mat_rgba[k, :3] = rng.uniform(0.05, 0.95, 3)
    m.mat_rgba[m.material("cardboard").id, :3] = np.clip(base["rgba"][m.material("cardboard").id, :3]
                                                         + 0.2 * s * rng.uniform(-1, 1, 3), 0, 1)


TEXTURED = ["floor", "wood_light", "wood_dark", "tiles", "stone", "fabric", "wall", "linen"]


class HeadCam:
    """One renderer per process, on its own copy of the scene (software rendering allows one context at a time)."""
    _one = None

    @classmethod
    def get(cls):
        if cls._one is None:
            cls._one = cls()
        return cls._one

    def __init__(self):
        self.m, self.d = hs.build("floor")
        m = self.m
        m.vis.quality.shadowsize, m.vis.quality.offsamples = 1024, 0
        for n in ("ceiling_spot_living", "ceiling_spot_work"):
            m.light_castshadow[m.light(n).id] = 0
        self.c = m.camera("head_cam").id
        m.cam_fovy[self.c] = FOVY
        self.set_mount()
        self.base = dict(light=m.light_diffuse.copy(), lpos=m.light_pos.copy(), texid=m.mat_texid.copy(),
                         rgba=m.mat_rgba.copy())
        self.r = mujoco.Renderer(m, H, W)
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

    def set_mount(self, dpos=0.0, drot=(0.0, 0.0, 0.0)):
        """Camera mount with a small offset (m, rotation vector in rad)."""
        R = np.zeros(9)
        q = np.zeros(4)
        ang = float(np.linalg.norm(drot))
        mujoco.mju_axisAngle2Quat(q, np.asarray(drot, float) / ang if ang > 0 else np.array([1.0, 0, 0]), ang)
        mujoco.mju_quat2Mat(R, q)
        mujoco.mju_mat2Quat(q, (R.reshape(3, 3) @ cam_rot(PITCH)).flatten())
        self.m.cam_quat[self.c] = q
        self.m.cam_pos[self.c] = CAM_POS + dpos

    def shoot(self, qpos, shadow=True):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(shadow)
        self.r.update_scene(self.d, "head_cam")
        rgb = self.r.render().copy()
        self.r.enable_depth_rendering()
        z = self.r.render().copy()
        self.r.disable_depth_rendering()
        return rgb, z, self.d.cam_xpos[self.c].copy(), self.d.cam_xmat[self.c].reshape(3, 3).copy()


def sensor_noise(rgb, z, rng):
    """Image noise, depth noise that grows with distance, and missing depth pixels."""
    rgb = np.clip(rgb.astype(np.float32) + rng.normal(0, 4, rgb.shape), 0, 255).astype(np.uint8)
    z = z + rng.normal(0, 1, z.shape) * (0.002 + 0.004 * z ** 2)
    e = np.maximum(np.abs(np.diff(z, axis=0, prepend=z[:1])), np.abs(np.diff(z, axis=1, prepend=z[:, :1])))
    z[(rng.random(z.shape) < 0.01) | ((e > 0.03) & (rng.random(z.shape) < 0.4)) | (z < 0.2) | (z > 3)] = 0
    return rgb, z.astype(np.float32)


# ------------------------------------------------------------------ network
def make_net():
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn

    def block(i, o, s=1, d=1):
        return nn.Sequential(nn.Conv2d(i, o, 3, s, d, dilation=d, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))

    class MugNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = block(4, 16, 2)
            self.b = nn.Sequential(block(16, 32, 2), block(32, 32))
            self.c = nn.Sequential(block(32, 64, 2), block(64, 64))
            self.e = nn.Sequential(block(64, 96, 2), block(96, 96, 1, 2), block(96, 64))
            self.u1 = block(128, 48)
            self.u2 = block(80, 48)
            self.head = nn.Conv2d(48, 2, 1)          # heat map, depth map
            self.unc = nn.Sequential(nn.Linear(64 + 2, 48), nn.ReLU(True), nn.Linear(48, 1))
            v, u = torch.meshgrid(torch.arange(H // 4) * 4 + 1.5, torch.arange(W // 4) * 4 + 1.5, indexing="ij")
            self.register_buffer("u", u.flatten())
            self.register_buffer("v", v.flatten())

        def forward(self, x):
            b = self.b(self.a(x))
            c = self.c(b)
            e = self.e(c)
            y = self.u1(torch.cat([c, Fn.interpolate(e, size=c.shape[2:], mode="nearest")], 1))
            y = self.u2(torch.cat([b, Fn.interpolate(y, size=b.shape[2:], mode="nearest")], 1))
            o = self.head(y).flatten(2)
            p = torch.softmax(o[:, 0], -1)
            u, v = (p * self.u).sum(-1), (p * self.v).sum(-1)
            z = (p * (0.7 + 0.5 * o[:, 1])).sum(-1)
            spread = torch.log(1 + (p * ((self.u - u[:, None]) ** 2 + (self.v - v[:, None]) ** 2)).sum(-1))
            peak = torch.log(p.max(-1).values + 1e-6)
            logb = self.unc(torch.cat([e.mean((2, 3)), spread[:, None], peak[:, None]], 1))[:, 0] - 4.0
            # pixel + depth -> camera frame (x right, y up, looking along -z)
            P = torch.stack([(u + 0.5 - W / 2) * z / F, -(v + 0.5 - H / 2) * z / F, -z], -1)
            return P, logb, torch.stack([u, v], -1)
    return MugNet()


def to_input(rgb, z):
    """uint8 image (h, w, 3) and depth (m, 0 = missing) -> float array (4, h, w)."""
    return np.concatenate([rgb.astype(np.float32).transpose(2, 0, 1) / 127.5 - 1, (z[None] - 0.7) * 2 * (z[None] > 0)
                           - 2.0 * (z[None] == 0)]).astype(np.float32)


_net = None


def load_net():
    global _net
    if _net is None:
        import torch
        torch.set_num_threads(1)
        _net = make_net()
        _net.load_state_dict(torch.load(NET, map_location="cpu", weights_only=True))
        _net.eval()
    return _net


# ------------------------------------------------------------------ perception inside an episode
class Perception:
    """mode "camera": estimate from head-camera images; mode "exact": simulator pose (reference).

    Both modes run the same controller. Only the pose handed over before the grasp differs: once the mug is held, its
    pose always comes from the hand pose and the grip measured at the grasp, never from the simulator."""

    PERIOD = 0.1
    JUMP = None

    def __init__(self, ep, mode, seed, look=1.0, calib=1.0, keep=False):
        self.ep, self.mode, self.keep = ep, mode, keep
        self.rng = np.random.default_rng([seed, 77])
        self.held, self.looking, self.t_next = None, True, 0.0
        self.jump, self.far = self.JUMP, 0        # jump (m): start the average again when the mug is seen elsewhere (it was moved)
        self.log, self.shots = [], []
        self.reset()
        if mode == "camera":
            self.cam, self.net = HeadCam.get(), load_net()
            randomize_look(self.cam.m, self.cam.base, self.rng, look)
            # the controller believes in the nominal mount; the real one is a little off (calibration error)
            self.cam.set_mount(self.rng.normal(0, 0.002, 3) * calib, self.rng.normal(0, np.radians(0.3), 3) * calib)

    def reset(self):
        self.w, self.sp = 0.0, np.zeros(2)
        self.n = 0

    # -- pose used by the controller
    def pose(self):
        if self.held is not None:
            pr, Rr = self.held
            p, R = self.ep.r.palm(self.ep.d, "right")
            Ro = R @ Rr.T
            return p - Ro @ pr, Ro
        if self.mode == "exact":
            return self.ep.body_pose("mug")
        if self.w <= 0:
            return MUG_START.copy(), np.eye(3)
        p = np.array([*(self.sp / self.w), hs.MUG_HH])
        return p, np.eye(3)                      # upright; the heading is not needed for a round mug

    def ready(self):
        return self.mode == "exact" or self.n >= 5

    # -- called every control tick
    def tick(self):
        ep = self.ep
        if self.mode == "exact" or ep.d.time < self.t_next:
            return
        self.t_next = ep.d.time + self.PERIOD - 1e-6
        if not self.looking and not self.keep:
            return
        rgb, z, _, _ = self.cam.shoot(ep.d.qpos)
        rgb, z = sensor_noise(rgb, z, self.rng)
        P, b, uv = self.infer(rgb, z)
        if self.looking and not (ep.r.touch(ep.d, "right") > 0.3).any():      # from the first touch on, the fingers decide
            self.fuse(P, b)
        self.log.append((ep.d.time, *self.pose()[0], self.n))
        if self.keep:
            self.shots.append((ep.d.time, rgb, z, uv, b, self.looking))

    def infer(self, rgb, z):
        import torch
        with torch.no_grad():
            P, logb, uv = self.net(torch.from_numpy(to_input(rgb, z))[None])
        return P[0].numpy().astype(float), float(np.exp(logb[0])), uv[0].numpy()

    def believed_cam(self):
        T = self.ep.m.body("torso_link").id
        R = self.ep.d.xmat[T].reshape(3, 3)
        return self.ep.d.xpos[T] + R @ CAM_POS, R @ cam_rot(PITCH)

    def fuse(self, P, b):
        c, R = self.believed_cam()
        ray = R @ P
        if ray[2] > -0.05 or b > 0.03:                     # not looking at the floor, or no mug seen
            return
        x = c + ray * (hs.MUG_HH - c[2]) / ray[2]             # the mug stands on the floor: known height
        if self.jump is not None and self.n >= 3:
            self.far = self.far + 1 if np.linalg.norm(x[:2] - self.sp / self.w) > self.jump else 0
            if self.far >= 2:
                self.reset()
                self.far = 0
        w = 1.0 / (b ** 2 + 0.003 ** 2)
        self.sp += w * x[:2]
        self.w += w
        self.n += 1

    # -- grasp events
    def on_grasp(self):
        """Fix the grip: camera estimate corrected by the finger contacts (each pad touches the round wall)."""
        ep = self.ep
        self.looking = False
        self.held = None
        p, R = self.pose()
        t = ep.r.touch(ep.d, "right")
        pads = []
        for k, f in enumerate(hs.g1_wuji.FINGERS):
            if t[k] > 0.3:
                g = ep.m.geom(f"r_{f}_distal_col").id
                pads.append((ep.d.geom_xpos[g][:2].copy(), hs.MUG_R + ep.m.geom_size[g, 0]))
        x = p[:2].copy()
        for _ in range(8 if len(pads) >= 3 else 0):           # Gauss-Newton: prior 8 mm, touch 2 mm
            Hh, g = np.eye(2) / 0.008 ** 2, (p[:2] - x) / 0.008 ** 2
            for q, rad in pads:
                dv = x - q
                n = np.linalg.norm(dv)
                j = dv / n
                Hh += np.outer(j, j) / 0.002 ** 2
                g += j * (rad - n) / 0.002 ** 2
            x = x + np.linalg.solve(Hh, g)
        p[:2] = x
        a = np.arctan2(R[1, 0], R[0, 0])                      # upright, with the seen heading
        Ro = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
        pp, Rp = ep.r.palm(ep.d, "right")
        self.held = (Ro.T @ (pp - p), Ro.T @ Rp)
        return self.held

    def look_again(self):
        self.held, self.looking = None, True
        self.reset()
