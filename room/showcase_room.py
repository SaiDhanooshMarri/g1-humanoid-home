"""Project 1 showcase: the G1 in the furnished room, driven by the trained balance policy
while random shoves hit it. Produces presentation material:

  videos/room_tour.mp4       slow orbit around the whole room (1280x720)
  videos/robot_pushes.mp4    close-up of the robot being shoved + its head-camera view
  replays/room.rrd           Rerun 3D recording (furniture, objects, moving robot, head cam)

  python showcase_room.py                     # all three, latest checkpoint
  python showcase_room.py --seconds 20 --no-rerun
  rerun replays/room.rrd                      # open the 3D recording
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import envs.g1_env as g1  # noqa: E402
from realistic_room import build_realistic_scene  # noqa: E402

g1._build_shell = lambda: build_realistic_scene()[:2]       # same env, furnished room


def latest_policy(run=HERE / "runs" / "balance"):
    from stable_baselines3 import PPO
    best = run / "best" / "best_model.zip"
    if best.exists() and (run / "best" / "vecnormalize.pkl").exists():
        return PPO.load(best, device="cpu"), run / "best" / "vecnormalize.pkl", "best"
    ckpts = sorted((run / "ckpt").glob("ppo_balance_*_steps.zip"), key=lambda p: int(p.stem.split("_")[-2]))
    if not ckpts:
        return None, None, "none (zero action)"
    c = ckpts[-1]
    return PPO.load(c, device="cpu"), c.with_name(c.name.replace("ppo_balance_", "ppo_balance_vecnormalize_").replace(".zip", ".pkl")), c.stem


class Policy:
    def __init__(self):
        self.model, norm_path, self.name = latest_policy()
        self.rms = None
        if norm_path and Path(norm_path).exists():
            with open(norm_path, "rb") as f:
                self.rms = pickle.load(f).obs_rms

    def __call__(self, obs):
        if self.model is None:
            return np.zeros(43)
        o = obs
        if self.rms is not None:
            o = np.clip((obs - self.rms.mean) / np.sqrt(self.rms.var + 1e-8), -10, 10)
        return self.model.predict(o.astype(np.float32), deterministic=True)[0]


def mat_colours(m):
    """RGBA per material; textured materials get their texture's mean colour."""
    cols = m.mat_rgba.copy()
    for i in range(m.nmat):
        t = m.mat_texid[i, mujoco.mjtTextureRole.mjTEXROLE_RGB]
        if t >= 0:
            a, n = m.tex_adr[t], m.tex_width[t] * m.tex_height[t] * m.tex_nchannel[t]
            px = m.tex_data[a:a + n].reshape(-1, m.tex_nchannel[t])[:, :3].mean(0) / 255.0
            cols[i, :3] = cols[i, :3] * px
    return cols


def log_geoms_rerun(rr, m, d, cols):
    """Static geoms in world coords; body-attached geoms in body-local coords (moved per frame)."""
    for g in range(m.ngeom):
        if m.geom_group[g] >= 3 or m.geom_rgba[g, 3] == 0:
            continue
        b = m.geom_bodyid[g]
        rgba = cols[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
        c = (np.clip(rgba, 0, 1) * 255).astype(np.uint8)
        if b == 0:
            pos, quat = d.geom_xpos[g], np.zeros(4)
            mujoco.mju_mat2Quat(quat, d.geom_xmat[g])
            path = f"/world/static/g{g}"
        else:
            pos, quat = m.geom_pos[g], m.geom_quat[g]
            path = f"/world/bodies/{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or b}/g{g}"
        xyzw = [quat[1], quat[2], quat[3], quat[0]]
        s = m.geom_size[g]
        t = m.geom_type[g]
        T = mujoco.mjtGeom
        if t == T.mjGEOM_PLANE:
            ent = rr.Boxes3D(half_sizes=[[8, 7, 0.001]], colors=[c], fill_mode="solid")
        elif t == T.mjGEOM_BOX:
            ent = rr.Boxes3D(half_sizes=[s], colors=[c], fill_mode="solid")
        elif t in (T.mjGEOM_SPHERE, T.mjGEOM_ELLIPSOID):
            ent = rr.Ellipsoids3D(half_sizes=[[s[0]] * 3 if t == T.mjGEOM_SPHERE else s], colors=[c], fill_mode="solid")
        elif t == T.mjGEOM_CYLINDER:
            ent = rr.Cylinders3D(lengths=[2 * s[1]], radii=[s[0]], colors=[c], fill_mode="solid")
        elif t == T.mjGEOM_CAPSULE:
            ent = rr.Capsules3D(lengths=[2 * s[1]], radii=[s[0]], translations=[[0, 0, -s[1]]], colors=[c])
        elif t == T.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            ent = rr.Mesh3D(vertex_positions=m.mesh_vert[va:va + vn], triangle_indices=m.mesh_face[fa:fa + fn],
                            albedo_factor=c)
        else:
            continue
        rr.log(path, rr.Transform3D(translation=pos, quaternion=xyzw), static=True)
        rr.log(path, ent, static=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--no-rerun", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    env = g1.G1BalanceEnv()
    policy = Policy()
    print("policy:", policy.name)
    m, d = env.model, env.data
    obs, _ = env.reset(seed=args.seed)
    fps = 25
    every = max(1, int(round(1 / (fps * m.opt.timestep * env.frame_skip))))   # env steps per video frame
    W, H = 1280, 720
    ren = mujoco.Renderer(m, H, W)
    head = mujoco.Renderer(m, 240, 320)
    head_cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
    orbit = mujoco.MjvCamera()
    orbit.lookat[:] = [0.0, 0.0, 0.4]
    orbit.distance, orbit.elevation = 3.6, -42
    close = mujoco.MjvCamera()
    close.distance, close.elevation = 2.6, -12
    vids = HERE / "videos"
    vids.mkdir(exist_ok=True)
    w1 = None if args.no_video else imageio.get_writer(vids / "room_tour.mp4", fps=fps, quality=8, macro_block_size=8)
    w2 = None if args.no_video else imageio.get_writer(vids / "robot_pushes.mp4", fps=fps, quality=8, macro_block_size=8)

    rr = None
    if not args.no_rerun:
        import rerun as rr
        import rerun.blueprint as rrb
        (HERE / "replays").mkdir(exist_ok=True)
        rr.init("humanoid room", spawn=False)
        rr.save(HERE / "replays" / "room.rrd", default_blueprint=rrb.Blueprint(rrb.Horizontal(
            rrb.Spatial3DView(name="Room", origin="/world"),
            rrb.Vertical(rrb.Spatial2DView(name="Head camera", origin="/head_cam"),
                         rrb.TimeSeriesView(name="Pelvis height [m]", origin="/plots/pelvis_z"),
                         rrb.TimeSeriesView(name="Push force [N]", origin="/plots/push")),
            column_shares=[3, 1]), collapse_panels=True))
        rr.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        mujoco.mj_forward(m, d)
        log_geoms_rerun(rr, m, d, mat_colours(m))
        moving = [b for b in range(1, m.nbody) if np.any(m.geom_bodyid == b)]

    steps = int(args.seconds / (m.opt.timestep * env.frame_skip))
    falls = 0
    for k in range(steps):
        obs, r, term, trunc, info = env.step(policy(obs))
        if term:
            falls += 1
            obs, _ = env.reset(seed=args.seed + 100 + falls)
        if k % every:
            continue
        t = k * m.opt.timestep * env.frame_skip
        pelvis = d.xpos[env._pelvis]
        push = d.xfrc_applied[env._torso, :3]
        if w1:
            orbit.azimuth = 135 + 360 * t / max(args.seconds, 1)
            ren.update_scene(d, camera=orbit)
            w1.append_data(ren.render())
            close.lookat[:] = [pelvis[0], pelvis[1], 0.75]
            close.azimuth = 150 + 25 * np.sin(t / 3)
            ren.update_scene(d, camera=close)
            frame = ren.render().copy()
            head.update_scene(d, camera=head_cam)
            hv = head.render()
            frame[16:16 + 240, W - 336:W - 16] = hv                     # picture-in-picture head camera
            if np.linalg.norm(push) > 1:                                 # red bar while a shove is active
                frame[H - 30:H - 10, 20:20 + int(3 * np.linalg.norm(push))] = [220, 40, 40]
            w2.append_data(frame)
        if rr:
            rr.set_time("time", duration=t)
            for b in moving:
                rr.log(f"/world/bodies/{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or b}",
                       rr.Transform3D(translation=d.xpos[b],
                                      quaternion=[d.xquat[b][1], d.xquat[b][2], d.xquat[b][3], d.xquat[b][0]]))
            head.update_scene(d, camera=head_cam)
            rr.log("/head_cam", rr.Image(head.render()).compress(jpeg_quality=80))
            rr.log("/plots/pelvis_z", rr.Scalars(float(pelvis[2])))
            rr.log("/plots/push", rr.Scalars(float(np.linalg.norm(push))))
    for w in (w1, w2):
        if w:
            w.close()
    print(f"done: {args.seconds:.0f} s, falls={falls}; videos in {vids}" + ("" if args.no_rerun else f", rerun: {HERE / 'replays' / 'room.rrd'}"))


if __name__ == "__main__":
    main()
