"""Stage 2: scripted poses and push tests for the Unitree G1.

Reuses ``g1_scene`` (unchanged) and the G1's built-in position (PD) actuators.
The free base is kept (USE_WELD=False). Targets are interpolated with a
smoothstep so there are no sudden jumps.

Tests
-----
Poses: wave an arm, bend slightly at the waist, slow squat.
Push : a horizontal force on the torso (torso_link) for 0.1 s, then settle.

Headless (default), prints results:
    python stage2_poses.py

Interactive viewer:
    python stage2_poses.py --viewer
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from g1_scene import G1_NO_HANDS_XML, G1_XML, build_scene, stand_targets

USE_WELD = False
FALL_PELVIS_Z = 0.45
FALL_TILT_DEG = 60.0

# Push forces in Newtons (horizontal, +x, applied at the torso for 0.1 s).
PUSH_FORCES = [("small", 50.0), ("medium", 150.0), ("large", 300.0)]
PUSH_DURATION = 0.1
PUSH_SETTLE = 2.5
PRE_PUSH_HOLD = 0.5


def joint_index_map(model):
    return {model.actuator(i).name: i for i in range(model.nu)}


def make_pose(stand, jmap, **deg_overrides):
    v = stand.copy()
    for name, deg in deg_overrides.items():
        v[jmap[name]] = np.radians(deg)
    return v


def smoothstep(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def pelvis_state(model, data, ids):
    z = float(data.xpos[ids["pelvis"]][2])
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, data.qpos[3:7])
    tilt = float(np.degrees(np.arccos(np.clip(mat[8], -1.0, 1.0))))
    return z, tilt


class Runner:
    def __init__(self, model, data, ids, viewer=None):
        self.model = model
        self.data = data
        self.ids = ids
        self.viewer = viewer
        self.torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.key = ids["key_stand"]
        self.last_sync = 0.0
        self.wall0 = time.perf_counter()
        self.current_pose = None

    def reset(self, stand):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key)
        self.data.ctrl[:] = stand
        self.data.qfrc_applied[:] = 0.0
        self.data.eq_active[self.ids["weld"]] = 1 if USE_WELD else 0
        mujoco.mj_forward(self.model, self.data)
        self.current_pose = stand.copy()
        self.wall0 = time.perf_counter()
        self.min_pelvis_z = float("inf")
        self.max_tilt = 0.0

    def step(self, ctrl, force=None):
        self.data.ctrl[:] = ctrl
        self.data.qfrc_applied[:] = 0.0
        if force is not None:
            point = np.array(self.data.xpos[self.torso], dtype=float)
            mujoco.mj_applyFT(self.model, self.data,
                              np.asarray(force, dtype=float), np.zeros(3),
                              point, self.torso, self.data.qfrc_applied)
        mujoco.mj_step(self.model, self.data)

        z, tilt = pelvis_state(self.model, self.data, self.ids)
        self.min_pelvis_z = min(self.min_pelvis_z, z)
        self.max_tilt = max(self.max_tilt, tilt)

        if self.viewer is not None:
            now = time.perf_counter()
            if now - self.last_sync >= 1.0 / 60.0:
                self.viewer.sync()
                self.last_sync = now
            wall_elapsed = now - self.wall0
            if self.data.time > wall_elapsed:
                time.sleep(min(0.02, self.data.time - wall_elapsed))

    def settled_hold(self, pose, duration, stop_on_fall=False):
        """Hold a fixed pose, optionally aborting early on a fall."""
        dt = self.model.opt.timestep
        n = max(1, int(round(duration / dt)))
        fell_at = None
        max_tilt = 0.0
        for _ in range(n):
            self.step(pose)
            z, tilt = pelvis_state(self.model, self.data, self.ids)
            max_tilt = max(max_tilt, tilt)
            if fell_at is None and (z < FALL_PELVIS_Z or tilt > FALL_TILT_DEG):
                fell_at = self.data.time
                if stop_on_fall:
                    break
        return fell_at, max_tilt

    def move_to(self, target, duration, stop_on_fall=False):
        """Interpolate current_pose -> target with smoothstep over duration."""
        dt = self.model.opt.timestep
        n = max(1, int(round(duration / dt)))
        start = self.current_pose.copy()
        fell_at = None
        max_tilt = 0.0
        for i in range(n):
            s = smoothstep((i + 1) / n)
            ctrl = (1.0 - s) * start + s * target
            self.step(ctrl)
            z, tilt = pelvis_state(self.model, self.data, self.ids)
            max_tilt = max(max_tilt, tilt)
            if fell_at is None and (z < FALL_PELVIS_Z or tilt > FALL_TILT_DEG):
                fell_at = self.data.time
                if stop_on_fall:
                    break
        self.current_pose = target.copy()
        return fell_at, max_tilt


def run_pose_sequence(runner, stand, moves, label):
    runner.reset(stand)
    t0 = runner.data.time
    fell_at = None
    max_tilt = 0.0
    for target, duration in moves:
        f, mt = runner.move_to(target, duration, stop_on_fall=True)
        max_tilt = max(max_tilt, mt)
        if f is not None:
            fell_at = f
            break
    z, tilt = pelvis_state(runner.model, runner.data, runner.ids)
    if fell_at is None:
        print(f"[pose:{label}] OK   end_t={runner.data.time - t0:4.1f}s  "
              f"pelvis_z={z:.3f} m  min_pelvis_z={runner.min_pelvis_z:.3f} m  "
              f"max_tilt={runner.max_tilt:5.1f} deg")
    else:
        print(f"[pose:{label}] FELL at t={fell_at - t0:.2f}s (into sequence)  "
              f"pelvis_z={z:.3f} m  min_pelvis_z={runner.min_pelvis_z:.3f} m  "
              f"max_tilt={runner.max_tilt:5.1f} deg")
    return fell_at is None


def run_push_trial(runner, stand, force_n, label):
    runner.reset(stand)
    t0 = runner.data.time

    f, mt = runner.settled_hold(stand, PRE_PUSH_HOLD, stop_on_fall=True)
    max_tilt = mt
    if f is not None:
        print(f"[push:{label}] FELL during pre-hold")
        return False, max_tilt

    # Push for PUSH_DURATION, holding the stand pose.
    dt = runner.model.opt.timestep
    n = max(1, int(round(PUSH_DURATION / dt)))
    force = np.array([force_n, 0.0, 0.0])
    fell_at = None
    for _ in range(n):
        runner.step(stand, force=force)
        z, tilt = pelvis_state(runner.model, runner.data, runner.ids)
        max_tilt = max(max_tilt, tilt)
        if fell_at is None and (z < FALL_PELVIS_Z or tilt > FALL_TILT_DEG):
            fell_at = runner.data.time

    # Release and settle.
    f2, mt = runner.settled_hold(stand, PUSH_SETTLE, stop_on_fall=False)
    max_tilt = max(max_tilt, mt)
    if fell_at is None and f2 is not None:
        fell_at = f2

    z, tilt = pelvis_state(runner.model, runner.data, runner.ids)
    if fell_at is None and z >= FALL_PELVIS_Z and tilt <= FALL_TILT_DEG:
        print(f"[push:{label}] {force_n:5.0f} N  SURVIVED  "
              f"pelvis_z={z:.3f} m  max_tilt={max_tilt:5.1f} deg")
        return True, max_tilt
    else:
        print(f"[push:{label}] {force_n:5.0f} N  FELL at t={(fell_at - t0) if fell_at else float('nan'):.2f}s  "
              f"pelvis_z={z:.3f} m  max_tilt={max_tilt:5.1f} deg")
        return False, max_tilt


def build_tests(stand, jmap):
    wave_up = make_pose(stand, jmap,
                        right_shoulder_pitch_joint=-120.0,
                        right_elbow_joint=30.0)
    wave_in = make_pose(stand, jmap,
                        right_shoulder_pitch_joint=-120.0,
                        right_elbow_joint=85.0)
    bend = make_pose(stand, jmap, waist_pitch_joint=12.0)
    squat = make_pose(stand, jmap,
                      left_hip_pitch_joint=-30.0, left_knee_joint=60.0,
                      left_ankle_pitch_joint=-30.0,
                      right_hip_pitch_joint=-30.0, right_knee_joint=60.0,
                      right_ankle_pitch_joint=-30.0)

    poses = [
        ("wave", [(wave_up, 1.2), (wave_in, 0.55), (wave_up, 0.55),
                  (wave_in, 0.55), (wave_up, 0.55), (stand, 1.2)]),
        ("bend", [(bend, 1.8), (bend, 0.8), (stand, 1.8)]),
        ("squat", [(squat, 2.5), (squat, 1.0), (stand, 2.5)]),
    ]
    return poses


def hold_until_closed(runner, stand):
    print("[viewer] tests done; holding stand. Close the window to exit.")
    while runner.viewer.is_running():
        runner.current_pose = stand.copy()
        runner.settled_hold(stand, 1.0 / 60.0)


def main():
    parser = argparse.ArgumentParser(description="Stage 2: G1 poses and push tests")
    parser.add_argument("--viewer", action="store_true", help="show the MuJoCo viewer")
    parser.add_argument("--push", type=float, nargs="*", default=None,
                        help="custom push force(s) in Newtons (overrides defaults)")
    parser.add_argument("--no-hands", action="store_true",
                        help="use the 29-DoF g1.xml (no hands) instead of g1_with_hands.xml")
    args = parser.parse_args()

    xml = G1_NO_HANDS_XML if args.no_hands else G1_XML
    model, data, ids = build_scene(use_weld=USE_WELD, xml=xml)
    stand = stand_targets(model, ids)
    jmap = joint_index_map(model)
    poses = build_tests(stand, jmap)

    forces = PUSH_FORCES
    if args.push:
        forces = [(f"custom{n+1}", float(v)) for n, v in enumerate(args.push)]

    print(f"[model] unitree_g1/{xml.name}  {model.nu} actuators, "
          f"mass={float(np.sum(model.body_mass)):.1f} kg, USE_WELD={USE_WELD}")
    print(f"[push] duration={PUSH_DURATION}s  settle={PUSH_SETTLE}s  direction=+x")

    if args.viewer:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            runner = Runner(model, data, ids, viewer=viewer)
            for label, moves in poses:
                run_pose_sequence(runner, stand, moves, label)
            for label, f in forces:
                run_push_trial(runner, stand, f, label)
            hold_until_closed(runner, stand)
    else:
        runner = Runner(model, data, ids, viewer=None)
        for label, moves in poses:
            run_pose_sequence(runner, stand, moves, label)
        for label, f in forces:
            run_push_trial(runner, stand, f, label)


if __name__ == "__main__":
    main()
