"""Stage 1: Unitree G1 (with hands) standing still in a furnished room.

Loads the ready-made MuJoCo Menagerie model
``assets/mujoco_menagerie/unitree_g1/g1_with_hands.xml``, adds the project's
room, and holds the model's ``stand`` keyframe using its built-in position
(PD) actuators. The base is free; ``USE_WELD`` pins the pelvis for debugging.

Run the interactive viewer:
    python stage1_room.py

Headless self-test (no window), e.g. 10 simulated seconds:
    python stage1_room.py --headless --seconds 10

Press Esc / close the viewer window to quit.
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from g1_scene import G1_NO_HANDS_XML, G1_XML, build_scene, stand_targets

# Debug flag: pin the pelvis with a stiff weld. Off by default (free base).
USE_WELD = False

FALL_PELVIS_Z = 0.45     # metres; G1 pelvis is ~0.79 standing
FALL_TILT_DEG = 60.0     # torso tilt from upright


def pelvis_height_and_tilt(model, data, ids):
    z = float(data.xpos[ids["pelvis"]][2])
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, data.qpos[3:7])  # floating-base free joint
    tilt = float(np.degrees(np.arccos(np.clip(mat[8], -1.0, 1.0))))
    return z, tilt


def reset_to_stand(model, data, ids, target, use_weld):
    mujoco.mj_resetDataKeyframe(model, data, ids["key_stand"])
    data.ctrl[:] = target
    data.eq_active[ids["weld"]] = 1 if use_weld else 0
    mujoco.mj_forward(model, data)


def log_line(data, z, tilt):
    print(f"[t={data.time:6.2f}s] pelvis_z={z:6.3f} m  tilt={tilt:5.1f} deg")


def run_headless(model, data, ids, target, use_weld, seconds):
    reset_to_stand(model, data, ids, target, use_weld)
    print(f"[start] USE_WELD={use_weld}  pelvis_z={data.xpos[ids['pelvis']][2]:.3f} m")

    dt = model.opt.timestep
    nsteps = int(round(seconds / dt))
    next_log = 1.0
    fell_at = None

    for _ in range(nsteps):
        data.ctrl[:] = target
        mujoco.mj_step(model, data)

        z, tilt = pelvis_height_and_tilt(model, data, ids)
        if data.time + 1e-9 >= next_log:
            log_line(data, z, tilt)
            next_log += 1.0

        if fell_at is None and (z < FALL_PELVIS_Z or tilt > FALL_TILT_DEG):
            fell_at = data.time
            print(f"[FELL] at t={data.time:.2f}s  pelvis_z={z:.3f} m  tilt={tilt:.1f} deg")

    z, tilt = pelvis_height_and_tilt(model, data, ids)
    print(f"[done] t={data.time:.2f}s  pelvis_z={z:.3f} m  tilt={tilt:.1f} deg")
    if fell_at is not None:
        print(f"[result] humanoid fell at t={fell_at:.2f}s")
    else:
        print("[result] humanoid remained standing for the whole run")


def run_viewer(model, data, ids, target, use_weld):
    reset_to_stand(model, data, ids, target, use_weld)
    print(f"[start] USE_WELD={use_weld}  pelvis_z={data.xpos[ids['pelvis']][2]:.3f} m")
    print("Close the viewer window or press Esc to quit.")

    next_log = 1.0
    fell_at = None
    last_sync = 0.0
    wall_start = time.perf_counter()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            data.ctrl[:] = target
            mujoco.mj_step(model, data)

            z, tilt = pelvis_height_and_tilt(model, data, ids)
            if data.time + 1e-9 >= next_log:
                log_line(data, z, tilt)
                next_log += 1.0

            if fell_at is None and (z < FALL_PELVIS_Z or tilt > FALL_TILT_DEG):
                fell_at = data.time
                print(f"[FELL] at t={data.time:.2f}s  pelvis_z={z:.3f} m  tilt={tilt:.1f} deg")

            now = time.perf_counter()
            if now - last_sync >= 1.0 / 60.0:
                viewer.sync()
                last_sync = now

            # Rough real-time pacing: only sleep if the sim is ahead of the wall clock.
            wall_elapsed = now - wall_start
            if data.time > wall_elapsed:
                time.sleep(min(0.02, data.time - wall_elapsed))


def main():
    parser = argparse.ArgumentParser(description="Stage 1: Unitree G1 standing in a room")
    parser.add_argument("--headless", action="store_true", help="run without the viewer")
    parser.add_argument("--seconds", type=float, default=10.0,
                        help="simulated seconds for --headless (default 10)")
    parser.add_argument("--weld", action="store_true",
                        help="pin the pelvis with the debug weld (overrides USE_WELD)")
    parser.add_argument("--no-hands", action="store_true",
                        help="use the 29-DoF g1.xml (no hands) instead of g1_with_hands.xml")
    args = parser.parse_args()

    use_weld = bool(USE_WELD or args.weld)
    xml = G1_NO_HANDS_XML if args.no_hands else G1_XML

    model, data, ids = build_scene(use_weld=use_weld, xml=xml)
    target = stand_targets(model, ids)

    key_name = model.key(ids["key_stand"]).name
    print(f"[model] unitree_g1/{xml.name}  {model.nu} actuators, "
          f"{model.nbody} bodies, mass={float(np.sum(model.body_mass)):.1f} kg, "
          f"keyframe='{key_name}'")

    if args.headless:
        run_headless(model, data, ids, target, use_weld, args.seconds)
    else:
        run_viewer(model, data, ids, target, use_weld)


if __name__ == "__main__":
    main()
