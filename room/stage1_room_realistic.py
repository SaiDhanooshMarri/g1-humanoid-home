"""Stage 1 (realistic): Unitree G1 standing in the textured, furnished room.

Same behaviour as ``stage1_room.py`` (hold the ``stand`` keyframe with the
G1's built-in PD actuators) but in ``realistic_room.build_realistic_scene``.

Interactive viewer:
    python stage1_room_realistic.py

Headless stand test (also reports how far the loose objects moved, which
catches anything that was spawned floating or intersecting furniture):
    python stage1_room_realistic.py --headless --seconds 10

Offscreen screenshots from every named camera into ``renders/``:
    python stage1_room_realistic.py --screenshots [--settle 1.0]
"""

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from g1_scene import G1_NO_HANDS_XML, G1_XML, stand_targets
from realistic_room import build_realistic_scene

USE_WELD = False
FALL_PELVIS_Z = 0.45
FALL_TILT_DEG = 60.0
RENDER_DIR = Path(__file__).resolve().parent / "renders"


def pelvis_height_and_tilt(model, data, ids):
    z = float(data.xpos[ids["pelvis"]][2])
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, data.qpos[3:7])
    tilt = float(np.degrees(np.arccos(np.clip(mat[8], -1.0, 1.0))))
    return z, tilt


def reset_to_stand(model, data, ids, target, use_weld):
    mujoco.mj_resetDataKeyframe(model, data, ids["key_stand"])
    data.ctrl[:] = target
    data.eq_active[ids["weld"]] = 1 if use_weld else 0
    mujoco.mj_forward(model, data)


def object_positions(data, ids):
    return {name: data.xpos[bid].copy() for name, bid in ids["objects"].items()}


def run_headless(model, data, ids, target, use_weld, seconds):
    reset_to_stand(model, data, ids, target, use_weld)
    start_objs = object_positions(data, ids)
    print(f"[start] USE_WELD={use_weld}  pelvis_z={data.xpos[ids['pelvis']][2]:.3f} m")

    nsteps = int(round(seconds / model.opt.timestep))
    next_log, fell_at = 1.0, None
    wall0 = time.perf_counter()
    for _ in range(nsteps):
        data.ctrl[:] = target
        mujoco.mj_step(model, data)
        z, tilt = pelvis_height_and_tilt(model, data, ids)
        if data.time + 1e-9 >= next_log:
            print(f"[t={data.time:6.2f}s] pelvis_z={z:6.3f} m  tilt={tilt:5.1f} deg")
            next_log += 1.0
        if fell_at is None and (z < FALL_PELVIS_Z or tilt > FALL_TILT_DEG):
            fell_at = data.time
            print(f"[FELL] at t={data.time:.2f}s  pelvis_z={z:.3f} m  tilt={tilt:.1f} deg")
    wall = time.perf_counter() - wall0

    z, tilt = pelvis_height_and_tilt(model, data, ids)
    print(f"[done] t={data.time:.2f}s  pelvis_z={z:.3f} m  tilt={tilt:.1f} deg  "
          f"(wall {wall:.1f}s, {data.time / wall:.1f}x real time)")
    print("[result] humanoid fell at t=%.2fs" % fell_at if fell_at is not None
          else "[result] humanoid remained standing for the whole run")

    end_objs = object_positions(data, ids)
    moved = {n: float(np.linalg.norm(end_objs[n] - start_objs[n])) for n in start_objs}
    worst = sorted(moved.items(), key=lambda kv: -kv[1])
    print("[objects] displacement after settling (m): " +
          ", ".join(f"{n}={d:.3f}" for n, d in worst))
    bad = [n for n, d in moved.items() if d > 0.03]
    print(f"[objects] {'all settled in place' if not bad else 'MOVED > 3 cm: ' + ', '.join(bad)}")
    door = data.qpos[model.jnt_qposadr[ids['door_hinge']]]
    print(f"[door] hinge angle {np.degrees(door):.1f} deg")
    return fell_at is None and not bad


def take_screenshots(model, data, ids, target, use_weld, settle, width, height):
    reset_to_stand(model, data, ids, target, use_weld)
    for _ in range(int(round(settle / model.opt.timestep))):
        data.ctrl[:] = target
        mujoco.mj_step(model, data)

    RENDER_DIR.mkdir(exist_ok=True)
    import imageio.v2 as imageio

    renderer = mujoco.Renderer(model, height=height, width=width)
    paths = []
    for cam in ids["cameras"]:
        renderer.update_scene(data, camera=cam)
        img = renderer.render()
        path = RENDER_DIR / f"{cam}.png"
        imageio.imwrite(path, img)
        paths.append(path)
        print(f"[render] {path}")
    renderer.close()
    return paths


def run_viewer(model, data, ids, target, use_weld):
    reset_to_stand(model, data, ids, target, use_weld)
    print("Close the viewer window or press Esc to quit. "
          "Cameras: " + ", ".join(ids["cameras"]) + " (press [ / ] to cycle).")
    last_sync = 0.0
    wall_start = time.perf_counter()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            data.ctrl[:] = target
            mujoco.mj_step(model, data)
            now = time.perf_counter()
            if now - last_sync >= 1.0 / 60.0:
                viewer.sync()
                last_sync = now
            wall_elapsed = now - wall_start
            if data.time > wall_elapsed:
                time.sleep(min(0.02, data.time - wall_elapsed))


def main():
    p = argparse.ArgumentParser(description="Stage 1: G1 standing in the realistic room")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--screenshots", action="store_true")
    p.add_argument("--settle", type=float, default=1.0, help="sim seconds before screenshots")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--weld", action="store_true")
    p.add_argument("--no-hands", action="store_true")
    args = p.parse_args()

    use_weld = bool(USE_WELD or args.weld)
    xml = G1_NO_HANDS_XML if args.no_hands else G1_XML
    model, data, ids = build_realistic_scene(use_weld=use_weld, xml=xml)
    target = stand_targets(model, ids)
    print(f"[model] {xml.name} in realistic room: {model.nu} actuators, {model.nbody} bodies, "
          f"{len(ids['objects'])} free objects, cameras={ids['cameras']}")

    if args.screenshots:
        take_screenshots(model, data, ids, target, use_weld, args.settle, args.width, args.height)
    elif args.headless:
        ok = run_headless(model, data, ids, target, use_weld, args.seconds)
        raise SystemExit(0 if ok else 1)
    else:
        run_viewer(model, data, ids, target, use_weld)


if __name__ == "__main__":
    main()
