"""The furnished apartment (textured, lit) with the G1 + Wuji hands and the task props.

Reuses the room builder from humanoid-city/realistic_room.py (our own code) on top of the
G1 + Wuji spec from g1_wuji.py. The robot stands at the origin facing +x.

Tasks:
  "pour"  : dining table in front; a glass of water (particles) on the right, an empty glass
            on the left. The right hand picks the full glass and pours into the empty one.
  "floor" : a mug lies on the floor in front of a sideboard; the robot squats, picks it up and
            puts it back on the sideboard.

Concepts used: particle-based liquid proxy (small frictionless spheres) for pouring, as in many
robot pouring benchmarks; thin-wall glasses built from box staves so they hold particles.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path[1:1] = [str(HERE.parents[1] / d) for d in ("humanoid-city", "room")]

import realistic_room as rr  # noqa: E402
import g1_wuji  # noqa: E402

TABLE_TOP = 0.72
TABLE_C = (0.62, 0.0)
TABLE_H = (0.28, 0.55)            # half extents
GLASS_R, GLASS_H, GLASS_WALL = 0.036, 0.105, 0.004
SRC_XY = (0.40, -0.20)            # full glass (right hand)
DST_XY = (0.42, 0.02)             # empty glass
N_WATER = 48
WATER_R = 0.0065

SIDEBOARD_C = (0.66, 0.0)
SIDEBOARD_H = (0.20, 0.55, 0.30)  # top at 0.60
MUG_FLOOR_XY = (0.30, -0.25)
MUG_R, MUG_HH = 0.040, 0.050

STAND_Q = {  # a relaxed, slightly crouched stance
    "left_hip_pitch_joint": -0.25, "left_knee_joint": 0.5, "left_ankle_pitch_joint": -0.25,
    "right_hip_pitch_joint": -0.25, "right_knee_joint": 0.5, "right_ankle_pitch_joint": -0.25,
    "left_shoulder_pitch_joint": 0.25, "left_shoulder_roll_joint": 0.25, "left_elbow_joint": 0.9,
    "right_shoulder_pitch_joint": 0.25, "right_shoulder_roll_joint": -0.25, "right_elbow_joint": 0.9,
}


def _glass(b, name, xy, mat, z0):
    """Open glass: 18 box staves round a disc bottom. Returns the body."""
    body = b.world.add_body(name=name, pos=[xy[0], xy[1], z0])
    body.add_freejoint(name=f"{name}_free")
    n = 18
    r_mid = GLASS_R - GLASS_WALL / 2
    half_w = np.pi * GLASS_R / n * 1.08
    for i in range(n):
        a = 2 * np.pi * i / n
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[GLASS_WALL / 2, half_w, GLASS_H / 2],
                      pos=[r_mid * np.cos(a), r_mid * np.sin(a), GLASS_H / 2],
                      quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)], material=mat, density=1400,
                      contype=1, conaffinity=g1_wuji.WORLD_CA, condim=4, friction=[1.0, 0.02, 0.002])
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[GLASS_R, 0.004, 0], pos=[0, 0, 0.004],
                  material=mat, density=1400, contype=1, conaffinity=g1_wuji.WORLD_CA, condim=4,
                  friction=[1.0, 0.02, 0.002])
    body.add_site(name=f"{name}_rim", pos=[0, 0, GLASS_H], size=[0.005] * 3, group=5)
    body.add_site(name=f"{name}_inside", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, GLASS_H / 2],
                  size=[GLASS_R - GLASS_WALL, GLASS_H / 2, 0], group=5, rgba=[0, 0, 1, 0.1])
    return body


def _add_pour_props(b):
    m = b.material
    m("glass_clear", rgba=(0.82, 0.90, 0.95, 0.32), specular=1.0, shininess=1.0, reflectance=0.1)
    m("water", rgba=(0.25, 0.55, 0.95, 0.85), specular=0.9, shininess=1.0)
    m("placemat", rgba=(0.30, 0.33, 0.36, 1), specular=0.05)
    tx, ty = TABLE_C
    hx, hy = TABLE_H
    b.box("dining_top", [hx, hy, 0.02], [tx, ty, TABLE_TOP - 0.02], "wood_dark")
    for i, (dx, dy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
        b.box(f"dining_leg_{i}", [0.025, 0.025, (TABLE_TOP - 0.04) / 2],
              [tx + dx * (hx - 0.05), ty + dy * (hy - 0.05), (TABLE_TOP - 0.04) / 2], "wood_dark")
    b.box("placemat", [0.16, 0.30, 0.002], [0.46, -0.08, TABLE_TOP + 0.002], "placemat", collide=False)
    b.cyl("vase", 0.05, 0.11, [0.78, 0.38, TABLE_TOP + 0.11], "mug_blue", collide=False)
    for i, (dx, dy) in enumerate([(0, 0), (0.03, 0.02), (-0.02, 0.03)]):
        b.sphere(f"vase_flower_{i}", 0.035, [0.78 + dx, 0.38 + dy, TABLE_TOP + 0.27 + 0.02 * i],
                 "ball_rubber" if i % 2 else "mug_yellow", collide=False)
    b.box("dining_book", [0.10, 0.14, 0.015], [0.80, -0.38, TABLE_TOP + 0.015], "book_1", collide=False)
    _glass(b, "glass_src", SRC_XY, "glass_clear", TABLE_TOP)
    _glass(b, "glass_dst", DST_XY, "glass_clear", TABLE_TOP)
    # water particles stacked inside the source glass
    rings = [(0.0, 1), (0.012, 6), (0.024, 11)]
    k, layer = 0, 0
    while k < N_WATER:
        z = TABLE_TOP + 0.010 + WATER_R + layer * 2.05 * WATER_R
        for rad, cnt in rings:
            for j in range(cnt):
                if k >= N_WATER:
                    break
                a = 2 * np.pi * j / cnt + 0.3 * layer
                p = [SRC_XY[0] + rad * np.cos(a), SRC_XY[1] + rad * np.sin(a), z]
                wb = b.world.add_body(name=f"water_{k}", pos=p)
                wb.add_freejoint()
                wb.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[WATER_R, 0, 0], material="water",
                            density=1000, contype=4, conaffinity=5, condim=1, friction=[0.0, 0, 0],
                            solref=[0.004, 1], priority=2)
                k += 1
        layer += 1


def _add_floor_props(b):
    m = b.material
    m("mug_green", rgba=(0.20, 0.50, 0.38, 1), specular=0.7, shininess=0.9)
    cx, cy = SIDEBOARD_C
    hx, hy, hz = SIDEBOARD_H
    b.box("sideboard", [hx, hy, hz], [cx, cy, hz], "wood_light")
    b.box("sideboard_top", [hx + 0.01, hy + 0.01, 0.012], [cx, cy, 2 * hz + 0.012], "wood_dark")
    for i, y in enumerate((-0.27, 0.0, 0.27)):
        b.box(f"sideboard_seam_{i}", [0.002, 0.002, hz - 0.03], [cx - hx - 0.001, cy + y - 0.135, hz], "wood_dark",
              collide=False)
        b.cyl(f"sideboard_knob_{i}", 0.012, 0.01, [cx - hx - 0.012, cy + y - 0.05, hz + 0.12], "steel",
              collide=False).quat = [0.7071, 0, 0.7071, 0]
    b.cyl("sb_plant_pot", 0.07, 0.07, [cx + 0.05, 0.38, 2 * hz + 0.094], "terracotta", collide=False)
    b.sphere("sb_plant_leaves", 0.11, [cx + 0.05, 0.38, 2 * hz + 0.26], "leaf", collide=False)
    b.box("sb_coaster", [0.05, 0.05, 0.003], [0.53, -0.22, 2 * hz + 0.027], "cardboard", collide=False)
    mug = b.world.add_body(name="mug", pos=[MUG_FLOOR_XY[0], MUG_FLOOR_XY[1], MUG_HH + 0.001])
    mug.add_freejoint(name="mug_free")
    kw = dict(contype=1, conaffinity=g1_wuji.WORLD_CA, condim=4, friction=[1.0, 0.02, 0.002])
    mug.add_geom(name="mug_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[MUG_R, MUG_HH, 0],
                 material="mug_green", density=500, **kw)
    h = mug.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.008, 0.024, 0], pos=[0, MUG_R + 0.012, 0],
                     material="mug_green", density=500, name="mug_handle",
                     **(kw if os.environ.get("HANDLE_COL", "1") == "1" else dict(contype=0, conaffinity=0)))
    mug.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[MUG_R - 0.004, 0.001, 0], pos=[0, 0, MUG_HH],
                 rgba=[0.25, 0.15, 0.08, 1], contype=0, conaffinity=0, density=0)
    mug.add_site(name="mug_center", size=[0.005] * 3, group=5)


def build(task="pour"):
    spec = g1_wuji.build_spec()
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.timestep = 0.002
    # the room helper adds its own head camera; drop ours
    for c in list(spec.cameras):
        if c.name == "head_cam":
            spec.delete(c)
    rr.OBJECTS.clear()
    b = rr._Builder(spec)
    rr._add_materials(b)
    rr._add_shell(b)
    rr._add_bedroom(b)
    rr._add_living_room(b)
    rr._add_work_area(b)
    rr._add_kitchen(b)
    rr._add_decor(b)
    rr._add_lights_and_cameras(b, spec)
    if task == "pour":
        _add_pour_props(b)
    else:
        _add_floor_props(b)
    # world geoms accept hand contacts too
    for g in spec.worldbody.geoms:
        if g.contype or g.conaffinity:
            g.conaffinity = g1_wuji.WORLD_CA
    # task cameras
    def cam(name, pos, target, fovy=50):
        spec.worldbody.add_camera(name=name, pos=list(pos), quat=list(rr._look_quat(pos, target)), fovy=fovy)
    if task == "pour":
        cam("task_front", [1.55, -0.85, 1.35], [0.40, -0.05, 0.85], 42)
        cam("task_close", [0.85, -0.55, 1.05], [0.42, -0.08, 0.82], 45)
        cam("task_side", [0.45, -1.45, 1.15], [0.30, -0.05, 0.80], 48)
        cam("hand_r", [0.62, -0.52, 0.93], [0.40, -0.20, 0.78], 50)
        cam("hand_top", [0.30, -0.20, 1.25], [0.40, -0.18, 0.75], 55)
    else:
        cam("task_front", [1.45, -1.35, 1.25], [0.30, -0.05, 0.50], 45)
        cam("task_side", [0.30, -1.70, 0.95], [0.30, 0.0, 0.50], 50)
        cam("task_close", [1.0, -0.75, 0.70], [0.36, -0.10, 0.30], 50)
        cam("hand_r", [0.22, -0.78, 0.32], [0.34, -0.25, 0.06], 50)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data


def stand_qpos(model):
    q = model.qpos0.copy()
    q[2] = 0.76
    for j, v in STAND_Q.items():
        q[model.jnt_qposadr[model.joint(j).id]] = v
    return q


if __name__ == "__main__":
    import time
    for task in ("pour", "floor"):
        t = time.time()
        m, d = build(task)
        print(task, f"nq={m.nq} nu={m.nu} ngeom={m.ngeom} ncam={m.ncam} build {time.time() - t:.1f}s")
