"""Realistic furnished room for the Unitree G1 (with hands).

Builds on the same MuJoCo Menagerie model as ``g1_scene.py`` but adds:

* procedural PNG textures (see ``textures.py``) on the floor, walls, wood and
  fabric, with specular / reflectance settings per material
* shadow-casting ceiling spots, a window light, warm lamp lights, a gradient
  skybox and higher-quality offscreen rendering
* furniture: bed + nightstand + lamp, sofa + coffee table + rug, work table +
  chair, bookshelf with books, kitchen counter with tiled backsplash, a hinged
  door (``door_hinge`` joint), a window, a floor lamp, a potted plant and a
  trash bin
* free bodies the robot can later manipulate: mugs, books, a cardboard box,
  a ball, and trash on the floor (paper balls, cans, a bottle)
* named cameras: ``overview``, ``overview_2``, ``living_room``,
  ``table_closeup`` and ``head_cam`` (fixed to the G1 torso, looking forward)

The room interior is 8 m (x) by 6 m (y), 2.7 m high. The G1 stands at the
origin facing +x with about a metre of clear floor around it.

``build_realistic_scene()`` returns ``(model, data, ids)`` with the same
``pelvis`` / ``key_stand`` / ``weld`` keys as ``g1_scene.build_scene`` so the
existing ``stand_targets()`` keeps working.
"""

from __future__ import annotations

import numpy as np
import mujoco

from g1_scene import G1_XML
from scene import _add_pelvis_weld
from textures import generate_all

HALF_X, HALF_Y = 4.0, 3.0       # room interior half sizes [m]
WALL_H = 2.7
WALL_T = 0.05                   # wall half thickness
DOOR_X0, DOOR_X1, DOOR_H = 2.0, 2.9, 2.1   # door opening in the south wall

# Free bodies the tasks refer to (name -> kind).
OBJECTS = {}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _look_quat(pos, target, up=(0.0, 0.0, 1.0)):
    """Quaternion for a MuJoCo camera at ``pos`` looking at ``target``."""
    pos, target, up = (np.asarray(v, float) for v in (pos, target, up))
    z = pos - target
    z /= np.linalg.norm(z)                      # camera looks along -z
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    rot = np.column_stack([x, y, z])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    return quat


def _yaw_quat(deg):
    a = np.radians(deg) / 2.0
    return [np.cos(a), 0.0, 0.0, np.sin(a)]


class _Builder:
    def __init__(self, spec):
        self.spec = spec
        self.world = spec.worldbody
        self.free_bodies = []          # (name, pos, quat) in creation order

    # -- assets -------------------------------------------------------------
    def texture(self, name, path):
        self.spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D,
                              file=str(path))

    def material(self, name, tex=None, rgba=(1, 1, 1, 1), repeat=(1, 1),
                 uniform=False, specular=0.2, shininess=0.3, reflectance=0.0,
                 emission=0.0):
        mat = self.spec.add_material(name=name)
        if tex is not None:
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex
        mat.rgba = list(rgba)
        mat.texrepeat = list(repeat)
        mat.texuniform = uniform
        mat.specular = specular
        mat.shininess = shininess
        mat.reflectance = reflectance
        mat.emission = emission
        return mat

    # -- static geoms ---------------------------------------------------------
    def box(self, name, half, pos, mat, quat=None, collide=True, group=0):
        g = self.world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
                                size=list(half), pos=list(pos), material=mat)
        if quat is not None:
            g.quat = list(quat)
        self._collision(g, collide, group)
        return g

    def cyl(self, name, radius, half_h, pos, mat, collide=True, kind="cylinder"):
        gtype = (mujoco.mjtGeom.mjGEOM_CYLINDER if kind == "cylinder"
                 else mujoco.mjtGeom.mjGEOM_CAPSULE)
        g = self.world.add_geom(name=name, type=gtype, size=[radius, half_h, 0],
                                pos=list(pos), material=mat)
        self._collision(g, collide, 0)
        return g

    def sphere(self, name, radius, pos, mat, collide=True):
        g = self.world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                size=[radius, 0, 0], pos=list(pos), material=mat)
        self._collision(g, collide, 0)
        return g

    def ellipsoid(self, name, radii, pos, mat):
        return self.world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                                   size=list(radii), pos=list(pos), material=mat)

    @staticmethod
    def _collision(g, collide, group):
        g.group = group
        if not collide:
            g.contype = 0
            g.conaffinity = 0

    # -- free bodies ------------------------------------------------------------
    def free_body(self, name, pos, quat=(1, 0, 0, 0), kind="object"):
        body = self.world.add_body(name=name, pos=list(pos), quat=list(quat))
        body.add_freejoint(name=f"{name}_free")
        self.free_bodies.append((name, list(pos), list(quat)))
        OBJECTS[name] = kind
        return body


def _free_geom(body, gtype, size, mat, pos=(0, 0, 0), density=500.0, **kw):
    g = body.add_geom(type=gtype, size=list(size), pos=list(pos), material=mat,
                      density=density, **kw)
    g.condim = 4                     # torsional friction: objects don't spin forever
    g.friction = [1.0, 0.01, 0.001]
    return g


# --------------------------------------------------------------------------- #
# materials
# --------------------------------------------------------------------------- #
def _add_materials(b):
    tex = generate_all()
    for name, path in tex.items():
        if name != "sky":
            b.texture(f"tex_{name}", path)

    b.spec.add_texture(name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                       builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                       rgb1=[0.55, 0.70, 0.90], rgb2=[0.95, 0.96, 0.98],
                       width=512, height=3072)

    b.material("floor", "tex_floor_wood", repeat=(0.5, 0.5), uniform=True,
               specular=0.25, shininess=0.4, reflectance=0.02)
    b.material("wall", "tex_wall_plaster", repeat=(0.6, 0.6), uniform=True,
               specular=0.05, shininess=0.1)
    b.material("fabric", "tex_fabric", repeat=(3, 3), uniform=True,
               specular=0.02, shininess=0.05)
    b.material("rug", "tex_rug", specular=0.02, shininess=0.05)
    b.material("wood_light", "tex_wood_light", repeat=(1.5, 1.5), uniform=True,
               specular=0.3, shininess=0.45)
    b.material("wood_dark", "tex_wood_dark", repeat=(1.5, 1.5), uniform=True,
               specular=0.3, shininess=0.45)
    b.material("tiles", "tex_tiles", repeat=(2.5, 2.5), uniform=True,
               specular=0.5, shininess=0.8, reflectance=0.05)
    b.material("stone", "tex_counter_stone", repeat=(1.5, 1.5), uniform=True,
               specular=0.6, shininess=0.8, reflectance=0.1)
    b.material("linen", "tex_ceramic", repeat=(2, 2), uniform=True,
               rgba=(0.97, 0.96, 0.93, 1), specular=0.02, shininess=0.05)
    b.material("cabinet", "tex_ceramic", repeat=(2, 2), uniform=True,
               rgba=(0.93, 0.92, 0.88, 1), specular=0.3, shininess=0.5)
    b.material("blanket", rgba=(0.70, 0.36, 0.26, 1), specular=0.02, shininess=0.05)
    b.material("pillow", rgba=(0.88, 0.86, 0.80, 1), specular=0.02, shininess=0.05)
    b.material("window_glass", rgba=(0.62, 0.78, 0.95, 1), emission=0.45,
               specular=0.8, shininess=1.0)
    b.material("lamp_shade", rgba=(1.0, 0.92, 0.75, 1), emission=0.7, specular=0.0)
    b.material("steel", rgba=(0.55, 0.56, 0.58, 1), specular=0.8, shininess=0.9,
               reflectance=0.2)
    b.material("black_metal", rgba=(0.08, 0.08, 0.09, 1), specular=0.6, shininess=0.7)
    b.material("terracotta", rgba=(0.70, 0.36, 0.22, 1), specular=0.1)
    b.material("leaf", rgba=(0.20, 0.45, 0.18, 1), specular=0.2, shininess=0.4)
    b.material("leaf_dark", rgba=(0.12, 0.33, 0.12, 1), specular=0.2, shininess=0.4)
    b.material("bin_plastic", rgba=(0.20, 0.42, 0.30, 1), specular=0.4, shininess=0.6)
    b.material("cardboard", rgba=(0.66, 0.50, 0.32, 1), specular=0.05)
    b.material("ball_rubber", rgba=(0.95, 0.45, 0.10, 1), specular=0.3, shininess=0.4)
    b.material("paper", rgba=(0.94, 0.94, 0.90, 1), specular=0.02)
    b.material("can_red", rgba=(0.80, 0.08, 0.10, 1), specular=0.9, shininess=0.9,
               reflectance=0.15)
    b.material("can_silver", rgba=(0.75, 0.77, 0.80, 1), specular=0.9, shininess=0.9,
               reflectance=0.15)
    b.material("bottle", rgba=(0.35, 0.60, 0.80, 0.75), specular=0.9, shininess=1.0)
    b.material("mug_white", "tex_ceramic", rgba=(1, 1, 1, 1), specular=0.7, shininess=0.9)
    b.material("mug_red", rgba=(0.75, 0.15, 0.15, 1), specular=0.7, shininess=0.9)
    b.material("mug_blue", rgba=(0.15, 0.30, 0.65, 1), specular=0.7, shininess=0.9)
    b.material("mug_yellow", rgba=(0.95, 0.78, 0.20, 1), specular=0.7, shininess=0.9)
    for i, c in enumerate([(0.55, 0.12, 0.12), (0.12, 0.30, 0.50), (0.18, 0.40, 0.22),
                           (0.85, 0.70, 0.30), (0.35, 0.20, 0.45), (0.15, 0.15, 0.15),
                           (0.80, 0.45, 0.20), (0.90, 0.88, 0.82)]):
        b.material(f"book_{i}", rgba=(*c, 1), specular=0.1, shininess=0.2)


# --------------------------------------------------------------------------- #
# room shell
# --------------------------------------------------------------------------- #
def _add_shell(b):
    b.world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                     size=[7.0, 6.0, 0.1], material="floor",
                     condim=3, friction=[1.0, 0.1, 0.1])

    h = WALL_H / 2
    t = WALL_T
    wx, wy = HALF_X + t, HALF_Y + t
    b.box("wall_north", [HALF_X + 2 * t, t, h], [0, wy, h], "wall")
    b.box("wall_east", [t, HALF_Y, h], [wx, 0, h], "wall")
    b.box("wall_west", [t, HALF_Y, h], [-wx, 0, h], "wall")
    # South wall with a door opening between DOOR_X0 and DOOR_X1.
    left_len = DOOR_X0 + HALF_X + 2 * t
    b.box("wall_south_a", [left_len / 2, t, h], [-HALF_X - 2 * t + left_len / 2, -wy, h], "wall")
    right_len = HALF_X + 2 * t - DOOR_X1
    b.box("wall_south_b", [right_len / 2, t, h], [DOOR_X1 + right_len / 2, -wy, h], "wall")
    lintel_h = (WALL_H - DOOR_H) / 2
    b.box("wall_south_lintel", [(DOOR_X1 - DOOR_X0) / 2, t, lintel_h],
          [(DOOR_X0 + DOOR_X1) / 2, -wy, DOOR_H + lintel_h], "wall")

    # Ceiling: collides but is in geom group 3 (hidden by default), so cameras
    # and the viewer can still look in from above.
    b.box("ceiling", [HALF_X + 0.1, HALF_Y + 0.1, 0.05], [0, 0, WALL_H + 0.05],
          "wall", group=3)

    # Baseboards (skirting) along the walls.
    bb = 0.04
    b.box("baseboard_n", [HALF_X, 0.008, bb], [0, HALF_Y - 0.008, bb], "wood_dark", collide=False)
    b.box("baseboard_e", [0.008, HALF_Y, bb], [HALF_X - 0.008, 0, bb], "wood_dark", collide=False)
    b.box("baseboard_w", [0.008, HALF_Y, bb], [-HALF_X + 0.008, 0, bb], "wood_dark", collide=False)
    b.box("baseboard_s", [(DOOR_X0 + HALF_X) / 2, 0.008, bb],
          [(DOOR_X0 - HALF_X) / 2, -HALF_Y + 0.008, bb], "wood_dark", collide=False)

    # Door frame trim (inside face) and a hinged door.
    trim = 0.035
    b.box("door_trim_l", [trim, 0.015, DOOR_H / 2], [DOOR_X0 - trim, -HALF_Y + 0.015, DOOR_H / 2],
          "wood_light", collide=False)
    b.box("door_trim_r", [trim, 0.015, DOOR_H / 2], [DOOR_X1 + trim, -HALF_Y + 0.015, DOOR_H / 2],
          "wood_light", collide=False)
    b.box("door_trim_top", [(DOOR_X1 - DOOR_X0) / 2 + 2 * trim, 0.015, trim],
          [(DOOR_X0 + DOOR_X1) / 2, -HALF_Y + 0.015, DOOR_H + trim], "wood_light", collide=False)

    door = b.world.add_body(name="door", pos=[DOOR_X0 + 0.01, -HALF_Y - WALL_T, 0])
    door.add_joint(name="door_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
                   range=[0, 1.6], limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                   damping=3.0, frictionloss=0.5)
    width = DOOR_X1 - DOOR_X0 - 0.02
    door.add_geom(name="door_panel", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[width / 2, 0.02, (DOOR_H - 0.01) / 2],
                  pos=[width / 2, 0, DOOR_H / 2], material="wood_dark", density=400)
    for side in (1, -1):
        door.add_geom(name=f"door_handle_{'in' if side > 0 else 'out'}",
                      type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.012, 0.06, 0],
                      pos=[width - 0.09, side * 0.06, 1.0], quat=[0.7071, 0, 0.7071, 0],
                      material="steel", density=2000)
        door.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.008, 0.02, 0],
                      pos=[width - 0.09 + 0.05, side * 0.035, 1.0], quat=[0.7071, 0.7071, 0, 0],
                      material="steel", density=2000)
    b.door_qpos = 0.0

    # Window on the north wall (emissive "daylight" panel + wooden frame).
    wxc, wzc, ww, wh = 0.6, 1.5, 1.6, 1.2
    yw = HALF_Y - 0.004
    b.box("window_glass", [ww / 2, 0.003, wh / 2], [wxc, yw, wzc], "window_glass", collide=False)
    f = 0.035
    b.box("window_frame_top", [ww / 2 + f, 0.03, f], [wxc, HALF_Y - 0.03, wzc + wh / 2 + f], "wood_light", collide=False)
    b.box("window_frame_bot", [ww / 2 + f, 0.03, f], [wxc, HALF_Y - 0.03, wzc - wh / 2 - f], "wood_light", collide=False)
    b.box("window_frame_l", [f, 0.03, wh / 2], [wxc - ww / 2 - f, HALF_Y - 0.03, wzc], "wood_light", collide=False)
    b.box("window_frame_r", [f, 0.03, wh / 2], [wxc + ww / 2 + f, HALF_Y - 0.03, wzc], "wood_light", collide=False)
    b.box("window_mullion", [0.015, 0.02, wh / 2], [wxc, HALF_Y - 0.02, wzc], "wood_light", collide=False)
    b.box("window_sill", [ww / 2 + 0.08, 0.08, 0.02], [wxc, HALF_Y - 0.08, wzc - wh / 2 - 2 * f - 0.02],
          "wood_light")


# --------------------------------------------------------------------------- #
# furniture (static)
# --------------------------------------------------------------------------- #
def _add_bedroom(b):
    cx, cy = -2.9, 1.95            # bed centre; headboard against the north wall
    b.box("bed_frame", [0.78, 1.0, 0.14], [cx, cy, 0.14], "wood_dark")
    b.box("bed_headboard", [0.80, 0.04, 0.50], [cx, HALF_Y - 0.05, 0.50], "wood_dark")
    b.box("bed_mattress", [0.74, 0.96, 0.11], [cx, cy - 0.02, 0.39], "linen")
    b.box("bed_blanket", [0.76, 0.62, 0.025], [cx, cy - 0.36, 0.515], "blanket")
    b.box("bed_blanket_fold", [0.76, 0.08, 0.035], [cx, cy + 0.24, 0.525], "linen")
    b.ellipsoid("bed_pillow_l", [0.30, 0.18, 0.07], [cx - 0.36, cy + 0.62, 0.56], "pillow")
    b.ellipsoid("bed_pillow_r", [0.30, 0.18, 0.07], [cx + 0.36, cy + 0.62, 0.56], "pillow")

    # Nightstand with a table lamp.
    nx, ny = -1.85, 2.7
    b.box("nightstand", [0.22, 0.20, 0.27], [nx, ny, 0.27], "wood_light")
    b.box("nightstand_drawer_line", [0.20, 0.002, 0.003], [nx, ny - 0.201, 0.36], "wood_dark", collide=False)
    b.sphere("nightstand_knob", 0.015, [nx, ny - 0.21, 0.44], "steel", collide=False)
    b.cyl("table_lamp_base", 0.07, 0.015, [nx, ny, 0.555], "black_metal")
    b.cyl("table_lamp_stem", 0.012, 0.13, [nx, ny, 0.70], "black_metal")
    b.cyl("table_lamp_shade", 0.12, 0.09, [nx, ny, 0.88], "lamp_shade", collide=False)


def _add_living_room(b):
    # Rug (visual only, so it can't trip the robot).
    b.box("rug", [1.45, 0.95, 0.003], [-1.2, -1.75, 0.003], "rug", collide=False)

    # Sofa against the south wall, facing +y.
    sx, sy = -1.2, -2.55
    b.box("sofa_base", [1.0, 0.42, 0.20], [sx, sy, 0.20], "fabric")
    b.box("sofa_back", [1.0, 0.12, 0.30], [sx, -2.86, 0.70], "fabric")
    for i, x in enumerate((-2.13, -0.27)):
        b.box(f"sofa_arm_{i}", [0.07, 0.42, 0.13], [x, sy, 0.53], "fabric")
        b.cyl(f"sofa_arm_roll_{i}", 0.075, 0.42, [x, sy, 0.66], "fabric").quat = [0.7071, 0.7071, 0, 0]
    for i, x in enumerate((-1.63, -0.77)):
        b.box(f"sofa_cushion_{i}", [0.42, 0.33, 0.075], [x, -2.45, 0.475], "fabric")
        b.cyl(f"sofa_cushion_edge_{i}", 0.075, 0.42, [x, -2.12, 0.475], "fabric").quat = [0.7071, 0, 0.7071, 0]
    for i, x in enumerate((-1.63, -0.77)):
        b.box(f"sofa_back_cushion_{i}", [0.41, 0.09, 0.22], [x, -2.70, 0.74], "fabric",
              quat=[0.996, -0.087, 0, 0])

    # Coffee table.
    tx, ty, top = -1.2, -1.45, 0.42
    b.box("coffee_table_top", [0.55, 0.30, 0.025], [tx, ty, top], "wood_light")
    b.box("coffee_table_shelf", [0.50, 0.25, 0.012], [tx, ty, 0.12], "wood_light")
    for i, (dx, dy) in enumerate([(-0.5, -0.25), (0.5, -0.25), (-0.5, 0.25), (0.5, 0.25)]):
        b.cyl(f"coffee_table_leg_{i}", 0.025, top / 2 - 0.01, [tx + dx, ty + dy, top / 2 - 0.01], "wood_dark")

    # Floor lamp next to the sofa.
    lx, ly = -2.65, -2.55
    b.cyl("floor_lamp_base", 0.16, 0.012, [lx, ly, 0.012], "black_metal")
    b.cyl("floor_lamp_pole", 0.014, 0.75, [lx, ly, 0.77], "black_metal")
    b.cyl("floor_lamp_shade", 0.21, 0.15, [lx, ly, 1.62], "lamp_shade", collide=False)

    # Bookshelf against the west wall.
    bx, by, depth, width, height = -3.82, -1.0, 0.17, 0.5, 1.8
    b.box("shelf_back", [0.01, width, height / 2], [-HALF_X + 0.01, by, height / 2], "wood_dark")
    for i, dy in enumerate((-width + 0.015, width - 0.015)):
        b.box(f"shelf_side_{i}", [depth, 0.015, height / 2], [bx, by + dy, height / 2], "wood_dark")
    shelf_z = (0.02, 0.45, 0.90, 1.35, 1.79)
    for i, z in enumerate(shelf_z):
        b.box(f"shelf_board_{i}", [depth, width - 0.03, 0.012], [bx, by, z], "wood_dark")
    # Static decorative books on the bottom and upper shelves.
    rng = np.random.default_rng(7)
    for shelf, z0 in ((0, shelf_z[0]), (1, shelf_z[1]), (3, shelf_z[3])):
        y = by - width + 0.05
        k = 0
        while y < by + width - 0.08:
            if shelf == 1 and y > by - 0.05:
                break                        # leave space on shelf 1
            thick = rng.uniform(0.015, 0.035)
            hgt = rng.uniform(0.11, 0.17) if shelf != 0 else rng.uniform(0.16, 0.24)
            dep = rng.uniform(0.10, 0.13)
            b.box(f"shelf_book_{shelf}_{k}", [dep, thick, hgt], [bx + 0.02, y + thick, z0 + 0.012 + hgt],
                  f"book_{int(rng.integers(0, 8))}")
            y += 2 * thick + 0.003
            k += 1
    # A small plant pot on the top shelf.
    b.cyl("shelf_pot", 0.06, 0.05, [bx, by + 0.3, shelf_z[4] + 0.062], "terracotta")
    b.sphere("shelf_pot_leaves", 0.08, [bx, by + 0.3, shelf_z[4] + 0.17], "leaf", collide=False)


def _add_work_area(b):
    tx, ty, top = 2.3, 1.9, 0.75
    b.box("work_table_top", [0.70, 0.45, 0.025], [tx, ty, top], "wood_light")
    for i, (dx, dy) in enumerate([(-0.64, -0.39), (0.64, -0.39), (-0.64, 0.39), (0.64, 0.39)]):
        b.box(f"work_table_leg_{i}", [0.03, 0.03, (top - 0.025) / 2],
              [tx + dx, ty + dy, (top - 0.025) / 2], "wood_dark")

    cx, cy, seat = 2.3, 1.12, 0.46
    b.box("chair_seat", [0.22, 0.22, 0.025], [cx, cy, seat], "wood_light")
    b.box("chair_back", [0.22, 0.02, 0.22], [cx, cy - 0.21, seat + 0.27], "wood_light",
          quat=[0.998, -0.06, 0, 0])
    for i, (dx, dy) in enumerate([(-0.19, -0.19), (0.19, -0.19), (-0.19, 0.19), (0.19, 0.19)]):
        b.cyl(f"chair_leg_{i}", 0.018, (seat - 0.025) / 2, [cx + dx, cy + dy, (seat - 0.025) / 2], "wood_dark")
    for i, dx in enumerate((-0.19, 0.19)):
        b.cyl(f"chair_back_post_{i}", 0.016, 0.27, [cx + dx, cy - 0.21, seat + 0.25], "wood_dark")

    # A laptop-like slab and a desk lamp-free tidy top: keep surface for tasks.
    b.box("laptop_base", [0.16, 0.11, 0.008], [tx + 0.35, ty + 0.1, top + 0.033], "black_metal")
    b.box("laptop_screen", [0.16, 0.006, 0.105], [tx + 0.35, ty + 0.215, top + 0.13], "black_metal",
          quat=[0.991, -0.131, 0, 0])

    # Potted plant in the north-east corner.
    px, py = 3.55, 2.55
    b.cyl("plant_pot", 0.20, 0.20, [px, py, 0.20], "terracotta")
    b.cyl("plant_soil", 0.18, 0.01, [px, py, 0.395], "wood_dark", collide=False)
    for i, (dx, dy, z, r, m) in enumerate([(0, 0, 0.75, 0.24, "leaf"), (0.12, 0.05, 0.95, 0.18, "leaf_dark"),
                                           (-0.1, 0.08, 1.0, 0.17, "leaf"), (0.02, -0.12, 1.12, 0.15, "leaf_dark"),
                                           (-0.05, 0.0, 1.25, 0.12, "leaf")]):
        b.sphere(f"plant_leaves_{i}", r, [px + dx, py + dy, z], m, collide=False)
    b.cyl("plant_stem", 0.02, 0.3, [px, py, 0.65], "wood_dark", collide=False)


def _add_kitchen(b):
    cx, cy, hx, hy = 3.68, -1.0, 0.30, 1.30
    b.box("counter_cabinet", [hx, hy, 0.43], [cx, cy, 0.43], "cabinet")
    b.box("counter_kick", [0.01, hy, 0.05], [cx - hx + 0.03, cy, 0.05], "black_metal", collide=False)
    b.box("counter_top", [hx + 0.02, hy + 0.01, 0.025], [cx - 0.01, cy, 0.885], "stone")
    b.box("counter_backsplash", [0.005, hy, 0.30], [HALF_X - 0.005, cy, 1.21], "tiles", collide=False)
    # Cabinet door seams and handles.
    for i, y in enumerate(np.linspace(cy - hy, cy + hy, 5)[1:-1]):
        b.box(f"cabinet_seam_{i}", [0.002, 0.003, 0.38], [cx - hx - 0.001, y, 0.47], "black_metal", collide=False)
    for i, y in enumerate(np.linspace(cy - hy, cy + hy, 9)[1::2]):
        b.cyl(f"cabinet_handle_{i}", 0.008, 0.07, [cx - hx - 0.02, y + (0.1 if i % 2 else -0.1), 0.72],
              "steel", collide=False)
    # Sink basin (inset dark rectangle) and faucet.
    b.box("sink", [0.20, 0.28, 0.002], [cx - 0.02, cy + 0.6, 0.911], "steel", collide=False)
    b.cyl("faucet", 0.015, 0.12, [cx + 0.2, cy + 0.6, 1.03], "steel")
    b.box("faucet_spout", [0.09, 0.012, 0.012], [cx + 0.12, cy + 0.6, 1.14], "steel")

    # Trash bin (open box) near the counter, out of the door's swing.
    tx, ty, half, h, t = 1.25, -2.65, 0.18, 0.25, 0.008
    b.box("bin_bottom", [half, half, t], [tx, ty, t], "bin_plastic")
    b.box("bin_wall_n", [half, t, h], [tx, ty + half - t, h], "bin_plastic")
    b.box("bin_wall_s", [half, t, h], [tx, ty - half + t, h], "bin_plastic")
    b.box("bin_wall_e", [t, half, h], [tx + half - t, ty, h], "bin_plastic")
    b.box("bin_wall_w", [t, half, h], [tx - half + t, ty, h], "bin_plastic")
    b.bin_center = (tx, ty)


def _add_decor(b):
    """Extra everyday detail (added 2026-12-12): wardrobe, TV corner, fridge, curtains,
    pictures, wall clock, cushions, fruit bowl, desk lamp, coat rack, rugs...
    Big pieces collide; small decoration is visual only so it can't trip the robot."""
    m = b.material
    m("tv_screen", rgba=(0.03, 0.03, 0.05, 1), specular=0.9, shininess=1.0, reflectance=0.25)
    m("fridge_white", rgba=(0.92, 0.93, 0.94, 1), specular=0.6, shininess=0.8, reflectance=0.05)
    m("curtain", "tex_fabric", rgba=(0.55, 0.62, 0.55, 1), repeat=(2, 2), uniform=True, specular=0.02)
    m("cushion_mustard", rgba=(0.85, 0.62, 0.20, 1), specular=0.02)
    m("cushion_teal", rgba=(0.15, 0.48, 0.50, 1), specular=0.02)
    m("throw_grey", "tex_fabric", rgba=(0.62, 0.62, 0.65, 1), repeat=(3, 3), uniform=True, specular=0.02)
    m("frame_black", rgba=(0.06, 0.06, 0.06, 1), specular=0.4)
    m("art_sky", rgba=(0.45, 0.66, 0.86, 1), specular=0.05)
    m("art_sun", rgba=(0.98, 0.72, 0.25, 1), specular=0.05)
    m("art_hill", rgba=(0.30, 0.55, 0.30, 1), specular=0.05)
    m("art_sea", rgba=(0.12, 0.33, 0.55, 1), specular=0.05)
    m("art_sand", rgba=(0.90, 0.82, 0.62, 1), specular=0.05)
    m("clock_face", rgba=(0.97, 0.97, 0.95, 1), specular=0.3)
    m("fruit_apple", rgba=(0.78, 0.10, 0.10, 1), specular=0.6, shininess=0.7)
    m("fruit_orange", rgba=(0.98, 0.55, 0.05, 1), specular=0.4, shininess=0.5)
    m("fruit_banana", rgba=(0.98, 0.85, 0.25, 1), specular=0.3)
    m("bedroom_rug", rgba=(0.80, 0.78, 0.72, 1), specular=0.02)
    m("shoe", rgba=(0.20, 0.14, 0.10, 1), specular=0.3)

    def art(name, centre, on_wall, w, h, palette):
        """Framed abstract picture; on_wall is 'n', 's' or 'e'."""
        x, y, z = centre
        if on_wall in ("n", "s"):
            s = -1 if on_wall == "n" else 1
            b.box(f"{name}_frame", [w / 2 + 0.025, 0.012, h / 2 + 0.025], [x, y, z], "frame_black", collide=False)
            b.box(f"{name}_bg", [w / 2, 0.004, h / 2], [x, y + s * 0.013, z], palette[0], collide=False)
            b.box(f"{name}_band", [w / 2, 0.005, h / 5], [x, y + s * 0.015, z - h / 2 + h / 5], palette[1], collide=False)
            b.cyl(f"{name}_disc", min(w, h) / 7, 0.005, [x + w / 5, y + s * 0.016, z + h / 6], palette[2],
                  collide=False).quat = [0.7071, 0.7071, 0, 0]
        else:
            b.box(f"{name}_frame", [0.012, w / 2 + 0.025, h / 2 + 0.025], [x, y, z], "frame_black", collide=False)
            b.box(f"{name}_bg", [0.004, w / 2, h / 2], [x - 0.013, y, z], palette[0], collide=False)
            b.box(f"{name}_band", [0.005, w / 2, h / 5], [x - 0.015, y, z - h / 2 + h / 5], palette[1], collide=False)

    # --- bedroom -----------------------------------------------------------------
    # Wardrobe on the west wall between the bed and the bookshelf.
    wx, wy = -3.70, 0.20
    b.box("wardrobe", [0.29, 0.50, 1.0], [wx, wy, 1.0], "wood_light")
    b.box("wardrobe_seam", [0.002, 0.002, 0.95], [wx + 0.291, wy, 1.0], "wood_dark", collide=False)
    for i, dy in enumerate((-0.06, 0.06)):
        b.cyl(f"wardrobe_handle_{i}", 0.008, 0.10, [wx + 0.30, wy + dy, 1.05], "steel", collide=False)
    b.box("wardrobe_top_box", [0.20, 0.25, 0.10], [wx, wy - 0.15, 2.10], "cardboard", collide=False)
    # Bedside rug, a book and an alarm clock on the nightstand, two decor pillows.
    b.box("bedroom_rug", [0.55, 0.40, 0.003], [-2.9, 0.55, 0.003], "bedroom_rug", collide=False)
    b.box("nightstand_book", [0.08, 0.11, 0.012], [-1.92, 2.62, 0.552], "book_4", collide=False)
    b.box("alarm_clock", [0.045, 0.025, 0.04], [-1.75, 2.62, 0.58], "black_metal", collide=False)
    b.box("alarm_clock_face", [0.035, 0.002, 0.028], [-1.75, 2.594, 0.58], "clock_face", collide=False)
    b.ellipsoid("bed_cushion_l", [0.16, 0.05, 0.14], [-3.15, 2.55, 0.62], "cushion_teal")
    b.ellipsoid("bed_cushion_r", [0.16, 0.05, 0.14], [-2.65, 2.55, 0.62], "cushion_mustard")
    art("art_bed", [-2.9, HALF_Y - 0.015, 1.55], "n", 0.9, 0.55, ["art_sky", "art_hill", "art_sun"])

    # --- window curtains ------------------------------------------------------------
    for i, x in enumerate((-0.38, 1.58)):
        b.box(f"curtain_{i}", [0.16, 0.03, 0.92], [x, HALF_Y - 0.07, 1.42], "curtain", collide=False)
    b.cyl("curtain_rod", 0.012, 1.15, [0.6, HALF_Y - 0.07, 2.36], "black_metal",
          collide=False).quat = [0.7071, 0, 0.7071, 0]

    # --- living room ------------------------------------------------------------------
    # Low TV stand facing the sofa, with a flat screen.
    tx, ty = -1.2, -0.45
    b.box("tv_stand", [0.60, 0.17, 0.20], [tx, ty, 0.20], "wood_dark")
    b.box("tv_stand_shelf_line", [0.58, 0.002, 0.003], [tx, ty - 0.171, 0.22], "black_metal", collide=False)
    b.box("tv_base", [0.14, 0.08, 0.01], [tx, ty, 0.41], "black_metal")
    b.box("tv_neck", [0.025, 0.02, 0.08], [tx, ty + 0.02, 0.49], "black_metal", collide=False)
    b.box("tv_body", [0.50, 0.025, 0.29], [tx, ty, 0.84], "black_metal")
    b.box("tv_screen", [0.48, 0.002, 0.27], [tx, ty - 0.027, 0.84], "tv_screen", collide=False)
    b.box("game_console", [0.15, 0.10, 0.025], [tx + 0.40, ty, 0.425], "fridge_white", collide=False)
    # Throw pillows and a blanket on the sofa.
    b.box("sofa_pillow_0", [0.17, 0.06, 0.16], [-2.0, -2.50, 0.68], "cushion_mustard",
          quat=[0.985, -0.17, 0, 0.0], collide=False)
    b.box("sofa_pillow_1", [0.17, 0.06, 0.16], [-0.42, -2.50, 0.68], "cushion_teal",
          quat=[0.985, -0.17, 0, 0.0], collide=False)
    b.box("sofa_throw", [0.25, 0.42, 0.012], [-0.30, -2.55, 0.81], "throw_grey", collide=False)
    art("art_sofa_l", [-1.65, -HALF_Y + 0.015, 1.55], "s", 0.55, 0.40, ["art_sand", "art_sea", "art_sun"])
    art("art_sofa_r", [-0.75, -HALF_Y + 0.015, 1.55], "s", 0.55, 0.40, ["art_sky", "art_sea", "art_sand"])
    # Remote control and magazine on the coffee table.
    b.box("tv_remote", [0.025, 0.08, 0.008], [-0.75, -1.30, 0.453], "black_metal", collide=False)

    # --- work area -------------------------------------------------------------------------
    b.cyl("desk_lamp_base", 0.06, 0.01, [1.80, 2.20, 0.785], "black_metal", collide=False)
    b.cyl("desk_lamp_arm", 0.008, 0.18, [1.80, 2.20, 0.96], "black_metal", collide=False)
    b.cyl("desk_lamp_head", 0.05, 0.04, [1.86, 2.17, 1.13], "lamp_shade", collide=False)
    b.box("keyboard", [0.18, 0.06, 0.008], [2.55, 1.75, 0.783], "black_metal", collide=False)
    b.cyl("pen_cup", 0.035, 0.05, [1.85, 1.95, 0.825], "steel", collide=False)
    for i, (dz, mat) in enumerate(((0.0, "book_2"), (0.03, "book_6"), (0.06, "book_5"))):
        b.box(f"desk_book_{i}", [0.11, 0.08, 0.014], [1.88, 1.62, 0.79 + dz], mat, collide=False)
    # Wall shelf above the desk with a few books.
    b.box("wall_shelf", [0.55, 0.11, 0.012], [2.3, HALF_Y - 0.11, 1.55], "wood_dark", collide=False)
    for i in range(7):
        b.box(f"wall_shelf_book_{i}", [0.09, 0.018, 0.10 + 0.01 * (i % 3)],
              [1.90 + 0.04 * i, HALF_Y - 0.11, 1.662 + 0.01 * (i % 3)], f"book_{i % 8}", collide=False)
    b.cyl("wall_clock", 0.16, 0.015, [HALF_X - 0.016, 0.9, 1.95], "frame_black",
          collide=False).quat = [0.7071, 0, 0.7071, 0]
    b.cyl("wall_clock_face", 0.145, 0.004, [HALF_X - 0.033, 0.9, 1.95], "clock_face",
          collide=False).quat = [0.7071, 0, 0.7071, 0]
    b.box("wall_clock_hand_h", [0.003, 0.003, 0.07], [HALF_X - 0.04, 0.92, 1.98], "black_metal", collide=False)
    b.box("wall_clock_hand_m", [0.003, 0.11, 0.003], [HALF_X - 0.041, 0.86, 1.95], "black_metal", collide=False)

    # --- kitchen ------------------------------------------------------------------------------
    fx, fy = 3.66, 0.70
    b.box("fridge", [0.33, 0.34, 0.92], [fx, fy, 0.92], "fridge_white")
    b.box("fridge_seam", [0.002, 0.33, 0.003], [fx - 0.331, fy, 1.22], "black_metal", collide=False)
    b.cyl("fridge_handle_top", 0.01, 0.18, [fx - 0.35, fy - 0.25, 1.50], "steel", collide=False)
    b.cyl("fridge_handle_bot", 0.01, 0.18, [fx - 0.35, fy - 0.25, 0.95], "steel", collide=False)
    b.cyl("fruit_bowl", 0.13, 0.035, [3.62, -1.75, 0.945], "mug_white", collide=False)
    for i, (dx, dy, mat) in enumerate(((-0.05, 0.0, "fruit_apple"), (0.05, 0.03, "fruit_orange"),
                                       (0.0, -0.06, "fruit_apple"), (0.03, 0.08, "fruit_orange"))):
        b.sphere(f"fruit_{i}", 0.04, [3.62 + dx, -1.75 + dy, 0.99], mat, collide=False)
    b.ellipsoid("fruit_banana", [0.09, 0.025, 0.02], [3.60, -1.73, 1.04], "fruit_banana")
    b.world.geoms[-1].contype = 0
    b.world.geoms[-1].conaffinity = 0
    b.cyl("kettle", 0.08, 0.10, [3.70, -0.95, 1.01], "steel", collide=False)
    b.cyl("kettle_lid", 0.04, 0.02, [3.70, -0.95, 1.12], "black_metal", collide=False)
    b.box("cutting_board", [0.12, 0.18, 0.01], [3.60, -0.30, 0.92], "wood_light", collide=False)

    # --- entrance --------------------------------------------------------------------------------
    b.cyl("coat_rack_pole", 0.02, 0.85, [3.55, -2.65, 0.85], "wood_dark")
    b.cyl("coat_rack_base", 0.18, 0.015, [3.55, -2.65, 0.015], "wood_dark", collide=False)
    b.ellipsoid("coat_rack_coat", [0.14, 0.10, 0.40], [3.55, -2.58, 1.25], "cushion_teal")
    b.world.geoms[-1].contype = 0
    b.world.geoms[-1].conaffinity = 0
    for i, (dx, dy) in enumerate(((0.0, 0.0), (0.13, 0.02))):
        b.box(f"shoe_{i}_l", [0.05, 0.13, 0.04], [3.05 + dx, -2.75 + dy, 0.04], "shoe", collide=False)
    b.box("doormat", [0.45, 0.28, 0.004], [2.45, -2.62, 0.004], "rug", collide=False)
    b.box("light_switch", [0.035, 0.006, 0.05], [1.80, -HALF_Y + 0.006, 1.20], "fridge_white", collide=False)


# --------------------------------------------------------------------------- #
# free bodies (manipulable objects)
# --------------------------------------------------------------------------- #
def _mug(b, name, pos, mat, yaw=0.0):
    body = b.free_body(name, pos, _yaw_quat(yaw), kind="mug")
    _free_geom(body, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.04, 0.05, 0], mat, density=600)
    h = _free_geom(body, mujoco.mjtGeom.mjGEOM_CAPSULE, [0.009, 0.025, 0], mat,
                   pos=[0.052, 0, 0.0], density=600)
    h.quat = [1, 0, 0, 0]
    return body


def _book(b, name, pos, mat, quat=(1, 0, 0, 0), half=(0.10, 0.14, 0.015)):
    body = b.free_body(name, pos, quat, kind="book")
    _free_geom(body, mujoco.mjtGeom.mjGEOM_BOX, half, mat, density=700)
    return body


def _add_objects(b):
    # Mugs: two on the coffee table, one on the work table, one on the counter.
    _mug(b, "mug_red", [-1.45, -1.38, 0.445 + 0.051], "mug_red", yaw=30)
    _mug(b, "mug_white", [-0.85, -1.52, 0.445 + 0.051], "mug_white", yaw=-60)
    _mug(b, "mug_blue", [2.0, 1.75, 0.775 + 0.051], "mug_blue", yaw=120)
    _mug(b, "mug_yellow", [3.55, -0.3, 0.91 + 0.051], "mug_yellow", yaw=200)

    # Books: two lying on the coffee table, two standing on the bookshelf.
    _book(b, "book_table_1", [-1.15, -1.55, 0.445 + 0.016], "book_1", _yaw_quat(10))
    _book(b, "book_table_2", [-1.17, -1.53, 0.445 + 0.048], "book_3", _yaw_quat(-15))
    _book(b, "book_shelf_1", [-3.83, -0.90, 0.912 + 0.141], "book_0", half=(0.11, 0.018, 0.14))
    _book(b, "book_shelf_2", [-3.83, -0.84, 0.912 + 0.141], "book_4", half=(0.11, 0.022, 0.14))

    # A cardboard box on the floor and a ball.
    box = b.free_body("cardboard_box", [1.55, -1.25, 0.121], _yaw_quat(20), kind="box")
    _free_geom(box, mujoco.mjtGeom.mjGEOM_BOX, [0.17, 0.13, 0.12], "cardboard", density=120)
    ball = b.free_body("ball", [0.9, 1.3, 0.111], kind="ball")
    _free_geom(ball, mujoco.mjtGeom.mjGEOM_SPHERE, [0.11, 0, 0], "ball_rubber", density=80)

    # Trash on the floor (for the cleaning task).
    for name, pos in (("trash_paper_1", [0.95, -0.65, 0.036]),
                      ("trash_paper_2", [-0.45, 0.95, 0.036]),
                      ("trash_paper_3", [1.9, 0.2, 0.036])):
        p = b.free_body(name, pos, kind="trash")
        _free_geom(p, mujoco.mjtGeom.mjGEOM_SPHERE, [0.035, 0, 0], "paper", density=150)
    can = b.free_body("trash_can_1", [1.45, 0.55, 0.0605], kind="trash")
    _free_geom(can, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.033, 0.06, 0], "can_red", density=200)
    can2 = b.free_body("trash_can_2", [0.35, 1.65, 0.034], [0.7071, 0.7071, 0, 0], kind="trash")
    _free_geom(can2, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.033, 0.06, 0], "can_silver", density=200)
    bottle = b.free_body("trash_bottle", [-0.65, -0.55, 0.036], _yaw_quat(35), kind="trash")
    _free_geom(bottle, mujoco.mjtGeom.mjGEOM_CAPSULE, [0.034, 0.09, 0], "bottle",
               density=150).quat = [0.7071, 0, 0.7071, 0]


# --------------------------------------------------------------------------- #
# lights, cameras, visual quality
# --------------------------------------------------------------------------- #
def _add_lights_and_cameras(b, spec):
    vis = spec.visual
    vis.quality.shadowsize = 4096
    vis.quality.offsamples = 8
    vis.global_.offwidth = 1280
    vis.global_.offheight = 720
    vis.headlight.ambient = [0.28, 0.28, 0.28]
    vis.headlight.diffuse = [0.22, 0.22, 0.22]
    vis.headlight.specular = [0.0, 0.0, 0.0]
    vis.map.znear = 0.01
    vis.map.haze = 0.0

    def spot(name, pos, target, diffuse, cutoff=65, shadow=True):
        d = np.asarray(target, float) - np.asarray(pos, float)
        d /= np.linalg.norm(d)
        b.world.add_light(name=name, type=mujoco.mjtLightType.mjLIGHT_SPOT, pos=list(pos),
                          dir=list(d), castshadow=shadow, cutoff=cutoff, exponent=6,
                          diffuse=list(diffuse), specular=[0.25, 0.25, 0.25],
                          ambient=[0.0, 0.0, 0.0], attenuation=[1.0, 0.0, 0.0])

    spot("ceiling_spot_center", [0.3, 0.0, 2.65], [0.3, 0.0, 0.0], [0.55, 0.53, 0.50], cutoff=75)
    spot("ceiling_spot_living", [-1.4, -1.6, 2.65], [-1.3, -1.8, 0.0], [0.40, 0.38, 0.35], cutoff=70)
    spot("ceiling_spot_work", [2.4, 1.2, 2.65], [2.4, 1.6, 0.0], [0.40, 0.38, 0.35], cutoff=70)
    spot("window_daylight", [0.6, 2.9, 2.0], [0.4, 0.5, 0.0], [0.30, 0.33, 0.40], cutoff=80, shadow=False)
    spot("kitchen_spot", [3.4, -1.0, 2.6], [3.6, -1.0, 0.9], [0.25, 0.24, 0.22], cutoff=70, shadow=False)
    for name, pos in (("floor_lamp_light", [-2.65, -2.55, 1.45]), ("table_lamp_light", [-1.85, 2.7, 0.80])):
        b.world.add_light(name=name, type=mujoco.mjtLightType.mjLIGHT_POINT, pos=pos,
                          castshadow=False, diffuse=[0.25, 0.20, 0.12], specular=[0, 0, 0],
                          attenuation=[0.6, 0.6, 0.0])

    def cam(name, pos, target, fovy=60.0):
        b.world.add_camera(name=name, pos=list(pos), quat=list(_look_quat(pos, target)), fovy=fovy)

    cam("overview", [3.85, -2.85, 2.55], [-0.9, 0.6, 0.3], fovy=70)
    cam("overview_2", [-3.85, 2.85, 2.55], [1.0, -1.0, 0.3], fovy=70)
    cam("living_room", [1.2, 0.3, 1.5], [-1.4, -2.0, 0.45], fovy=60)
    cam("table_closeup", [2.3, 0.35, 1.45], [2.2, 1.85, 0.75], fovy=55)
    cam("robot_view", [-2.2, 1.0, 1.4], [0.0, 0.0, 0.8], fovy=55)

    # Head camera rigidly attached to the torso, at head height, looking +x
    # and pitched down 20 degrees.
    torso = spec.body("torso_link")
    pitch = np.radians(20.0)
    head_pos = np.array([0.08, 0.0, 0.42])
    target = head_pos + np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
    torso.add_camera(name="head_cam", pos=list(head_pos), quat=list(_look_quat(head_pos, target)),
                     fovy=70)


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def build_realistic_scene(use_weld=False, xml=G1_XML):
    """Compile the G1 in the realistic room. Returns (model, data, ids)."""
    OBJECTS.clear()
    spec = mujoco.MjSpec.from_file(str(xml))
    b = _Builder(spec)

    _add_materials(b)
    _add_shell(b)
    _add_bedroom(b)
    _add_living_room(b)
    _add_work_area(b)
    _add_kitchen(b)
    _add_decor(b)
    _add_objects(b)
    _add_lights_and_cameras(b, spec)
    _add_pelvis_weld(spec, use_weld)

    # Extend every keyframe with the new joints (door hinge + free bodies), in
    # the order they appear in qpos: G1 first, then world children in order.
    extra = [b.door_qpos]
    for _, pos, quat in b.free_bodies:
        extra += list(pos) + list(quat)
    for key in spec.keys:
        if len(key.qpos):
            key.qpos = list(key.qpos) + extra

    model = spec.compile()
    data = mujoco.MjData(model)

    ids = {
        "pelvis": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"),
        "torso": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"),
        "key_stand": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand"),
        "weld": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "pelvis_anchor"),
        "door_hinge": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "door_hinge"),
        "bin_center": b.bin_center,
        "objects": {name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
                    for name in OBJECTS},
        "object_kinds": dict(OBJECTS),
        "cameras": [model.cam(i).name for i in range(model.ncam)],
    }
    return model, data, ids


if __name__ == "__main__":
    m, d, ids = build_realistic_scene()
    print(f"nq={m.nq} nu={m.nu} nbody={m.nbody} ngeom={m.ngeom} nlight={m.nlight} "
          f"cameras={ids['cameras']}")
    print("objects:", ids["object_kinds"])
