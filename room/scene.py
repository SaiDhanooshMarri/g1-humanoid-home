"""Scene builder for the humanoid-city project.

Loads the humanoid model from ``assets/humanoid.xml`` and adds a simple room
(floor is the model's existing ground plane, plus four walls and basic
furniture built from boxes). Also adds a ``pelvis_anchor`` weld equality that
can be toggled with ``data.eq_active`` (used by the ``USE_WELD`` debug flag).

All dimensions are in metres.
"""

from pathlib import Path

import mujoco
import numpy as np

ASSET_DIR = Path(__file__).resolve().parent / "assets"
HUMANOID_XML = ASSET_DIR / "humanoid.xml"

ROOM_HALF = 3.0          # interior half-size of the room (6 m x 6 m)
WALL_HEIGHT = 2.5
WALL_THICK = 0.1

_WOOD = [0.45, 0.30, 0.18, 1.0]
_WOOD_DARK = [0.32, 0.20, 0.12, 1.0]
_WALL = [0.74, 0.71, 0.67, 1.0]
_MATTRESS = [0.90, 0.90, 0.95, 1.0]
_PILLOW = [0.80, 0.85, 0.95, 1.0]
_SHEET = [0.25, 0.45, 0.70, 1.0]
_FABRIC = [0.30, 0.45, 0.35, 1.0]


def _box(spec, name, half, pos, rgba):
    """Add an axis-aligned box geom to the world body."""
    geom = spec.worldbody.add_geom()
    geom.name = name
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size = [float(half[0]), float(half[1]), float(half[2])]
    geom.pos = [float(pos[0]), float(pos[1]), float(pos[2])]
    geom.rgba = [float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])]
    return geom


def _add_walls(spec):
    h = WALL_HEIGHT / 2.0
    # Boxes are centered at +-ROOM_HALF +- thickness; interior stays 6x6.
    off = ROOM_HALF + WALL_THICK
    _box(spec, "wall_north", [ROOM_HALF + WALL_THICK, WALL_THICK, h],
         [0.0, off, h], _WALL)
    _box(spec, "wall_south", [ROOM_HALF + WALL_THICK, WALL_THICK, h],
         [0.0, -off, h], _WALL)
    _box(spec, "wall_east", [WALL_THICK, ROOM_HALF, h],
         [off, 0.0, h], _WALL)
    _box(spec, "wall_west", [WALL_THICK, ROOM_HALF, h],
         [-off, 0.0, h], _WALL)


def _add_bed(spec):
    cx, cy = -2.0, 1.6
    # frame / base
    _box(spec, "bed_frame", [0.70, 1.00, 0.15], [cx, cy, 0.15], _WOOD_DARK)
    # mattress
    _box(spec, "bed_mattress", [0.66, 0.96, 0.10], [cx, cy, 0.40], _MATTRESS)
    # blanket (thin, on top of mattress)
    _box(spec, "bed_blanket", [0.66, 0.70, 0.03], [cx, cy - 0.25, 0.53], _SHEET)
    # pillow
    _box(spec, "bed_pillow", [0.30, 0.32, 0.07], [cx, cy + 0.62, 0.57], _PILLOW)


def _add_table(spec):
    cx, cy = 1.9, 1.7
    top_z, top_half = 0.56, 0.04
    _box(spec, "table_top", [0.50, 0.70, top_half], [cx, cy, top_z], _WOOD)
    leg_half = [0.04, 0.04, (top_z - top_half) / 2.0]
    leg_z = (top_z - top_half) / 2.0
    for dx in (-0.42, 0.42):
        for dy in (-0.62, 0.62):
            _box(spec, f"table_leg_{dx:+.0f}_{dy:+.0f}", leg_half,
                 [cx + dx, cy + dy, leg_z], _WOOD_DARK)


def _add_chair(spec):
    cx, cy = 1.9, 0.55
    seat_z, seat_half = 0.47, 0.03
    _box(spec, "chair_seat", [0.25, 0.25, seat_half], [cx, cy, seat_z], _FABRIC)
    _box(spec, "chair_back", [0.25, 0.03, 0.30],
         [cx, cy - 0.22, seat_z + 0.30], _FABRIC)
    leg_half = [0.03, 0.03, (seat_z - seat_half) / 2.0]
    leg_z = (seat_z - seat_half) / 2.0
    for dx in (-0.20, 0.20):
        for dy in (-0.20, 0.20):
            _box(spec, f"chair_leg_{dx:+.0f}_{dy:+.0f}", leg_half,
                 [cx + dx, cy + dy, leg_z], _WOOD_DARK)


def _add_pelvis_weld(spec, active):
    eq = spec.add_equality()
    eq.name = "pelvis_anchor"
    eq.type = mujoco.mjtEq.mjEQ_WELD
    eq.objtype = mujoco.mjtObj.mjOBJ_BODY
    eq.name1 = "pelvis"
    eq.name2 = ""
    eq.active = bool(active)
    # Stiff constraint so the debug weld really holds the pelvis.
    eq.solref[0] = 0.004
    eq.solref[1] = 1.0
    eq.solimp[0] = 1.0
    eq.solimp[1] = 1.0
    eq.solimp[2] = 0.0001
    return eq


def build_scene(use_weld=False):
    """Compile the humanoid-in-a-room scene.

    Returns (model, data, ids) where ids maps names to resolved ids.
    """
    spec = mujoco.MjSpec.from_file(str(HUMANOID_XML))
    _add_walls(spec)
    _add_bed(spec)
    _add_table(spec)
    _add_chair(spec)
    _add_pelvis_weld(spec, use_weld)

    model = spec.compile()
    data = mujoco.MjData(model)

    ids = {
        "pelvis": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"),
        "torso": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso"),
        "key_stand": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand"),
        "weld": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "pelvis_anchor"),
    }
    return model, data, ids


def stand_targets(model, ids):
    """Position-servo target for each actuator = stand keyframe joint angle."""
    key = model.key_qpos[ids["key_stand"]]
    target = np.zeros(model.nu)
    for act in range(model.nu):
        joint = model.actuator_trnid[act, 0]
        qadr = model.jnt_qposadr[joint]
        target[act] = key[qadr]
    return target
