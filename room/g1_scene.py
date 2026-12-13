"""Build the Unitree G1 (with hands) inside the project room.

Loads the ready-made Menagerie model ``unitree_g1/g1_with_hands.xml`` and
adds a floor, a light, four walls, and simple box furniture. The G1 already
ships 43 position (PD) actuators (kp=500, dampratio=1) and a ``stand``
keyframe, so no model surgery is needed.

All dimensions are in metres.
"""

from pathlib import Path

import mujoco
import numpy as np

from scene import (
    ASSET_DIR,
    _add_bed,
    _add_chair,
    _add_pelvis_weld,
    _add_table,
    _add_walls,
)

G1_XML = ASSET_DIR / "mujoco_menagerie" / "unitree_g1" / "g1_with_hands.xml"
G1_NO_HANDS_XML = ASSET_DIR / "mujoco_menagerie" / "unitree_g1" / "g1.xml"


def _add_floor_and_light(spec):
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0.0, 0.0, 0.05]
    floor.pos = [0.0, 0.0, 0.0]
    floor.rgba = [0.80, 0.84, 0.90, 1.0]
    floor.condim = 3
    floor.friction = [1.0, 0.1, 0.1]

    light = spec.worldbody.add_light()
    light.name = "room_light"
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.pos = [0.0, 0.0, 3.0]
    light.dir = [0.0, 0.0, -1.0]
    light.diffuse = [1.0, 1.0, 1.0]
    light.specular = [0.3, 0.3, 0.3]
    light.ambient = [0.2, 0.2, 0.2]


def build_scene(use_weld=False, xml=G1_XML):
    """Compile the G1-in-a-room scene.

    ``xml`` selects the Menagerie model (default: the 43-DoF with-hands one).
    Returns (model, data, ids) where ids maps names to resolved ids.
    """
    spec = mujoco.MjSpec.from_file(str(xml))
    _add_floor_and_light(spec)
    _add_walls(spec)
    _add_bed(spec)
    _add_table(spec)
    _add_chair(spec)
    _add_pelvis_weld(spec, use_weld)

    model = spec.compile()
    data = mujoco.MjData(model)

    ids = {
        "pelvis": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"),
        "key_stand": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand"),
        "weld": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "pelvis_anchor"),
    }
    return model, data, ids


def stand_targets(model, ids):
    """Position-servo targets = the ``stand`` keyframe's ctrl vector."""
    return np.array(model.key_ctrl[ids["key_stand"]], dtype=float, copy=True)
