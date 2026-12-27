"""Unitree G1 (29 DoF) with a Wuji Hand 2 on each wrist and fingertip touch sensors.

Built with MjSpec: the menagerie G1 body, its rubber hands removed, a Wuji Hand 2 (20 joints each)
attached at each wrist through a small adapter frame. The Wuji collision meshes are replaced by
capsules (one per phalanx, sized from the mesh bounding boxes) and a palm box, so the same model
also runs in MJX. Every fingertip gets a touch sensor (site volume over the distal pad).

Contact groups: hand geoms collide with objects, furniture and the floor, but not with the robot's
own body or with each other (keeps the fingers from jamming at rest).

Concepts used: MjSpec model composition (attach a child model to a frame); touch sensors as
site-volume normal-force sums (MuJoCo sensor model); capsule approximations of mesh links for MJX.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROOM = next((p for p in (ROOT / "humanoid-city", ROOT / "room") if p.exists()), ROOT / "humanoid-city")   # "room" in the repository
import os
G1_XML = Path(os.environ.get("G1_XML", ROOM / "assets" / "mujoco_menagerie" / "unitree_g1" / "g1.xml"))
WUJI_DIR = Path(os.environ.get("WUJI_DIR", ROOT / "assets" / "wuji-description" / "hand2" / "hand2_2" / "body" / "mjcf"))

FINGERS = ["thumb", "index_finger", "middle_finger", "ring_finger", "pinky"]
SHORT = ["th", "if", "mf", "rf", "lf"]

# contact bits
HAND_CT, HAND_CA = 2, 0
WORLD_CA = 3          # furniture / floor / objects accept both robot body (1) and hands (2)

LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
WAIST = ["waist_yaw", "waist_roll", "waist_pitch"]
BODY_JOINTS = ([f"left_{j}_joint" for j in LEG] + [f"right_{j}_joint" for j in LEG]
               + [f"{j}_joint" for j in WAIST]
               + [f"left_{j}_joint" for j in ARM] + [f"right_{j}_joint" for j in ARM])


def _quat_mul(a, b):
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.asarray(a, float), np.asarray(b, float))
    return q


def _axis_quat(axis, deg):
    a = np.radians(deg) / 2
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.array([np.cos(a), *(np.sin(a) * axis)])


def _mesh_boxes(xml_path):
    """Per-body (center, half-extent) of the collision mesh, in the body frame."""
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    out = {}
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        b = m.body(m.geom_bodyid[g]).name
        c = m.geom_aabb[g, :3].copy()
        h = m.geom_aabb[g, 3:].copy()
        # aabb is in the geom frame; transform the centre to the body frame (axes are aligned here,
        # the Wuji meshes have identity geom frames, but rotate in general for safety)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        R = R.reshape(3, 3)
        out[b] = (m.geom_pos[g] + R @ c, np.abs(R) @ h)
    return out


def _wuji_spec(side):
    xml = WUJI_DIR / f"{side}.xml"
    hs = mujoco.MjSpec.from_file(str(xml))
    hs.meshdir = str(WUJI_DIR.parent / "meshes" / ("right" if side == "right" else "left"))
    boxes = _mesh_boxes(xml)
    p = side[0] + "_"
    for g in list(hs.geoms):
        if g.contype or g.conaffinity:
            hs.delete(g)       # drop the mesh colliders
    for body in hs.bodies:
        name = body.name
        if name not in boxes or name.endswith("_mount") or name.endswith("tip_sensor_frame"):
            continue
        c, h = boxes[name]
        kw = dict(contype=HAND_CT, conaffinity=HAND_CA, group=3, condim=4, priority=1,
                  friction=[1.2, 0.02, 0.002], density=0, rgba=[0.2, 0.6, 1, 0.35])
        if name == p + "wrist":
            # palm: a box over the lower half of the wrist shell (where the fingers attach)
            lo, hi = c - h, c + h
            zc = 0.5 * (hi[2] + (lo[2] + hi[2]) / 2)
            zc = lo[2] + 0.45 * (hi[2] - lo[2])
            body.add_geom(name=f"{p}palm_col", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[c[0], c[1], zc],
                          size=[h[0] * 0.9, h[1] * 0.8, 0.45 * (hi[2] - lo[2]) * 0.9], **kw)
            continue
        if name.endswith("_proximal") and "abd" not in name:
            continue           # the tiny knuckle links are covered by the next capsule
        ax = int(np.argmax(h))
        r = float(np.clip(np.mean(np.delete(h, ax)), 0.006, 0.0105))
        half = max(h[ax] - r, 0.002)
        a, b = c.copy(), c.copy()
        a[ax] -= half
        b[ax] += half
        body.add_geom(name=f"{name}_col", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b], size=[r, 0, 0], **kw)
    # touch pads on the distal links: a sphere covering the fingertip pad
    for f in FINGERS:
        tip = hs.site(f"{p}{f}_tip")
        distal = tip.parent
        tp = np.array(tip.pos, float)
        distal.add_site(name=f"{p}{f}_touch", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=(tp + [0, 0, 0.010]).tolist(),
                        size=[0.0135, 0, 0], rgba=[1, 0.3, 0.1, 0.25], group=4)
    # thumb middle phalanx pad (the thumb often presses with its side/middle pad on a cylinder)
    tm = hs.body(f"{p}thumb_middle")
    tm.add_site(name=f"{p}thumb_mid_touch", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, pos=[0, 0, -0.018],
                size=[0.014, 0.014, 0.022], rgba=[1, 0.3, 0.1, 0.25], group=4)
    for s in list(hs.sensors):
        hs.delete(s)
    for mat in hs.materials:
        mat.name = p + mat.name
    for g in hs.geoms:
        if g.material:
            g.material = p + g.material
    return hs


# Mount: Wuji fingers point along -z of its mount; the G1 forearm points along +x of the wrist yaw
# link. Rotate -90 deg about y (so -z -> +x), then roll about x so that the palm (+y of the Wuji
# frame for the right hand) faces the body midline with the elbow bent (as the G1's own hand).
def _mount_quat(side):
    q = _axis_quat([0, 1, 0], -90.0)
    roll = 0.0
    return _quat_mul(_axis_quat([1, 0, 0], roll), q)


def build_spec(hand_kp_scale=6.0):
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    spec.meshdir = str(G1_XML.parent / "assets")
    for k in list(spec.keys):
        spec.delete(k)
    # remove the rubber hands (visual meshes on the wrist yaw links)
    for g in list(spec.geoms):
        if g.meshname in ("left_rubber_hand", "right_rubber_hand"):
            spec.delete(g)
    # robot body collisions: contype 1, conaffinity 1 (default); keep
    for side in ("left", "right"):
        hs = _wuji_spec(side)
        wrist = spec.body(f"{side}_wrist_yaw_link")
        y = -0.003 if side == "right" else 0.003
        frame = wrist.add_frame(pos=[0.045, y, 0.0], quat=_mount_quat(side).tolist())
        frame.attach_body(hs.body(f"{side[0]}_mount"), "", "")
    # hip-region links whose conservative collision meshes overlap in a deep squat (they sit next to
    # the hip joints; the real robot's shells clear each other there)
    for side in ("left", "right"):
        for a, b in (("torso_link", f"{side}_hip_yaw_link"), ("pelvis", f"{side}_hip_roll_link"),
                     ("torso_link", f"{side}_hip_roll_link")):
            spec.add_exclude(bodyname1=a, bodyname2=b)
    # stronger hand position servos (the stock gains are tiny); force limits stay at the real values
    for a in spec.actuators:
        if a.name[:2] in ("r_", "l_") and a.name[2:4].isupper():
            a.gainprm[0] *= hand_kp_scale
            a.biasprm[1] *= hand_kp_scale
            a.biasprm[2] *= hand_kp_scale * 0.5
    # touch sensors (5 per hand)
    for side in "rl":
        for f in FINGERS:
            spec.add_sensor(name=f"{side}_{f}_touch", type=mujoco.mjtSensor.mjSENS_TOUCH,
                            objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{side}_{f}_touch")
        spec.add_sensor(name=f"{side}_thumb_mid_touch", type=mujoco.mjtSensor.mjSENS_TOUCH,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{side}_thumb_mid_touch")
    # sites used by the controller
    torso = spec.body("torso_link")
    torso.add_site(name="head", pos=[0.06, 0, 0.43], size=[0.01] * 3, group=5)
    pitch = np.radians(35.0)
    hp = np.array([0.08, 0.0, 0.42])
    tgt = hp + np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
    z = hp - tgt
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    yv = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, yv, z]).flatten())
    torso.add_camera(name="head_cam", pos=hp.tolist(), quat=q.tolist(), fovy=75)
    return spec


def palm_frame(model, data, side):
    """Palm centre position and rotation (x: thumb side, y: palm normal out of the palm, z: finger direction)."""
    b = model.body(f"{side[0]}_wrist").id
    R = data.xmat[b].reshape(3, 3)
    p = data.xpos[b] + R @ np.array([0.004, 0.0, -0.06])
    # Wuji frame: fingers -z, palm normal +y (right). Left hand mirrored.
    ex = R[:, 0]
    ey = R[:, 1] if side == "right" else -R[:, 1]
    ez = -R[:, 2]
    return p, np.column_stack([ex, ey, ez])


if __name__ == "__main__":
    spec = build_spec()
    m = spec.compile()
    d = mujoco.MjData(m)
    print(f"nq={m.nq} nv={m.nv} nu={m.nu} nsensor={m.nsensor} ngeom={m.ngeom} mass={m.body_subtreemass[1]:.2f}")
    hand_caps = [m.geom(i).name for i in range(m.ngeom) if m.geom_contype[i] == HAND_CT]
    print(len(hand_caps), "hand colliders")
    print("mesh colliders left on the hands:",
          sum(1 for i in range(m.ngeom) if m.geom_type[i] == 7 and m.geom_contype[i] and
              m.body(m.geom_bodyid[i]).name[:2] in ("r_", "l_")))
