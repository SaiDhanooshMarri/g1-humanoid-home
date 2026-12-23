"""G1 standing reach (TASKS_ROOM #3): touch a mug on a table with the right-hand fingertips.

The G1 (with three-finger hands) stands with its pelvis fixed; only the 7 right-arm joints and
the 7 right-hand joints are learned. A mug sits at a random spot on a table in front and to the
right. Success means a human-like touch: the thumb tip and at least one finger tip on the mug
surface at the same time, the mug still upright and not shoved away, held for 0.5 s.

Runs on MJX (JAX) in the MuJoCo Playground env format, so Brax PPO can train it on the GPU.
Concepts used: Playground/Brax env + PPO training loop pattern; dense distance shaping with tanh
kernels (common in robot-learning reward design).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx

from mujoco_playground._src import mjx_env

HERE = Path(__file__).resolve().parent
# MuJoCo Menagerie: $MENAGERIE_DIR, or the clone that the room code uses
MENAGERIE = Path(os.environ.get("MENAGERIE_DIR") or next(
    (p for d in ("room", "humanoid-city") if (p := HERE.parents[1] / d / "assets" / "mujoco_menagerie").is_dir()),
    HERE.parents[1] / "room" / "assets" / "mujoco_menagerie"))
G1_XML = MENAGERIE / "unitree_g1" / "g1_with_hands.xml"

ARM = ["right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
       "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw"]
HAND = ["right_hand_thumb_0", "right_hand_thumb_1", "right_hand_thumb_2", "right_hand_index_0",
        "right_hand_index_1", "right_hand_middle_0", "right_hand_middle_1"]
LEARNED = [j + "_joint" for j in ARM + HAND]

TABLE_TOP = 0.78
MUG_R, MUG_HALF_H = 0.04, 0.05
MUG_XY_LO = (0.30, -0.30)
MUG_XY_HI = (0.40, -0.05)

# contact bits: hand (contype 2) touches mug and the table box; mug (contype 1) touches the table plane
HAND_CT, HAND_CA = 2, 0
OBJ_CT, OBJ_CA = 1, 3


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.005,
        task="touch",                # "touch" (TASKS_ROOM #3) or "lift": pinch the mug and raise it 5 cm
        lift_height=0.05,
        episode_length=250,          # 5 s
        action_repeat=1,
        action_scale=0.04,           # rad per step change of the joint target (2 rad/s max)
        hold_steps=25,               # 0.5 s of touch counts as success
        touch_tol=0.012,             # fingertip within 1.2 cm of the mug surface = touching
        reward_scales=config_dict.create(
            reach=1.0, tips=2.0, touch=2.0, pinch=3.0, fingers=2.0, lift=6.0, success=5.0,
            mug_moved=-4.0, mug_tilt=-4.0, palm_on_mug=-0.5, action_rate=-0.02, fell=-20.0,
        ),
    )


def build_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    keep = set(LEARNED)
    for key in list(spec.keys):
        spec.delete(key)
    for act in list(spec.actuators):
        if act.target not in keep:
            spec.delete(act)
    # frozen left arm: hang it with a bent elbow (looks natural; it has no collisions, so the task is unchanged)
    le = spec.body("left_elbow_link")
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.array(le.quat, float), np.array([np.cos(0.6), 0, np.sin(0.6), 0]))
    le.quat = q
    for j in list(spec.joints):
        if j.name not in keep:
            spec.delete(j)           # removing a joint welds the body to its parent (pelvis to world)
    # the original collision meshes are replaced by simple shapes on the hand only
    for g in list(spec.geoms):
        if g.contype or g.conaffinity:
            if g.classname.name in ("collision", "foot") or g.group == 3:
                spec.delete(g)
            else:
                g.contype, g.conaffinity = 0, 0

    def body(name):
        return spec.body(name)

    def add_col(b, **kw):
        g = b.add_geom(contype=HAND_CT, conaffinity=HAND_CA, group=3, condim=3, friction=[1.0, 0.02, 0.001],
                       density=0, rgba=[0.2, 0.6, 1, 0.4], **kw)
        return g

    palm = body("right_wrist_yaw_link")
    for z in (-0.022, 0.022):        # palm as two capsules (capsule-cylinder and capsule-plane are fast in MJX)
        add_col(palm, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.055, -0.004, z, 0.115, -0.004, z], size=[0.018, 0, 0])
    palm.add_site(name="palm", pos=[0.085, 0.016, 0], size=[0.01] * 3)
    for f in ("index", "middle"):
        add_col(body(f"right_hand_{f}_0_link"), type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.005, 0, 0, 0.042, 0, 0],
                size=[0.011, 0, 0])
        tip = body(f"right_hand_{f}_1_link")
        add_col(tip, name=f"{f}_tip_col", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.004, 0, 0, 0.036, 0, 0],
                size=[0.01, 0, 0])
        tip.add_site(name=f"{f}_tip", pos=[0.042, 0, 0], size=[0.008] * 3)
    add_col(body("right_hand_thumb_1_link"), type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0.008, 0, 0, 0.042, 0],
            size=[0.011, 0, 0])
    th = body("right_hand_thumb_2_link")
    add_col(th, name="thumb_tip_col", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0.004, 0, 0, 0.036, 0],
            size=[0.01, 0, 0])
    th.add_site(name="thumb_tip", pos=[0, 0.042, 0], size=[0.008] * 3)

    wb = spec.worldbody
    wood = spec.add_material(name="wood", rgba=[0.55, 0.38, 0.22, 1])
    ceramic = spec.add_material(name="ceramic", rgba=[0.15, 0.35, 0.75, 1])
    spec.add_material(name="floor_mat", rgba=[0.45, 0.45, 0.42, 1])
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], contype=0, conaffinity=0,
                material="floor_mat")
    wb.add_light(pos=[0.5, -0.5, 2.5], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8], castshadow=True)
    # visual table top; its collision is a plane at the top surface (fast in MJX, and cylinder-box is unsupported)
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.45, -0.15, TABLE_TOP - 0.02],
                size=[0.2, 0.35, 0.02], contype=0, conaffinity=0, material="wood")
    # the mug stands on a plane at the top surface; the hand collides with the real box (only the hand sees it)
    wb.add_geom(name="table_plane", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0.45, -0.15, TABLE_TOP],
                size=[0.2, 0.35, 0.01], contype=0, conaffinity=1, rgba=[0, 0, 0, 0], group=3, friction=[0.8, 0.02, 0.001])
    wb.add_geom(name="table_box", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.45, -0.15, TABLE_TOP - 0.02],
                size=[0.2, 0.35, 0.02], contype=0, conaffinity=2, rgba=[0, 0, 0, 0], group=3)
    for dx in (-0.17, 0.17):
        for dy in (-0.32, 0.32):
            wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.45 + dx, -0.15 + dy, (TABLE_TOP - 0.04) / 2],
                        size=[0.02, 0.02, (TABLE_TOP - 0.04) / 2], contype=0, conaffinity=0, material="wood")
    mug = wb.add_body(name="mug", pos=[0.35, -0.15, TABLE_TOP + MUG_HALF_H])
    mug.add_freejoint(name="mug_free")
    mug.add_geom(name="mug_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[MUG_R, MUG_HALF_H, 0], mass=0.25,
                 contype=OBJ_CT, conaffinity=OBJ_CA, material="ceramic", condim=3, friction=[0.8, 0.02, 0.001])
    mug.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[MUG_R + 0.012, 0, 0.005], size=[0.012, 0.006, 0.03],
                 contype=0, conaffinity=0, density=0, material="ceramic")   # handle, faces away from the robot
    mug.add_site(name="mug_center", size=[0.005] * 3)

    # camera in front and to the robot's right, looking at the mug area
    eye, look = np.array([0.95, -1.05, 1.30]), np.array([0.30, -0.15, 0.88])
    fwd = (look - eye) / np.linalg.norm(look - eye)
    right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    wb.add_camera(name="side", pos=eye.tolist(), xyaxes=right.tolist() + up.tolist(), fovy=50)
    wb.add_light(pos=[1.2, -1.2, 2.0], dir=[-0.5, 0.5, -0.7], diffuse=[0.5, 0.5, 0.5], castshadow=False)
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.compiler.fusestatic = True    # merge the frozen legs, torso and left arm into few bodies
    spec.option.timestep = default_config().sim_dt
    spec.option.iterations = 6
    spec.option.ls_iterations = 8
    return spec.compile()


class G1ReachMug(mjx_env.MjxEnv):
    def __init__(self, config: config_dict.ConfigDict = None,
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        super().__init__(config or default_config(), config_overrides)
        self._mj_model = build_model()
        self._mj_model.opt.timestep = self._config.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl="jax")
        m = self._mj_model
        assert m.nu == 14, m.nu
        self._qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in LEARNED])
        self._vadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in LEARNED])
        self._lo, self._hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        self._mug_q = m.jnt_qposadr[m.joint("mug_free").id]
        self._mug_body = m.body("mug").id
        self._palm = m.site("palm").id
        self._tips = np.array([m.site(s).id for s in ("thumb_tip", "index_tip", "middle_tip")])
        # resting pose: arm hanging at the side, elbow slightly bent, hand relaxed (below and behind the table edge)
        q0 = np.zeros(14)
        q0[LEARNED.index("right_elbow_joint")] = 1.2
        self._q0 = jp.array(np.clip(q0, self._lo, self._hi))

    # ---- required properties
    @property
    def xml_path(self) -> str:
        return str(G1_XML)

    @property
    def action_size(self) -> int:
        return 14

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    # ---- episode
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, r1, r2 = jax.random.split(rng, 3)
        xy = jax.random.uniform(r1, (2,), minval=jp.array(MUG_XY_LO), maxval=jp.array(MUG_XY_HI))
        mug_pos = jp.array([xy[0], xy[1], TABLE_TOP + MUG_HALF_H])
        q_arm = jp.clip(self._q0 + jax.random.uniform(r2, (14,), minval=-0.1, maxval=0.1), self._lo, self._hi)
        qpos = jp.zeros(self._mj_model.nq)
        qpos = qpos.at[self._qadr].set(q_arm)
        qpos = qpos.at[self._mug_q:self._mug_q + 3].set(mug_pos).at[self._mug_q + 3].set(1.0)
        data = mjx_env.make_data(self._mj_model, qpos=qpos, qvel=jp.zeros(self._mj_model.nv), ctrl=q_arm,
                                 impl="jax")
        data = mjx.forward(self._mjx_model, data)
        info = {"rng": rng, "mug_start": mug_pos, "hold": jp.zeros(()), "last_act": jp.zeros(14),
                "succeeded": jp.zeros(())}
        metrics = {k: jp.zeros(()) for k in self._config.reward_scales.keys()}
        metrics.update(hold=jp.zeros(()), n_touch=jp.zeros(()), thumb_touch=jp.zeros(()), finger_dist=jp.zeros(()), success_rate=jp.zeros(()))
        obs = self._obs(data, info)
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        action = jp.clip(action, -1, 1)
        ctrl = jp.clip(state.data.ctrl + action * self._config.action_scale, self._lo, self._hi)
        data = mjx_env.step(self._mjx_model, state.data, ctrl, self.n_substeps)
        info = dict(state.info)
        g = self._geometry(data, info)
        tol = self._config.touch_tol
        touch = (g["tip_s"] < tol).astype(float)
        thumb_and_finger = touch[0] * jp.maximum(touch[1], touch[2])
        upright = g["tilt"] < 0.015                      # 1 - cos(10 deg)
        lift_task = self._config.task == "lift"
        lifted = g["mug_pos"][2] - info["mug_start"][2]
        still = g["moved"] < (0.08 if lift_task else 0.03)
        if lift_task:   # success also needs the mug held up in the pinch
            thumb_and_finger = thumb_and_finger * (lifted > self._config.lift_height)
        good = thumb_and_finger * upright * still
        hold = jp.where(good > 0, info["hold"] + 1, 0.0)
        success = (hold >= self._config.hold_steps).astype(float)
        fell = (g["tilt"] > 0.3) | (g["mug_pos"][2] < TABLE_TOP - 0.05)
        raw = {
            "reach": 1 - jp.tanh(6 * jp.maximum(g["palm_d"] - 0.07, 0)),
            "tips": jp.mean(1 - jp.tanh(25 * g["tip_s"])) * (1 - jp.tanh(6 * jp.maximum(g["palm_d"] - 0.07, 0))),
            "touch": thumb_and_finger * upright * still + 0.25 * jp.sum(touch),
            # dense thumb + finger term: without it the policy settled for index/middle touches only (v1, 40M steps)
            # v3: wider kernels; at 65M steps the thumb touched all the time but index/middle never came close
            "pinch": (1 - jp.tanh(10 * g["tip_s"][0])) * (1 - jp.tanh(10 * jp.minimum(g["tip_s"][1], g["tip_s"][2]))),
            "fingers": 1 - jp.tanh(10 * jp.minimum(g["tip_s"][1], g["tip_s"][2])),
            "lift": (jp.clip(lifted, 0, 0.08) / 0.08) * (1 - jp.tanh(10 * g["tip_s"][0])) if lift_task else jp.zeros(()),
            "success": success,
            "mug_moved": jp.minimum(g["moved"], 0.2) * 10,
            "mug_tilt": jp.minimum(g["tilt"], 0.3) * 10,
            "palm_on_mug": (g["palm_s"] < 0.005).astype(float),
            "action_rate": jp.sum(jp.square(action - info["last_act"])),
            "fell": fell.astype(float),
        }
        sc = self._config.reward_scales
        reward = sum(raw[k] * sc[k] for k in raw) * self.dt
        done = (fell | jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()).astype(float)
        info.update(hold=hold, last_act=action, succeeded=jp.maximum(info["succeeded"], success))
        metrics = dict(state.metrics)
        metrics.update(raw)
        metrics.update(hold=hold, n_touch=jp.sum(touch), thumb_touch=touch[0], finger_dist=jp.minimum(g["tip_s"][1], g["tip_s"][2]), success_rate=info["succeeded"])
        obs = self._obs(data, info)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    # ---- helpers
    def _geometry(self, data, info):
        mug_pos = data.xpos[self._mug_body]
        R = data.xmat[self._mug_body]
        axis = R[:, 2]

        def surface(p):
            v = p - mug_pos
            h = jp.dot(v, axis)
            radial = jp.linalg.norm(v - h * axis)
            side = jp.abs(radial - MUG_R)
            over = jp.maximum(jp.abs(h) - MUG_HALF_H, 0)
            return jp.sqrt(side ** 2 + over ** 2)

        tips = data.site_xpos[self._tips]
        palm = data.site_xpos[self._palm]
        return {
            "mug_pos": mug_pos, "axis": axis,
            "tip_s": jax.vmap(surface)(tips),
            "palm_s": surface(palm),
            "palm_d": jp.linalg.norm(palm - mug_pos),
            "tilt": 1 - axis[2],
            "moved": jp.linalg.norm(mug_pos[:2] - info["mug_start"][:2]),
            "tips": tips, "palm": palm,
        }

    def _obs(self, data, info):
        g = self._geometry(data, info)
        return jp.concatenate([
            data.qpos[self._qadr], 0.1 * data.qvel[self._vadr], data.ctrl, info["last_act"],
            g["mug_pos"], g["mug_pos"] - g["palm"], (g["mug_pos"][None] - g["tips"]).ravel(),
            g["axis"], g["tip_s"], jp.array([g["palm_s"], info["hold"] / self._config.hold_steps]),
        ])


def ppo_params(num_envs: int = 2048):
    """Brax PPO settings (manipulation-style: short unrolls, many minibatches)."""
    return dict(
        episode_length=250, normalize_observations=True, action_repeat=1, reward_scaling=1.0,
        unroll_length=10, num_minibatches=32, num_updates_per_batch=8, discounting=0.97,
        learning_rate=1e-3, entropy_cost=1e-2, num_envs=num_envs, batch_size=512, max_grad_norm=1.0,
        num_evals=4, num_eval_envs=256, num_resets_per_eval=1,
    ), dict(policy_hidden_layer_sizes=(256, 256, 128), value_hidden_layer_sizes=(256, 256, 256, 256))
