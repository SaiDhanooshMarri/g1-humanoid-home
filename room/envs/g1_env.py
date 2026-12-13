"""Gymnasium environments for the Unitree G1 (with hands) in the project room.

Two tasks share one observation/action layout:

* ``G1StandUpEnv`` - start lying on the floor, learn to stand up.
* ``G1WalkEnv``    - start standing, learn to walk forward (+x).

The room is a bare shell (floor, light, four walls) so furniture cannot trip the
robot. The G1 model ships 43 position (PD) actuators and a ``stand`` keyframe, so
the action is simply 43 normalised joint targets.

Observation (96):
    base height (1) + projected gravity (3) + base linear velocity (3) +
    base angular velocity (3) + joint position - stand (43) + joint velocity (43)

Action (43): joint targets in [-1, 1], mapped to each actuator's control range.
"""

from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from g1_scene import G1_XML, _add_floor_and_light  # noqa: E402
from scene import _add_walls  # noqa: E402

STAND_HEIGHT = 0.79
FALL_PELVIS_Z = 0.45
FALL_TILT_DEG = 60.0
STANDUP_MAX_STEPS = 400
WALK_MAX_STEPS = 500
FRAME_SKIP = 10
SUCCESS_HOLD_STEPS = 10


def _build_shell():
    """Compile the G1 in a bare room (floor + light + walls, no furniture)."""
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    _add_floor_and_light(spec)
    _add_walls(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data


class _G1Base(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, frame_skip: int = FRAME_SKIP, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.frame_skip = int(frame_skip)

        self.model, self.data = _build_shell()

        self._free_jnt = next(
            j for j in range(self.model.njnt)
            if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        )
        self._base_qadr = int(self.model.jnt_qposadr[self._free_jnt])
        self._base_dadr = int(self.model.jnt_dofadr[self._free_jnt])

        self._act_joints = np.array(
            [self.model.actuator_trnid[a, 0] for a in range(self.model.nu)], dtype=int
        )
        self._qadr = self.model.jnt_qposadr[self._act_joints]
        self._dadr = self.model.jnt_dofadr[self._act_joints]

        key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "stand")
        self._stand_qpos = np.array(self.model.key_qpos[key], dtype=float, copy=True)

        lo = self.model.actuator_ctrlrange[:, 0]
        hi = self.model.actuator_ctrlrange[:, 1]
        self._ctrl_mid = (lo + hi) / 2.0
        self._ctrl_half = (hi - lo) / 2.0

        self._pelvis = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._torso = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._key_stand = key

        self._step = 0
        self._prev_action = np.zeros(self.model.nu, dtype=np.float32)
        self._z0 = STAND_HEIGHT
        self._upright_count = 0
        self._rng = np.random.default_rng()

        n = self.model.nu
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (3 + 3 + 3 + n + n + 1,), dtype=np.float32
        )

    # ------------------------------------------------------------------ helpers
    def _base_quat(self):
        return self.data.qpos[self._base_qadr + 3:self._base_qadr + 7]

    def _projected_gravity(self):
        mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, self._base_quat())
        return -mat[[6, 7, 8]]

    def _torso_up_z(self):
        return float(self.data.xmat[self._torso, 8])

    def _pelvis_z(self):
        return float(self.data.xpos[self._pelvis, 2])

    def _joint_targets(self):
        return self.data.qpos[self._qadr] - self._stand_qpos[self._qadr]

    def _joint_vel(self):
        return self.data.qvel[self._dadr]

    def _obs(self):
        grav = self._projected_gravity()
        lin = self.data.qvel[self._base_dadr:self._base_dadr + 3]
        ang = self.data.qvel[self._base_dadr + 3:self._base_dadr + 6]
        obs = np.concatenate([
            [self.data.qpos[self._base_qadr + 2]],
            grav,
            lin,
            ang,
            self._joint_targets(),
            self._joint_vel(),
        ])
        return obs.astype(np.float32)

    def _apply_action(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[:] = self._ctrl_mid + action * self._ctrl_half
        return action

    def _advance(self):
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

    def _noise(self, scale):
        return self._rng.uniform(-scale, scale, size=self.model.nu)

    # ------------------------------------------------------------------ base API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step = 0
        self._upright_count = 0
        self._prev_action[:] = 0.0
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._key_stand)
        self._init_state()
        mujoco.mj_forward(self.model, self.data)
        self._z0 = self._pelvis_z()
        return self._obs(), {}

    def step(self, action):
        act = self._apply_action(action)
        self._advance()
        self._step += 1

        reward, terminated, info = self._task_reward(act)
        truncated = self._step >= self._max_steps()
        info = {"task": self.task, "pelvis_z": self._pelvis_z(),
                "up_z": self._torso_up_z(), **info}
        self._prev_action = act.astype(np.float32)
        return self._obs(), float(reward), bool(terminated), bool(truncated), info

    # -------------------------------------------------------------- task hooks
    def _init_state(self):
        raise NotImplementedError

    def _max_steps(self):
        raise NotImplementedError

    def _task_reward(self, action):
        raise NotImplementedError

    def _upright_countdown(self, z_ok, up_ok):
        if z_ok and up_ok:
            self._upright_count += 1
        else:
            self._upright_count = 0
        return self._upright_count


class G1StandUpEnv(_G1Base):
    task = "standup"

    def _init_state(self):
        q = self.data.qpos
        q[self._base_qadr + 2] = 0.28
        ang = np.radians(85.0) / 2.0
        q[self._base_qadr + 3:self._base_qadr + 7] = [np.cos(ang), np.sin(ang), 0.0, 0.0]
        q[self._qadr] = self._stand_qpos[self._qadr] + self._noise(0.05)
        self.data.qvel[:] = 0.0
        self.data.qvel[self._dadr] = self._noise(0.1)

    def _max_steps(self):
        return STANDUP_MAX_STEPS

    def _task_reward(self, action):
        z = self._pelvis_z()
        up = self._torso_up_z()

        span = max(STAND_HEIGHT - self._z0, 1e-6)
        height_progress = float(np.clip((z - self._z0) / span, 0.0, 1.0))
        energy = float(np.sum(self._joint_vel() ** 2))

        reward = 2.0 * height_progress + 1.0 * up + 0.5 - 0.001 * energy

        self._upright_countdown(z > 0.70, up > 0.90)
        success = self._upright_count >= SUCCESS_HOLD_STEPS
        if success:
            reward += 50.0
        return reward, success, {"height_progress": height_progress, "success": success}


class G1WalkEnv(_G1Base):
    task = "walk"

    def _init_state(self):
        self.data.qvel[:] = 0.0
        self.data.qpos[self._qadr] += self._noise(0.02)
        self.data.qvel[self._dadr] = self._noise(0.05)

    def _max_steps(self):
        return WALK_MAX_STEPS

    def _task_reward(self, action):
        z = self._pelvis_z()
        up = self._torso_up_z()
        vx = float(np.clip(self.data.qvel[self._base_dadr], -0.5, 1.5))
        vy = float(self.data.qvel[self._base_dadr + 1])
        energy = float(np.sum(self._joint_vel() ** 2))
        smooth = float(np.sum((action - self._prev_action) ** 2))

        reward = (
            3.0 * vx
            + 1.0 * up
            + 0.5
            - 2.0 * (z - STAND_HEIGHT) ** 2
            - 0.5 * abs(vy)
            - 0.01 * smooth
            - 0.001 * energy
        )

        tilt_ok = up >= np.cos(np.radians(FALL_TILT_DEG))
        fallen = z < FALL_PELVIS_Z or not tilt_ok
        if fallen:
            reward -= 10.0
        return reward, fallen, {"vx": vx, "vy": vy, "fallen": fallen}


# --------------------------------------------------------------------------- #
# Task 1: balance under pushes (added 2026-12-12)
# --------------------------------------------------------------------------- #
BALANCE_MAX_STEPS = 1000          # 20 s at 50 Hz
PUSH_EVERY = (2.0, 4.0)           # seconds between pushes
PUSH_FORCE = (50.0, 150.0)        # newtons, horizontal, on the torso
PUSH_DURATION = 0.1               # seconds
RESIDUAL_SCALE = 0.25             # action 1.0 = 25 % of the actuator half-range away from "stand"


class G1BalanceEnv(_G1Base):
    """Stand still while random shoves hit the torso.

    Action is a *residual* around the stand pose (so a zero action already stands),
    which makes learning far faster than absolute joint targets.
    Observation = the shared 96 values + time since the last push (1) = 97.
    """

    task = "balance"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        n = self.model.nu
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (3 + 3 + 3 + n + n + 1 + 1,), dtype=np.float32)
        self._stand_ctrl = np.clip(self._stand_qpos[self._qadr], self.model.actuator_ctrlrange[:, 0],
                                   self.model.actuator_ctrlrange[:, 1])
        self._dt = self.model.opt.timestep * self.frame_skip

    def _apply_action(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[:] = self._stand_ctrl + RESIDUAL_SCALE * action * self._ctrl_half
        return action

    def _init_state(self):
        self.data.qvel[:] = 0.0
        self.data.qpos[self._qadr] += self._noise(0.02)
        self._next_push = self._rng.uniform(*PUSH_EVERY)
        self._push_end = -1.0
        self._last_push = 0.0
        self._pushes = 0
        self.data.xfrc_applied[:] = 0.0

    def _advance(self):
        t = self.data.time
        if t >= self._next_push:                      # start a new shove
            ang = self._rng.uniform(0, 2 * np.pi)
            f = self._rng.uniform(*PUSH_FORCE)
            self.data.xfrc_applied[self._torso, :3] = [f * np.cos(ang), f * np.sin(ang), 0.0]
            self._push_end = t + PUSH_DURATION
            self._last_push = t
            self._pushes += 1
            self._next_push = t + self._rng.uniform(*PUSH_EVERY)
        super()._advance()
        if self.data.time >= self._push_end:
            self.data.xfrc_applied[self._torso, :] = 0.0

    def _obs(self):
        since = min(self.data.time - self._last_push, 5.0) if self._pushes else 5.0
        return np.concatenate([super()._obs(), [since]]).astype(np.float32)

    def _max_steps(self):
        return BALANCE_MAX_STEPS

    def _task_reward(self, action):
        z = self._pelvis_z()
        up = self._torso_up_z()
        vel = self.data.qvel[self._base_dadr:self._base_dadr + 3]
        energy = float(np.sum(self._joint_vel() ** 2))
        smooth = float(np.sum((action - self._prev_action) ** 2))
        reward = (1.0 + 1.0 * up - 4.0 * (z - STAND_HEIGHT) ** 2 - 0.2 * float(np.sum(vel[:2] ** 2))
                  - 0.005 * smooth - 0.0005 * energy - 0.01 * float(np.sum(action ** 2)))
        fallen = z < FALL_PELVIS_Z or up < np.cos(np.radians(FALL_TILT_DEG))
        if fallen:
            reward -= 20.0
        return reward, fallen, {"fallen": fallen, "pushes": self._pushes}
