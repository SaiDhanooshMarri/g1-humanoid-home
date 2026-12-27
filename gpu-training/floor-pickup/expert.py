"""Demonstration-guided expert for the G1 + Wuji household tasks (CPU MuJoCo, full physics).

The expert is object-centric: grasps are human-like keyframes defined in the object frame
(palm on the side of the glass/mug, fingers wrapping, thumb opposing), and once an object is held
the motion is planned for the object (e.g. the glass lip over the target glass, tilt angle),
then mapped back to the hand through the grasp transform measured by touch at grasp time.
Every control tick (100 Hz) the whole-body IK turns the task targets into joint references for
the floating-base G1 (feet fixed, centre of mass over the feet); gravity-compensated position
servos track them. The hands close finger by finger until the fingertip touch sensors fire, then
squeeze; a slip reflex squeezes harder when the object moves inside the hand.

Concepts used: keyframe demonstrations in the object frame + min-jerk interpolation (Flash & Hogan);
whole-body IK as a trajectory "expert"; tactile grasp closure and slip reflex (Johansson-style
grip-force control); object-centric motion planning for pouring.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import mujoco
import numpy as np

import home_scene as hs
import wbc

HERE = Path(__file__).resolve().parent
CTRL_DT = 0.01
import os
ROLL_SIGN = float(os.environ.get('ROLL_SIGN', '-1'))
HAND_BIAS = os.environ.get('HAND_BIAS', '0') == '1'
BALANCE_GAIN = float(os.environ.get('BALANCE_GAIN', '2.0'))
VISION_NOISE = float(os.environ.get('VISION_NOISE', '0.002'))


def min_jerk(s):
    s = np.clip(s, 0, 1)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def slerp_R(R0, R1, s):
    q0, q1 = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q0, R0.flatten())
    mujoco.mju_mat2Quat(q1, R1.flatten())
    if q0 @ q1 < 0:
        q1 = -q1
    dq = np.zeros(3)
    mujoco.mju_subQuat(dq, q1, q0)          # q1 = q0 * exp(dq)
    q = q0.copy()
    mujoco.mju_quatIntegrate(q, dq, s)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def rot_axis(axis, ang):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), ang)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


class Episode:
    def __init__(self, task, seed=0, log_video=True, obj_jitter=0.0, policy=None):
        self.task = task
        self.rng = np.random.default_rng(seed)
        self.m, self.d = hs.build(task)
        m, d = self.m, self.d
        self.r = wbc.Robot(m)
        self.ik = wbc.WholeBodyIK(m, self.r)
        self.log_video = log_video
        self.frames = []           # qpos snapshots at 30 fps
        self.touch_log = []        # measured fingertip forces at the same instants (right 5, left 5)
        self.events = []
        self.t_next_frame = 0.0
        self.policy = policy
        self.fell = False
        self.percep = None         # perception.Perception: the controller then never reads simulator object poses
        self.max_joint_speed = float(os.environ.get("MAX_QD", "3.0"))     # rad/s
        self.clamped = 0
        self.sync_base = False
        self.balance_gain, self.balance_d = 0.0, float(os.environ.get("BALANCE_D", "0.4"))   # enabled after settling
        bj = wbc.gw.BODY_JOINTS
        self.ankle_idx = ([bj.index("left_ankle_pitch_joint"), bj.index("right_ankle_pitch_joint")],
                          [bj.index("left_ankle_roll_joint"), bj.index("right_ankle_roll_joint")])
        self.dataset = []          # (obs, action) pairs for imitation
        q = hs.stand_qpos(m)
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        low = min(d.geom_xpos[g, 2] - m.geom_size[g, 0] for g in range(m.ngeom)
                  if m.body(m.geom_bodyid[g]).name.endswith("ankle_roll_link") and m.geom_type[g] == 2)
        d.qpos[2] -= low - 0.0005
        if obj_jitter > 0:
            self._jitter_objects(obj_jitter)
        mujoco.mj_forward(m, d)
        self.q_ref = d.qpos[self.r.body_qadr].copy()
        self.q_stand = self.q_ref.copy()
        self.hands = {s: wbc.HandSynergy(self.r, s) for s in ("right", "left")}
        # settle
        for _ in range(int(0.6 / CTRL_DT)):
            self._physics()
        self.feet = {s: (d.xpos[self.r.foot_bid[s]].copy(), d.xmat[self.r.foot_bid[s]].reshape(3, 3).copy())
                     for s in ("left", "right")}
        self.foot_c = 0.5 * (self.feet["left"][0][:2] + self.feet["right"][0][:2])
        self.ik.set_state(d.qpos)
        self.balance_gain = BALANCE_GAIN
        # commanded task state
        self.cmd = dict(hands={}, pelvis_z=None, com_off=np.array([0.02, 0.0]), torso_w=0.3, lean=0.0)
        self.grasp_T = {}         # side -> (object body id, hand pose in object frame)
        self.obj_cmd = {}         # side -> commanded pose of the held object
        self.grip0 = {}
        self.hand_bias = {}
        self.slip_filter = True   # False = raw per-tick slip speed (original P1W behaviour)
        self.avoid = []           # IK keep-apart pairs (body ids), set by a task (e.g. arm vs knee in a squat)

    # ------------------------------------------------------------------ helpers
    def _jitter_objects(self, s):
        m, d = self.m, self.d
        names = ["glass_src", "glass_dst"] if self.task == "pour" else ["mug"]
        for n in names:
            jid = m.joint(f"{n}_free").id
            a = m.jnt_qposadr[jid]
            dxy = self.rng.uniform(-s, s, 2)
            d.qpos[a:a + 2] += dxy
            if n == "glass_src":
                for k in range(hs.N_WATER):
                    wa = m.jnt_qposadr[m.body(f"water_{k}").jntadr[0]]
                    d.qpos[wa:wa + 2] += dxy
            if n == "mug":
                yaw = self.rng.uniform(-np.pi, np.pi)
                d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def obj(self, name):
        """Object pose as the controller knows it: from perception if there is one, else from the simulator."""
        return self.percep.pose() if self.percep is not None else self.body_pose(name)

    def see(self, name, sigma=None):
        """Head-camera estimate of an object pose: ground truth + Gaussian position noise (default 2 mm),
        a stand-in for a fiducial / depth-based pose estimator."""
        p, R = self.obj(name)
        if self.percep is not None:
            return p, R
        s = VISION_NOISE if sigma is None else sigma
        return p + self.rng.normal(0, s, 3) * (s > 0), R

    def body_pose(self, name):
        b = self.m.body(name).id
        return self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()

    def _physics(self):
        m, d = self.m, self.d
        n = int(round(CTRL_DT / m.opt.timestep))
        for _ in range(n):
            q = self.q_ref
            if self.balance_gain > 0:     # ankle strategy: CoM error / velocity -> ankle pitch & roll offsets
                mujoco.mj_subtreeVel(m, d)
                e = d.subtree_com[1, :2] - self.ik.d.subtree_com[1, :2]
                v = d.subtree_linvel[1, :2]
                q = q.copy()
                q[self.ankle_idx[0]] += self.balance_gain * e[0] + self.balance_d * v[0]
                q[self.ankle_idx[1]] += ROLL_SIGN * (self.balance_gain * e[1] + self.balance_d * v[1])
            self.r.set_body_ctrl(d, q)
            mujoco.mj_step(m, d)
            if self.log_video and d.time >= self.t_next_frame:
                self.frames.append(d.qpos.copy())
                self.touch_log.append(np.r_[self.r.touch(d, "right"), self.r.touch(d, "left")])
                self.t_next_frame += 1 / 30
        if d.xpos[self.r.pelvis, 2] < 0.2 or d.xmat[self.r.torso, 8] < 0.2:
            self.fell = True

    def _targets(self):
        c = self.cmd
        t = dict(feet=self.feet, com_xy=self.foot_c + c["com_off"], q_nom=self.q_stand,
                 torso_R=(rot_axis([0, 1, 0], c["lean"]), c["torso_w"]), pelvis_z=c["pelvis_z"], hands={})
        for s, (p, R) in c["hands"].items():
            t["hands"][s] = (p + self.hand_bias.get(s, 0.0), R, 100.0, 10.0)
        if self.avoid:
            t["avoid"] = self.avoid
        return t

    def tick(self, slip_obj=None):
        """One 100 Hz control step: IK -> body references, hands -> touch closing, physics."""
        if self.sync_base:      # closed loop: IK starts from the measured floating-base pose
            self.ik.d.qpos[:7] = self.d.qpos[:7]
        q_prev = self.ik.d.qpos.copy()
        q = self.ik.solve(self._targets(), iters=12)
        # joint speed limit for the reference (smooth, human-like; also guards against IK jumps)
        dq = q[self.r.body_qadr] - q_prev[self.r.body_qadr]
        lim = self.max_joint_speed * CTRL_DT
        if np.abs(dq).max() > lim:
            a = lim / np.abs(dq).max()
            full = np.zeros(self.m.nv)
            mujoco.mj_differentiatePos(self.m, full, 1.0, q_prev, q)
            q = q_prev.copy()
            mujoco.mj_integratePos(self.m, q, full, a)
            self.ik.set_state(q)
            self.clamped += 1
            self.clamp_j = int(np.argmax(np.abs(dq)))
        self.q_ref = q[self.r.body_qadr]
        # palm position integrator: removes the steady tracking error of the arm servos (sag, contacts)
        for s, (p, R) in self.cmd["hands"].items():
            if not HAND_BIAS or s in self.grasp_T or self.hands[s].contact.any():
                continue
            pm, _ = self.r.palm(self.d, s)
            b = self.hand_bias.get(s, np.zeros(3)) + 0.03 * (p - pm)
            nb = np.linalg.norm(b)
            self.hand_bias[s] = b if nb < 0.05 else b * 0.05 / nb
        for s, h in self.hands.items():
            slip = 0.0
            if s in self.grasp_T and h.mode == "close":
                slip = self.obj_slip_speed(s)
            h.step(self.d, CTRL_DT, slip)
        self._physics()
        if self.percep is not None:
            self.percep.tick()

    def obj_slip_speed(self, side):
        """Speed of the held object relative to the palm (m/s), from the grasp transform."""
        if self.percep is not None:       # not observable; the reflex then works on fingertip force drops alone
            return 0.0
        bid, Tpo, _ = self.grasp_T[side]
        p, R = self.r.palm(self.d, side)
        po = self.d.xpos[bid]
        rel = R.T @ (po - p)
        prev = getattr(self, "_rel_prev", {}).get(side)
        self._rel_prev = getattr(self, "_rel_prev", {})
        self._rel_prev[side] = rel
        if prev is None:
            return 0.0
        v = np.linalg.norm(rel - prev) / CTRL_DT
        if not self.slip_filter:
            return float(v)
        # low-pass (~50 ms) to reject servo jitter
        self._vslip = getattr(self, "_vslip", {})
        self._vslip[side] = 0.8 * self._vslip.get(side, 0.0) + 0.2 * v
        return float(self._vslip[side])

    def hold(self, T):
        for _ in range(int(T / CTRL_DT)):
            self.tick()

    def move(self, T, hands=None, pelvis_z="keep", com_off=None, torso_w=None, carry=None, guard=None,
             torso_late=False, carry_delay=0.0, lean=None):
        """Min-jerk move of the commanded task targets. hands: {side: (p, R) or None (drop task)}.
        carry: {side: (obj_p, obj_R)} -> hand target from the grasp transform.
        torso_late: legs first, the back straightens in the second half (straightening early in a deep squat
        needs more ankle bend than the G1 has: the ankles hit their -0.87 rad stop and the robot tipped back).
        carry_delay: fraction of T before the held object starts to move (the legs lead, the arm follows)."""
        c0 = {s: (p.copy(), R.copy()) for s, (p, R) in self.cmd["hands"].items()}
        goal = dict(c0)
        if hands:
            for s, v in hands.items():
                if v is None:
                    goal.pop(s, None)
                else:
                    goal[s] = v
        obj0 = {}
        if carry:
            for s, (po, Ro) in carry.items():
                goal[s] = self.hand_from_object(s, po, Ro)
                bid = self.grasp_T[s][0]
                obj0[s] = self.obj_cmd.get(s) or (self.percep.pose() if self.percep is not None else
                                                 (self.d.xpos[bid].copy(), self.d.xmat[bid].reshape(3, 3).copy()))
        # start points for new hand tasks = current palm pose
        for s in goal:
            if s not in c0:
                c0[s] = self.r.palm(self.d, s)
        for s in list(c0):
            if s not in goal:
                self.cmd["hands"].pop(s, None)
        pz0 = self.cmd["pelvis_z"] if self.cmd["pelvis_z"] is not None else self.d.xpos[self.r.pelvis, 2]
        pz1 = pz0 if pelvis_z == "keep" else pelvis_z
        co0 = self.cmd["com_off"].copy()
        co1 = co0 if com_off is None else np.asarray(com_off, float)
        tw0 = self.cmd["torso_w"]
        tw1 = tw0 if torso_w is None else torso_w
        ln0 = self.cmd["lean"]
        ln1 = ln0 if lean is None else lean          # forward lean of the back (rad)
        n = max(1, int(T / CTRL_DT))
        for k in range(n):
            s = min_jerk((k + 1) / n)
            for side in goal:
                if side in obj0:      # object-space path, hand target through the measured grip
                    (p0, R0), (p1, R1) = obj0[side], carry[side]
                    so = min_jerk(((k + 1) / n - carry_delay) / (1 - carry_delay))
                    po, Ro = p0 + so * (p1 - p0), slerp_R(R0, R1, so)
                    self.obj_cmd[side] = (po, Ro)
                    self.cmd["hands"][side] = self.hand_from_object(side, po, Ro, measured=True)
                    continue
                p0, R0 = c0[side]
                p1, R1 = goal[side]
                self.cmd["hands"][side] = (p0 + s * (p1 - p0), slerp_R(R0, R1, s))
            self.cmd["pelvis_z"] = None if pz1 is None else pz0 + s * (pz1 - pz0)
            self.cmd["com_off"] = co0 + s * (co1 - co0)
            st = min_jerk(((k + 1) / n - 0.5) / 0.5) if torso_late else s
            self.cmd["torso_w"] = tw0 + st * (tw1 - tw0)
            self.cmd["lean"] = ln0 + st * (ln1 - ln0)
            self.tick()
            if self.fell:
                return False
            if guard is not None and guard():
                self.guard_hit = True
                return True
        return True

    # ------------------------------------------------------------------ grasping
    def grasp(self, side, obj, timeout=2.0, need=3):
        """Close the hand finger by finger until touch; returns True if thumb + >= need-1 fingers touch."""
        h = self.hands[side]
        h.mode = "close"
        t0 = self.d.time
        while self.d.time - t0 < timeout:
            self.tick()
            if h.contact[0] and h.contact.sum() >= need and np.all(h.extra[h.contact] >= h.squeeze * 0.9):
                break
        ok = bool(h.contact[0] and h.contact.sum() >= need)
        bid = self.m.body(obj).id
        p, R = self.r.palm(self.d, side)
        Ro = self.d.xmat[bid].reshape(3, 3)
        Tpo = (Ro.T @ (p - self.d.xpos[bid]), Ro.T @ R)        # palm pose in the object frame
        self.grasp_T[side] = (bid, Tpo, obj)
        self.events.append(dict(t=round(self.d.time, 2), ev=f"grasp_{obj}", ok=ok,
                                touch=np.round(self.r.touch(self.d, side), 2).tolist(),
                                fingers=h.contact.astype(int).tolist()))
        return ok

    def grasp_multi(self, pairs, timeout=2.0, need=3):
        """Close several hands at once (e.g. right on one glass, left on the other)."""
        for side, _ in pairs:
            self.hands[side].mode = "close"
        t0 = self.d.time
        def done(h):
            return h.contact[0] and h.contact.sum() >= need and np.all(h.extra[h.contact] >= h.squeeze * 0.9)
        while self.d.time - t0 < timeout:
            self.tick()
            if all(done(self.hands[s]) for s, _ in pairs):
                break
        out = []
        for side, obj in pairs:
            h = self.hands[side]
            tnow = self.r.touch(self.d, side)
            ok = bool(tnow[0] > 0.3 and (tnow > 0.3).sum() >= need)
            bid = self.m.body(obj).id
            p, R = self.r.palm(self.d, side)
            Ro = self.d.xmat[bid].reshape(3, 3)
            self.grasp_T[side] = (bid, (Ro.T @ (p - self.d.xpos[bid]), Ro.T @ R), obj)
            if self.percep is not None:
                self.grasp_T[side] = (bid, self.percep.on_grasp(), obj)
            self.grip0[side] = self.grasp_T[side][1][0].copy()
            self.events.append(dict(t=round(self.d.time, 2), ev=f"grasp_{side}_{obj}", ok=ok,
                                    touch=np.round(self.r.touch(self.d, side), 2).tolist(),
                                    fingers=h.contact.astype(int).tolist()))
            out.append(ok)
        return out

    def release(self, side, T=0.6, gentle=False):
        if gentle:      # relax the squeeze before the fingers open (a light object is not flicked away)
            self.hands[side].mode = "relax"
            self.hold(0.3)
        self.obj_cmd.pop(side, None)
        getattr(self, "_rel_prev", {}).pop(side, None)
        getattr(self, "_vslip", {}).pop(side, None)
        self.hands[side].mode = "open"
        self.grasp_T.pop(side, None)
        self.hold(T)

    def hand_from_object(self, side, po, Ro, measured=False):
        bid, (pr, Rr), _ = self.grasp_T[side]
        if self.percep is not None:       # grip fixed at the grasp (camera + touch)
            return po + Ro @ pr, Ro @ Rr
        p_now, _ = self.r.palm(self.d, side)
        lost = (np.linalg.norm(self.d.xpos[bid] - p_now) > 0.15
                or not (self.r.touch(self.d, side) > 0.3).any())
        if measured and not lost:      # current grip (palm in the object frame), low-pass filtered; follows slip
            p, R = self.r.palm(self.d, side)
            Rb = self.d.xmat[bid].reshape(3, 3)
            pm, Rm = Rb.T @ (p - self.d.xpos[bid]), Rb.T @ R
            a = 0.05
            pr0 = self.grip0[side]
            pr = (1 - a) * pr + a * pm
            dv = pr - pr0                      # the grip may settle by at most 1.5 cm (no runaway)
            if np.linalg.norm(dv) > 0.015:
                pr = pr0 + dv * 0.015 / np.linalg.norm(dv)
            Rr = slerp_R(Rr, Rm, a)
            self.grasp_T[side] = (bid, (pr, Rr), self.grasp_T[side][2])
        return po + Ro @ pr, Ro @ Rr

    def side_grasp_pose(self, side, center, radius, phi_deg, tilt_deg=0.0, gap=0.012):
        """Palm on the side of an upright cylinder: palm normal to the axis, fingers wrapping, thumb up.
        phi = angle (deg, world) of the palm position around the object axis."""
        a = np.radians(phi_deg)
        n = -np.array([np.cos(a), np.sin(a), 0.0])
        sgn = 1.0 if side == "right" else -1.0
        f = sgn * np.array([-np.sin(a), np.cos(a), 0.0])
        t = np.radians(tilt_deg)
        f = np.cos(t) * f + np.array([0, 0, -np.sin(t)])
        p = np.asarray(center, float) - n * (radius + gap)
        return p, wbc.hand_rot(side, f, n)

    def top_grasp_pose(self, side, top_center, yaw_deg, reach=0.042, above=0.025, pitch_deg=0.0):
        """Palm over an open container, fingers pointing along yaw (world), knuckles over the far rim,
        so the fingers wrap the outside of the far wall and the thumb comes down inside it (rim grasp)."""
        a = np.radians(yaw_deg)
        f = np.array([np.cos(a), np.sin(a), 0.0])
        t = np.radians(pitch_deg)                      # tip the fingers down a little
        f2 = np.cos(t) * f + np.array([0, 0, -np.sin(t)])
        n = np.array([0, 0, -1.0])
        p = np.asarray(top_center, float) + f * reach + np.array([0, 0, above])
        return p, wbc.hand_rot(side, f2, n)

    def save(self, path, extra):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        out = dict(task=self.task, events=self.events, **extra)
        path.write_text(json.dumps(out, indent=1))
        if self.log_video:
            np.save(path.with_suffix(".qpos.npy"), np.array(self.frames, dtype=np.float32))
            np.save(path.with_suffix(".touch.npy"), np.array(self.touch_log, dtype=np.float32))
