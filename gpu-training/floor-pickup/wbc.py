"""Whole-body kinematics and low-level control for the G1 + Wuji hands.

* `WholeBodyIK`: weighted damped-least-squares IK over the floating base + 29 body joints.
  Tasks: both feet fixed (6D), centre of mass over the support polygon, pelvis height, torso
  upright, hand palm poses (6D), posture prior. Joint limits by clamping.
* `Robot`: joint/actuator bookkeeping, gravity-compensated position control
  (ctrl = q_ref + tau_bias / kp), and touch readings per finger.
* `HandSynergy`: human-like finger postures from one closure value per finger, with
  touch-driven closing (stop each finger at fingertip contact, then squeeze) and slip response.

Concepts used: damped least squares / weighted task-space IK (Nakamura, Wampler); centre-of-mass
balance task for quasi-static humanoid motion; gravity feed-forward on PD servos; postural hand
synergies (Santello et al.); reflexive grasp closure from fingertip touch, slip-triggered squeeze;
grip-force regulation with a slip reflex (Johansson and Westling).
"""

from __future__ import annotations

import mujoco
import numpy as np

import g1_wuji as gw


def rot_err(R, Rd):
    """Small-angle rotation error (world frame) taking R to Rd."""
    return 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 1], Rd[:, 1]) + np.cross(R[:, 2], Rd[:, 2]))


def hand_rot(side, finger_dir, palm_normal):
    """Rotation of the Wuji wrist body for a desired finger direction and palm normal (world)."""
    f = np.asarray(finger_dir, float)
    f /= np.linalg.norm(f)
    n = np.asarray(palm_normal, float)
    n = n - f * (n @ f)
    n /= np.linalg.norm(n)
    z = -f
    y = n if side == "right" else -n
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


# palm centre in the Wuji wrist body frame (between the knuckles, on the palm surface)
PALM_OFS = {"right": np.array([0.004, 0.022, -0.072]), "left": np.array([0.004, -0.022, -0.072])}


class Robot:
    def __init__(self, model):
        self.m = model
        m = model
        self.body_jid = [m.joint(j).id for j in gw.BODY_JOINTS]
        self.body_qadr = np.array([m.jnt_qposadr[j] for j in self.body_jid])
        self.body_dadr = np.array([m.jnt_dofadr[j] for j in self.body_jid])
        self.body_act = np.array([m.actuator(j).id for j in gw.BODY_JOINTS])
        import os
        leg_gain = float(os.environ.get("LEG_KP_SCALE", "3.0"))
        for i, a in enumerate(self.body_act):     # stiffer leg/waist servos (stance), arms stay at 500
            if "hip" in gw.BODY_JOINTS[i] or "knee" in gw.BODY_JOINTS[i] or "ankle" in gw.BODY_JOINTS[i] or "waist" in gw.BODY_JOINTS[i]:
                m.actuator_gainprm[a, 0] *= leg_gain
                m.actuator_biasprm[a, 1] *= leg_gain
                m.actuator_biasprm[a, 2] *= np.sqrt(leg_gain)
        self.kp = m.actuator_gainprm[self.body_act, 0].copy()
        self.cfac = 0.0
        self.lo = m.jnt_range[self.body_jid, 0].copy()
        # planned ankle bend stays this far from the hard stop, so the balance controller keeps room to act
        margin = float(os.environ.get("ANKLE_MARGIN", "0.08"))
        for i, n in enumerate(gw.BODY_JOINTS):
            if "ankle_pitch" in n:
                self.lo[i] += margin
        self.hi = m.jnt_range[self.body_jid, 1].copy()
        self.hand_act, self.hand_qadr, self.hand_names = {}, {}, {}
        for s, p in (("right", "r_"), ("left", "l_")):
            acts = [i for i in range(m.nu) if m.actuator(i).name.startswith(p) and m.actuator(i).name[2:4].isupper()]
            self.hand_act[s] = np.array(acts)
            jn = [m.joint(m.actuator_trnid[a, 0]).name for a in acts]
            self.hand_names[s] = jn
            self.hand_qadr[s] = np.array([m.jnt_qposadr[m.joint(j).id] for j in jn])
        self.touch_adr = {}
        for s in ("right", "left"):
            self.touch_adr[s] = np.array([m.sensor_adr[m.sensor(f"{s[0]}_{f}_touch").id] for f in gw.FINGERS])
        self.thumb_mid_adr = {s: m.sensor_adr[m.sensor(f"{s[0]}_thumb_mid_touch").id] for s in ("right", "left")}
        self.wrist_bid = {s: m.body(f"{s[0]}_wrist").id for s in ("right", "left")}
        self.pelvis = m.body("pelvis").id
        self.torso = m.body("torso_link").id
        self.foot_bid = {s: m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")}

    def touch(self, d, side):
        """Fingertip normal forces [thumb, index, middle, ring, little]; the thumb reads tip + middle pad."""
        t = d.sensordata[self.touch_adr[side]].copy()
        t[0] += d.sensordata[self.thumb_mid_adr[side]]
        return t

    def set_body_ctrl(self, d, q_ref, ff=True):
        # static feed-forward: bias forces minus the measured constraint (contact) forces, so the
        # leg joints carry the body weight the feet push against (plain bias would treat legs as free)
        tau = (d.qfrc_bias[self.body_dadr] - self.cfac * d.qfrc_constraint[self.body_dadr]) if ff else 0.0
        d.ctrl[self.body_act] = q_ref + tau / self.kp

    def palm(self, d, side):
        b = self.wrist_bid[side]
        R = d.xmat[b].reshape(3, 3)
        return d.xpos[b] + R @ PALM_OFS[side], R


class WholeBodyIK:
    """Kinematic solver on its own MjData copy."""

    def __init__(self, model, robot: Robot):
        self.m = model
        self.r = robot
        self.d = mujoco.MjData(model)
        nv = model.nv
        self.vidx = np.r_[0:6, robot.body_dadr]          # optimised dofs
        self.nv = nv
        self.jp = np.zeros((3, nv))
        self.jr = np.zeros((3, nv))
        self.q_nom = None
        self.post_w = np.ones(len(robot.body_jid)) * 0.02
        names = gw.BODY_JOINTS
        for i, n in enumerate(names):
            if "waist" in n:
                self.post_w[i] = 0.6 if ("roll" in n or "yaw" in n) else 0.15
            if "hip_roll" in n or "hip_yaw" in n or "ankle_roll" in n:
                self.post_w[i] = 0.3
            if "shoulder_roll" in n or "shoulder_yaw" in n:
                self.post_w[i] = 0.05

    def set_state(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def _jac_body(self, bid, point):
        mujoco.mj_jac(self.m, self.d, self.jp, self.jr, point, bid)
        return self.jp[:, self.vidx].copy(), self.jr[:, self.vidx].copy()

    def solve(self, targets, iters=25, damping=1e-3):
        """targets: dict with keys
             feet: {side: (pos, R)}            fixed feet
             com_xy: (x, y)                    centre of mass target
             pelvis_z: float or None
             torso_R: (R, w)                   torso orientation target + weight (optional)
             hands: {side: (pos, R, wpos, wrot)}  palm-centre targets
             avoid: [(body_a, body_b, dmin, w)]   keep two body origins at least dmin apart (soft)
             q_nom: posture prior for the body joints
        Returns qpos (and leaves it in self.d)."""
        m, d, r = self.m, self.d, self.r
        q_nom = targets.get("q_nom")
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, errs, ws = [], [], []
            for side, (p, R) in targets["feet"].items():
                b = r.foot_bid[side]
                Jp, Jr = self._jac_body(b, d.xpos[b])
                rows += [Jp, Jr]
                errs += [p - d.xpos[b], rot_err(d.xmat[b].reshape(3, 3), R)]
                ws += [200.0, 200.0]
            if "com_xy" in targets:
                jc = np.zeros((3, self.nv))
                mujoco.mj_jacSubtreeCom(m, d, jc, 1)
                rows.append(jc[:2, self.vidx])
                errs.append(np.asarray(targets["com_xy"]) - d.subtree_com[1, :2])
                ws.append(targets.get("com_w", 60.0))
            if targets.get("pelvis_z") is not None:
                b = r.pelvis
                Jp, _ = self._jac_body(b, d.xpos[b])
                rows.append(Jp[2:3])
                errs.append(np.array([targets["pelvis_z"] - d.xpos[b, 2]]))
                ws.append(targets.get("pelvis_w", 20.0))
            if "torso_R" in targets:
                Rt, w = targets["torso_R"]
                b = r.torso
                _, Jr = self._jac_body(b, d.xpos[b])
                rows.append(Jr)
                errs.append(rot_err(d.xmat[b].reshape(3, 3), Rt))
                ws.append(w)
            for ba, bb, dmin, w in targets.get("avoid", ()):
                # keep two body points apart (soft one-sided task: only active when closer than dmin),
                # e.g. the upper arm / elbow / wrist away from the knee in a deep squat
                pa, pb = d.xpos[ba], d.xpos[bb]
                dv = pa - pb
                dist = float(np.linalg.norm(dv))
                if dist >= dmin or dist < 1e-6:
                    continue
                nrm = dv / dist
                Ja, _ = self._jac_body(ba, pa)
                Jb, _ = self._jac_body(bb, pb)
                rows.append((nrm @ (Ja - Jb))[None, :])
                errs.append(np.array([dmin - dist]))
                ws.append(w)
            for side, (p, R, wp, wr) in targets.get("hands", {}).items():
                b = r.wrist_bid[side]
                Rb = d.xmat[b].reshape(3, 3)
                pc = d.xpos[b] + Rb @ PALM_OFS[side]
                Jp, Jr = self._jac_body(b, pc)
                rows += [Jp, Jr]
                errs += [p - pc, rot_err(Rb, R)]
                ws += [wp, wr]
            n = len(self.vidx)
            H = damping * np.eye(n)
            g = np.zeros(n)
            for J, e, w in zip(rows, errs, ws):
                H += w * J.T @ J
                g += w * J.T @ e
            if q_nom is not None:
                qb = d.qpos[r.body_qadr]
                W = np.zeros(n)
                W[6:] = self.post_w
                H += np.diag(W)
                g[6:] += self.post_w * (q_nom - qb)
            dq = np.linalg.solve(H, g)
            step = np.linalg.norm(dq)
            if step > 0.2:
                dq *= 0.2 / step
            full = np.zeros(self.nv)
            full[self.vidx] = dq
            mujoco.mj_integratePos(m, d.qpos, full, 1.0)
            d.qpos[r.body_qadr] = np.clip(d.qpos[r.body_qadr], r.lo + 0.02, r.hi - 0.02)
            if step < 1e-5:
                break
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        return d.qpos.copy()

    def hand_error(self, side, p, R):
        b = self.r.wrist_bid[side]
        Rb = self.d.xmat[b].reshape(3, 3)
        pc = self.d.xpos[b] + Rb @ PALM_OFS[side]
        return np.linalg.norm(p - pc), np.degrees(np.linalg.norm(rot_err(Rb, R)) * 2)


# ---------------------------------------------------------------------------------------------
# hand synergy + touch closing
# ---------------------------------------------------------------------------------------------
# joint order per finger in Wuji: [mcp_flex, mcp_abd, pip, dip]; thumb: [cmc_flex, cmc_abd, mcp, ip]
OPEN = {"thumb": [-0.2, -1.2, 0.0, 0.1], "finger": [0.05, 0.0, 0.05, 0.05]}
CLOSED = {"thumb": [1.04, -1.45, 0.59, 0.26], "finger": [1.10, 0.0, 1.35, 0.85]}
# Opposed top grasp for a mug (8 cm across): four fingertips fan round the far wall, the thumb tip presses the near
# wall at the same depth. Solved with the hand model so that each distal pad meets the wall about 4 cm below the top.
# (open posture = wide enough to come down over the mug, closed posture = pads about 2 cm inside the wall)
OPPOSED = {"thumb": ([1.20, -1.46, -0.35, 0.00], [1.05, -1.42, 0.95, 0.60]),
           "index_finger": ([0.75, -0.32, 0.00, 0.20], [1.25, -0.15, 0.75, 0.85]),
           "middle_finger": ([0.70, -0.08, 0.00, 0.20], [1.20, -0.03, 0.75, 0.90]),
           "ring_finger": ([0.75, 0.32, 0.00, 0.20], [1.20, 0.20, 0.75, 0.90]),
           "pinky": ([0.85, 0.40, 0.00, 0.20], [1.25, 0.15, 0.75, 0.85])}
SPREAD = {"index_finger": 0.10, "middle_finger": 0.0, "ring_finger": -0.08, "pinky": -0.16}


class HandSynergy:
    def __init__(self, robot: Robot, side, thumb_open=None, thumb_closed=None, finger_closed=None,
                 touch_on=0.4, squeeze=0.30, rate=1.2):
        self.r, self.side = robot, side
        self.c = np.zeros(5)                 # closure per finger 0..1
        self.contact = np.zeros(5, bool)
        self.extra = np.zeros(5)             # squeeze past first contact
        self.thumb_open = np.array(thumb_open or OPEN["thumb"])
        self.thumb_closed = np.array(thumb_closed or CLOSED["thumb"])
        self.finger_closed = np.array(finger_closed or CLOSED["finger"])
        self.touch_on, self.squeeze, self.rate = touch_on, squeeze, rate
        self.mode = "open"
        self.opposed = False          # use the OPPOSED mug postures instead of the default synergy
        self.blend = 0.0              # smooth change between the two (0 = default, 1 = opposed)
        self.slip_events = 0          # slip onsets (one per event, 0.3 s refractory)
        self.slip_ticks = 0           # control ticks spent in a slip state
        import os
        # grip-force regulation (Johansson-style): after contact every finger servoes its fingertip normal
        # force to a target; the target rises on slip (reflex) and relaxes slowly back to the base level.
        self.force_ctrl = os.environ.get("GRIP_CTRL", "1") == "1"
        self.legacy_reflex = False
        self.f_base = 5.0             # N per finger (index..little), base grip level
        self.f_target = self.f_base
        self.f_max = 12.0
        self._t_slip = -9.0
        self._t = 0.0
        self._fsum_prev = None

    def joint_targets(self):
        out = []
        sgn = 1.0
        for i, f in enumerate(gw.FINGERS):
            c = np.clip(self.c[i] + self.extra[i], 0, 1.25)
            if f == "thumb":
                q = self.thumb_open + c * (self.thumb_closed - self.thumb_open)
            else:
                q = np.array(OPEN["finger"]) + c * (self.finger_closed - np.array(OPEN["finger"]))
                q[1] = SPREAD[f] * (1 - 0.6 * min(c, 1)) * sgn
            if self.blend > 0:
                a, b = (np.array(v) for v in OPPOSED[f])
                q = (1 - self.blend) * q + self.blend * (a + c * (b - a))
            out.append(q)
        return np.concatenate(out)

    def step(self, d, dt, obj_slip_speed=0.0):
        t = self.r.touch(d, self.side)
        self.blend = float(np.clip(self.blend + (1.2 if self.opposed else -1.2) * dt, 0, 1))
        if self.mode == "open":
            self.c = np.maximum(self.c - 2 * dt, 0)
            self.extra[:] = 0
            self.contact[:] = False
            self.f_target = self.f_base
            self._fsum_prev = None
            self._t_slip = -9.0
        elif self.mode == "close" and self.legacy_reflex:
            # original P1W closing + reflex (kept for the floor rim grasp): every tick with object motion in the
            # hand squeezes all fingers a little more, capped at squeeze + 0.25
            for i in range(5):
                if t[i] > self.touch_on:
                    self.contact[i] = True
                if not self.contact[i]:
                    self.c[i] = min(self.c[i] + self.rate * dt, 1.0)
                else:
                    self.extra[i] = min(self.extra[i] + 0.8 * dt, self.squeeze)
            if obj_slip_speed > 0.03:
                self.extra = np.minimum(self.extra + 0.05, self.squeeze + 0.25)
                self.slip_events += 1
        elif self.mode == "close":
            self._t += dt
            for i in range(5):
                if t[i] > self.touch_on:
                    self.contact[i] = True
                if not self.contact[i]:
                    self.c[i] = min(self.c[i] + self.rate * dt, 1.0)
                elif not self.force_ctrl or i == 0 or self.extra[i] < self.squeeze * 0.9:
                    if self.extra[i] < self.squeeze:      # ramp up to the squeeze; never undo a reflex / load raise
                        self.extra[i] = min(self.extra[i] + 0.8 * dt, self.squeeze)
                else:   # force servo on the fingertip normal force (thumb keeps its fixed squeeze)
                    e = (self.f_target - t[i]) / self.f_target
                    self.extra[i] = float(np.clip(self.extra[i] + 0.6 * dt * np.clip(e, -1, 1),
                                                  0.9 * self.squeeze, self.squeeze + 0.35))
            # slip detection: object sliding in the hand (relative motion, filtered) or a sudden drop of the
            # total fingertip force (tactile cue); reflex = raise the grip target and squeeze at once
            fsum = float(t[self.contact].sum()) if self.contact.any() else 0.0
            drop = self._fsum_prev is not None and self._fsum_prev > 4.0 and fsum < 0.6 * self._fsum_prev
            self._fsum_prev = 0.9 * self._fsum_prev + 0.1 * fsum if self._fsum_prev is not None else fsum
            if (obj_slip_speed > 0.03 or drop) and self.contact.any():
                self.slip_ticks += 1
                if self._t - self._t_slip > 0.3:
                    self.slip_events += 1
                    self.f_target = min(self.f_target * 1.4, self.f_max)
                    self.extra[self.contact] = np.minimum(self.extra[self.contact] + 0.08, self.squeeze + 0.35)
                self._t_slip = self._t
            elif self._t - self._t_slip > 1.0:       # relax slowly towards the base grip
                self.f_target = max(self.f_base, self.f_target - 0.5 * dt)
        elif self.mode == "relax":           # let go gently: release the squeeze first, keep the wrap
            self.extra = np.maximum(self.extra - 1.5 * dt, 0)
        elif self.mode == "preshape":
            self.c = np.minimum(self.c + dt, 0.0 if self.opposed else 0.25)
        q = self.joint_targets()
        d.ctrl[self.r.hand_act[self.side]] = q
        return t
