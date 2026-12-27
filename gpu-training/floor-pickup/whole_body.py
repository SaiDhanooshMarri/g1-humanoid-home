"""One learned whole-body policy for the floor pick-up: squat, balance, reach, grasp, lift, stand up and place.

At 100 Hz a single network maps what the robot senses to position targets for all 29 body joints, one closure value for
each right-hand finger, the hand pre-shape, and the speed of its own motion clock. While it runs there is no inverse
kinematics, no balance reflex, no gravity feed-forward and no motion script; only the joint servos remain below it.

The scripted controller (task_floor.py) is the teacher. `WBEpisode` lets it run "in the shadow": either side can drive
the robot while the other is recorded, so the teacher labels the states that the network reaches by itself.
Pushes, friction, masses and servo gains are randomised in the same class, for teacher and network alike.

Concepts used: DAgger (Ross, Gordon, Bagnell); disturbance injection into demonstrations (Laskey et al.); a motion phase
as network input (DeepMimic, Peng et al.), here advanced by the network itself; postural hand synergies (Santello et al.).
"""

from __future__ import annotations

import os

if os.name == "posix":
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np

import expert
import g1_wuji as gw
import home_scene as hs
import wbc

DT = 0.01                       # policy step (at 50 Hz even the teacher's own commands make the joints buzz)
N_BODY, N_ACT = 29, 36          # action: 29 body targets (offset from the stance), 5 closures, pre-shape, clock speed
C_MAX, RATE_MAX = 1.25, 3.0
COASTER3 = np.array([0.53, -0.22, 2 * hs.SIDEBOARD_H[2] + 0.024 + hs.MUG_HH])
# motion clock (s): start of each part of the teacher's motion at its usual speed
SEG = dict(squat=(0, 2.2), look=(2.2, 2.9), reach=(2.9, 4.3), close=(4.3, 5.2), test=(5.2, 5.8), slide=(5.8, 6.0),
           lift=(6.0, 6.8), clear=(6.8, 7.0), rise=(7.0, 10.0), over=(10.0, 10.6), carry=(10.6, 12.2), adjust=(12.2, 13.0),
           lower=(13.0, 14.2), settle=(14.2, 14.5), release=(14.5, 15.1), up=(15.1, 15.9), back=(15.9, 16.9),
           stand=(16.9, 19.3), rest=(19.3, 19.9), hold=(19.9, 20.9))
PHI_END = 20.9
SLIP = (0.15, 0.6, 12.0, 45.0)  # slip disturbance: finger friction factor until the mug has slid 12-45 mm (set by the seed), at most 0.6 s
FREQ = np.array([1 / 21.0, 2 / 21.0, 4 / 21.0, 8 / 21.0, 16 / 21.0])


def features(xp, qb, qdb, Rp, gyro, vel, com, pel, palm, Rh, mug, coaster, touch, qh, phi, held):
    """Network input (133). xp = numpy or jax.numpy. qb: joint angles minus stance; com: centre of mass from feet centre."""
    a = 2 * np.pi * FREQ * phi
    return xp.concatenate([
        qb, 0.1 * qdb, Rp[2], 0.3 * gyro, vel, 10 * com, xp.stack([pel[2] - 0.6]) * 4,
        (Rp.T @ (palm - pel)) * 2, (Rp.T @ Rh)[:, 0], (Rp.T @ Rh)[:, 1],
        (Rh.T @ (mug - palm)) * 6, (Rp.T @ (mug - pel)) * 2, (coaster - mug) * 4,
        xp.tanh(touch / 5.0), qh, xp.stack([phi / 10.0 - 1, held]), xp.sin(a), xp.cos(a),
        xp.clip((palm - mug) * 20, -2, 2), xp.clip((coaster - mug)[:2] * 30, -2, 2), xp.clip((mug[2:3] - coaster[2]) * 30, -2, 2)])


N_OBS = 29 + 29 + 3 + 3 + 3 + 2 + 1 + 3 + 6 + 3 + 3 + 3 + 5 + 20 + 2 + 10 + 3 + 2 + 1


def mlp(P, x):
    """Policy network in numpy; P: dict from policy.npz."""
    h = np.clip((x - P["mu"]) / P["sd"], -8, 8)
    n = int(P["layers"])
    for i in range(n):
        h = h @ P[f"w{i}"] + P[f"b{i}"]
        if i < n - 1:
            h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
    a = h * P["a_sd"] + P["a_mu"]
    if "r_scale" in P:                       # second network added by PPO
        h = np.clip((x - P["mu"]) / P["sd"], -8, 8) / 2
        for i in range(3):
            h = h @ P[f"r{i}"] + P[f"c{i}"]
            if i < 2:
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
        a = a + h * P["r_scale"]
    return a


class MugSense:
    """What the policy knows about the mug: camera (or simulator pose + camera-like error) while the hand is empty,
    the hand itself once the thumb and two fingers have felt it for 0.1 s."""

    def __init__(self, ep, mode, rng, percep=None):
        self.ep, self.mode, self.pc = ep, mode, percep
        self.bias = np.array([*rng.normal(0, 0.004, 2), rng.normal(0, 0.001)]) * (mode == "noisy")
        self.grip_err = rng.normal(0, 0.002, 3) * (mode != "camera")
        self.held, self.on, self.off = None, 0, 0
        self.est = np.array([*hs.MUG_FLOOR_XY, hs.MUG_HH])
        self.placed = False

    def update(self):
        ep = self.ep
        t = ep.r.touch(ep.d, "right")
        p, R = ep.r.palm(ep.d, "right")
        grip = t[0] > 0.3 and (t[1:] > 0.3).sum() >= 2
        self.on = self.on + 1 if grip else 0
        self.off = 0 if (t > 0.3).any() else self.off + 1
        if self.held is None and self.on >= 10:
            if self.mode == "camera":
                self.pc.on_grasp()
                x = self.pc.pose()[0]
            else:
                x = ep.body_pose("mug")[0] + self.grip_err
            self.held = R.T @ (x - p)
        elif self.held is not None and self.off >= 10:
            self.held = None
            if self.est[2] < 0.25:
                if self.mode == "camera":
                    self.pc.look_again()
            else:
                self.placed = True
        if self.held is not None:
            self.est = p + R @ self.held
        elif not self.placed:
            self.est = self.pc.pose()[0] if self.mode == "camera" else ep.body_pose("mug")[0] + self.bias
        return self.est


class WBEpisode(expert.Episode):
    """expert.Episode with recording, pushes, random physics, and the option to let a network drive.
    CFG (class attribute, set before construction): seed, mode (mug sensing of the policy), push (N, peak force),
    phys (0..1 strength of the random physics), noise (rad, disturbance on the teacher's targets), policy, beta."""
    CFG: dict = {}

    def __init__(self, *a, **k):
        c = dict(seed=0, mode="noisy", push=0.0, phys=0.0, noise=0.0, policy=None, beta=0.0, drive="teacher", move=0.0, slip=0.0, zoh=0, own_clock=0)
        c.update(self.CFG)
        self.c, self.ready = c, False
        self.rec = dict(obs=[], act=[], phi=[], phi_t=[], ok=[], qpos=[], qvel=[], ctrl=[], mug=[], est=[], held=[])
        super().__init__(*a, **k)
        self.g = np.random.default_rng([c["seed"], 5])
        self._random_physics(c["phys"])
        self.push = self._plan_push(c["push"])
        g2 = np.random.default_rng([c["seed"], 8])
        a = g2.uniform(-np.pi, np.pi)
        self.ev = dict(move=None, slip=None, push=0, moved_mm=0.0, slip_mm=0.0)
        self.ev_dir, self.ev_delay = np.array([np.cos(a), np.sin(a)]), g2.uniform(0.0, 1.5)
        self.ev_mug = self.m.body("mug").id
        self.ev_hand = [i for i in range(self.m.ngeom) if self.m.geom_contype[i] == gw.HAND_CT]
        self.t0 = self.d.time
        self.seg, self.seg_t, self.phi, self.phi_t, self.valid, self.stage = "squat", self.t0, 0.0, 0.0, True, 0
        self.sense = None
        self.k = 0
        self.ou = np.zeros(N_BODY)
        self.student_on = c["drive"] == "policy"
        self.act = None
        self.stats = dict(jerk=[], tau=0.0, slip=0.0, qd=0.0)
        self._q3 = []
        self.ready = True

    # ---------------------------------------------------------------- disturbances
    def _random_physics(self, s):
        m, g = self.m, self.g
        u = g.uniform(-1, 1, 6)
        self.phys_log = np.round(u, 2).tolist()
        if s <= 0:
            return
        b = m.body("mug").id
        f = 1 + s * (0.4 * u[0] if u[0] > 0 else 0.3 * u[0])            # mug 0.7 .. 1.4 x mass
        m.body_mass[b] *= f
        m.body_inertia[b] *= f
        hand = [i for i in range(m.ngeom) if m.geom_contype[i] == gw.HAND_CT]
        m.geom_friction[hand, 0] *= 1 + 0.25 * s * u[1]                 # finger friction 0.9 .. 1.5
        foot = [i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.endswith("ankle_roll_link")]
        m.geom_friction[foot, 0] *= 1 + 0.3 * s * u[2]
        t = m.body("torso_link").id
        m.body_mass[t] += s * (1.0 + 2.0 * u[3])                        # -1 .. +3 kg on the back
        act = self.r.body_act
        k = 1 + 0.06 * s * u[4]
        m.actuator_gainprm[act, 0] *= k
        m.actuator_biasprm[act, 1] *= k
        mujoco.mj_setConst(m, mujoco.MjData(m))

    def _plan_push(self, F):
        """Two pushes on the torso at random times and horizontal directions, 0.15 s each."""
        g = self.g
        out = []
        for lo, hi in ((0.8, 9.0), (9.5, 18.0)):
            t, a, f = g.uniform(lo, hi), g.uniform(-np.pi, np.pi), g.uniform(0.5, 1.0)
            out.append((t, F * f * np.array([np.cos(a), np.sin(a), 0.0])))
        return out if F > 0 else []

    def _apply_push(self):
        f = np.zeros(3)
        t = self.d.time - self.t0
        for tp, v in self.push:
            if tp <= t < tp + 0.15:
                f = v
                self.ev["push"] += 1
        self.d.xfrc_applied[self.r.torso, :3] = f

    def _events(self):
        """Disturbances tied to what happens, not to the clock, so that they hit every controller at the same moment:
        the mug is moved when the hand comes close; the fingers turn slippery while the mug is tugged down in the air."""
        c, ev, d, m, t = self.c, self.ev, self.d, self.m, self.d.time
        x = d.xpos[self.ev_mug]
        if c["move"] > 0:
            if ev["move"] is None:
                p, _ = self.r.palm(d, "right")
                if np.linalg.norm(p[:2] - x[:2]) < 0.09 and p[2] < 0.26 and x[2] < 0.07 and not (self.r.touch(d, "right") > 0.05).any():
                    to = x[:2] + c["move"] * self.ev_dir
                    if not (0.21 < to[0] < 0.36 and -0.34 < to[1] < -0.16):      # stay where the robot can reach
                        to = x[:2] - c["move"] * self.ev_dir
                    to = np.clip(to, [0.21, -0.34], [0.36, -0.16])
                    ev["move"], self.ev_from, self.ev_to = t, x[:2].copy(), to
            elif t < ev["move"] + 0.25:
                a = m.jnt_qposadr[m.joint("mug_free").id]
                v = (self.ev_to - self.ev_from) / 0.25
                d.qpos[a:a + 2] += v * m.opt.timestep
                ev["moved_mm"] += 1000 * float(np.linalg.norm(v)) * m.opt.timestep
        if c["slip"] > 0:
            if ev["slip"] is None:
                if x[2] > hs.MUG_HH + 0.10 and (self.r.touch(d, "right") > 0.3).any():
                    ev["slip"] = t + self.ev_delay
                    self.ev_len = np.random.default_rng([c["seed"], 77]).uniform(*SLIP[2:])
                    self.ev_fr = m.geom_friction[self.ev_hand, 0].copy()
            elif ev["slip"] <= t < ev["slip"] + SLIP[1] and ev["slip_mm"] < self.ev_len:
                p, R = self.r.palm(d, "right")
                rel = R.T @ (x - p)
                if not ev.get("on"):
                    ev["on"], self.ev_rel = True, rel
                    m.geom_friction[self.ev_hand, 0] = SLIP[0] * self.ev_fr
                d.xfrc_applied[self.ev_mug, 2] = -c["slip"]
                ev["slip_mm"] = max(ev["slip_mm"], 1000 * float(np.linalg.norm(rel - self.ev_rel)))
            elif ev.get("on"):
                ev["on"] = False
                m.geom_friction[self.ev_hand, 0] = self.ev_fr
                d.xfrc_applied[self.ev_mug, 2] = 0

    # ---------------------------------------------------------------- motion clock of the teacher
    def _enter(self, seg):
        if seg != self.seg:
            self.seg, self.seg_t = seg, self.d.time

    def _clock(self):
        lo, hi = SEG[self.seg]
        return lo + min(self.d.time - self.seg_t, hi - lo - 1e-3)

    def move(self, T, **k):
        if not self.ready or self.c["drive"] == "policy":
            return super().move(T, **k)
        s, carry, pz = self.seg, k.get("carry"), k.get("pelvis_z", "keep")
        late = SEG[s][0] >= SEG["rise"][0]
        if self.stage == 0:
            seg, self.stage = "squat", 1
        elif self.stage == 1 and abs(T - 0.1) > 1e-6:
            seg = "look"
        elif self.stage == 1:
            seg = "reach"
        elif self.stage == 2 and carry and s == "close":
            seg = "test"
        elif self.stage == 2 and not carry and not late and pz == "keep":        # retry: back to above the mug
            seg = "reach" if abs(T - 0.1) < 1e-6 else "look"
        elif self.stage == 2 and not carry and not late:                         # gave up without the mug
            seg, self.valid = s, False
        elif carry and pz != "keep":
            seg = "rise"
        elif carry and not late:
            near = abs(T - 0.7) < 1e-6
            seg = "slide" if near else ("clear" if s in ("lift", "clear") else "lift")
        elif carry:
            seg = {0.6: "over", 1.6: "carry", 0.5: "adjust", 1.2: "lower"}.get(round(T, 2), s)
        else:
            seg = {0.8: "up", 1.0: "back", 2.4: "stand", 0.6: "rest"}.get(round(T, 2), s)
        self._enter(seg)
        return super().move(T, **k)

    def grasp_multi(self, *a, **k):
        self.stage = 2
        self._enter("close")
        return super().grasp_multi(*a, **k)

    def release(self, side, **k):
        self._enter("release" if SEG[self.seg][0] >= SEG["rise"][0] else "look")
        return super().release(side, **k)

    def hold(self, T):
        if self.ready and SEG[self.seg][0] >= SEG["lower"][0]:
            if self.seg == "lower":
                self._enter("settle")
            elif self.seg == "rest":
                self._enter("hold")
        return super().hold(T)

    # ---------------------------------------------------------------- policy side
    def observe(self):
        d, r = self.d, self.r
        if self.sense is None:
            pc = None
            if self.c["mode"] == "camera":
                import perception
                pc = self.percep if self.percep is not None else perception.Perception(
                    self, "camera", self.c["seed"], look=self.c.get("look", 1.0), keep=self.c.get("keep", False))
            self.pc = pc
            self.sense = MugSense(self, self.c["mode"], np.random.default_rng([self.c["seed"], 6]), pc)
        mug = self.sense.update()
        palm, Rh = r.palm(d, "right")
        Rp = d.xmat[r.pelvis].reshape(3, 3)
        return features(np, d.qpos[r.body_qadr] - self.q_stand, d.qvel[r.body_dadr], Rp, d.qvel[3:6], d.qvel[:3],
                        d.subtree_com[1, :2] - self.foot_c, d.xpos[r.pelvis], palm, Rh, mug, COASTER3, r.touch(d, "right"),
                        d.qpos[r.hand_qadr["right"]], self.phi, float(self.sense.held is not None)).astype(np.float32)

    def hand_ctrl(self, c, blend):
        h = self.hands["right"]
        keep = h.c, h.extra, h.blend
        h.c, h.extra, h.blend = np.clip(c, 0, C_MAX), np.zeros(5), float(np.clip(blend, 0, 1))
        q = h.joint_targets()
        h.c, h.extra, h.blend = keep
        return q

    def _apply(self, a):
        self.d.ctrl[self.r.body_act] = self.q_stand + a[:N_BODY]
        self.d.ctrl[self.r.hand_act["right"]] = self.hand_ctrl(a[29:34], a[34])

    def _physics(self):
        if not self.ready:
            return super()._physics()
        m, d, c = self.m, self.d, self.c
        n = int(round(expert.CTRL_DT / m.opt.timestep))
        teacher = c["drive"] != "policy"
        first = True
        self.k += 1
        if first:
            if c["policy"] is not None and teacher and self.k % 100 == 1:      # who drives the next second
                self.student_on = self.g.random() >= c["beta"]
            if teacher:                                                   # the clock follows the teacher, at most 3x speed
                self.phi_t = self._clock()
            o = self.observe()
            pol = mlp(c["policy"], o) if c["policy"] is not None else None
            if teacher:
                step = np.clip(self.phi_t + DT - self.phi, -RATE_MAX * DT, RATE_MAX * DT)
            else:
                step = float(np.clip(pol[35], -RATE_MAX, RATE_MAX)) * DT
            self.act = pol
            adv = step                            # own_clock: a network that drives also runs its own clock, as it will when it is alone
            if c["own_clock"] and teacher and self.student_on and pol is not None:
                adv = float(np.clip(pol[35], -RATE_MAX, RATE_MAX)) * DT
        for i in range(n):
            if teacher:
                q = self.q_ref.copy()
                mujoco.mj_subtreeVel(m, d)
                e = d.subtree_com[1, :2] - self.ik.d.subtree_com[1, :2]
                v = d.subtree_linvel[1, :2]
                q[self.ankle_idx[0]] += self.balance_gain * e[0] + self.balance_d * v[0]
                q[self.ankle_idx[1]] += expert.ROLL_SIGN * (self.balance_gain * e[1] + self.balance_d * v[1])
                self.r.set_body_ctrl(d, q)
                if first and i == 0:
                    h = self.hands["right"]
                    lab = np.r_[d.ctrl[self.r.body_act] - self.q_stand, np.clip(h.c + h.extra, 0, C_MAX), h.blend, step / DT]
                    self._record(o, lab)
                if c["noise"] > 0 and not self.student_on:
                    self.ou += -self.ou * 0.002 / 0.15 + c["noise"] * np.sqrt(2 * 0.002 / 0.15) * self.g.normal(size=N_BODY)
                    d.ctrl[self.r.body_act] += self.ou
            if c["zoh"] and teacher:                  # test: the teacher's own command, held as long as a network's would be
                if i == 0 and (first or c["zoh"] == 1):
                    self.zc = d.ctrl[self.r.body_act].copy()
                d.ctrl[self.r.body_act] = self.zc
            if self.student_on and self.act is not None:
                self._apply(self.act)
            self._apply_push()
            self._events()
            mujoco.mj_step(m, d)
            if self.log_video and d.time >= self.t_next_frame:
                self.frames.append(d.qpos.copy())
                self.touch_log.append(np.r_[self.r.touch(d, "right"), self.r.touch(d, "left")])
                self.t_next_frame += 1 / 30
        if first:
            self.phi = float(np.clip(self.phi + adv, 0, PHI_END))
        self._measure()
        if d.xpos[self.r.pelvis, 2] < 0.2 or d.xmat[self.r.torso, 8] < 0.2:
            self.fell = True
            self.valid = False

    def _record(self, o, lab):
        r, d = self.rec, self.d
        r["obs"].append(o)
        r["act"].append(lab.astype(np.float32))
        r["phi"].append(self.phi)
        r["phi_t"].append(self.phi_t)
        r["ok"].append(self.valid)
        r["qpos"].append(d.qpos.astype(np.float32).copy())
        r["qvel"].append(d.qvel.astype(np.float32).copy())
        r["ctrl"].append(d.ctrl.astype(np.float32).copy())
        r["est"].append(self.sense.est.copy())
        r["held"].append(self.sense.held is not None)

    def _measure(self):
        """Motion quality, the same for teacher and network: joint jerk, foot slip, torque and speed."""
        d, r = self.d, self.r
        self._q3 = (self._q3 + [d.qpos[r.body_qadr].copy()])[-4:]
        if len(self._q3) == 4:
            a, b, c, e = self._q3
            self.stats["jerk"].append(float(np.sqrt(np.mean((e - 3 * c + 3 * b - a) ** 2))) / expert.CTRL_DT ** 3)
        lim = self.m.actuator_forcerange[r.body_act, 1]
        self.stats["tau"] = max(self.stats["tau"], float(np.max(np.abs(d.qfrc_actuator[r.body_dadr]) / np.maximum(lim, 1))))
        self.stats["qd"] = max(self.stats["qd"], float(np.abs(d.qvel[r.body_dadr]).max()))
        self.stats["slip"] = max(self.stats["slip"], max(float(np.linalg.norm(d.xpos[r.foot_bid[s]] - self.feet[s][0]))
                                                         for s in ("left", "right")))

    def quality(self):
        s = self.stats
        return dict(jerk=round(float(np.mean(s["jerk"])), 1), tau_max=round(s["tau"], 2), qd_max=round(s["qd"], 2),
                    foot_move_mm=round(1000 * s["slip"], 1))


def score(ep, completed):
    """Success rule of task_floor.run, plus: the hand must have let go of the mug and the robot must stand at the end
    (trunk less than 26 degrees from vertical, pelvis above 0.6 m), so that a robot leaning on the sideboard does not count."""
    pm, Rm = ep.body_pose("mug")
    top = 2 * hs.SIDEBOARD_H[2] + 0.024
    on_top = bool(abs(pm[2] - (top + hs.MUG_HH)) < 0.02 and 0.45 < pm[0] < 0.87 and abs(pm[1]) < 0.55)
    free = bool((ep.r.touch(ep.d, "right") < 0.05).all())
    res = dict(placed=on_top, upright=bool(Rm[2, 2] > 0.95), released=free, fell=ep.fell, completed=bool(completed and not ep.fell),
               dist_to_coaster=float(np.linalg.norm(pm[:2] - COASTER3[:2])), sim_time=round(ep.d.time, 2), **ep.quality())
    res["events"] = dict(push=ep.ev["push"], moved_mm=round(ep.ev["moved_mm"], 1), slip_fired=ep.ev["slip"] is not None and ep.ev["slip_mm"] > 0,
                         slip_mm=round(ep.ev["slip_mm"], 1))
    res["standing"] = bool(ep.d.xmat[ep.r.torso, 8] > 0.9 and ep.d.xpos[ep.r.pelvis, 2] > 0.6)
    res["success_old"] = bool(res["completed"] and on_top and res["upright"] and free)
    res["success"] = bool(res["success_old"] and res["standing"])
    return res


def run_policy(P, seed, jitter=0.04, mode="noisy", push=0.0, phys=0.0, video=False, t_max=35.0, **extra):
    """The learned policy alone."""
    WBEpisode.CFG = dict(seed=seed, mode=mode, push=push, phys=phys, policy=P, drive="policy", **extra)
    ep = WBEpisode("floor", seed=seed, log_video=video, obj_jitter=jitter)
    t_end, minz = None, 9.0
    hmax = 0.0
    while ep.d.time < t_max and not ep.fell:
        ep._physics()
        if ep.pc is not None:
            ep.pc.tick()
        minz = min(minz, ep.d.xpos[ep.r.pelvis, 2])
        hmax = max(hmax, ep.body_pose("mug")[0][2])
        if t_end is None and ep.phi >= PHI_END - 0.05:
            t_end = ep.d.time + 1.0
        if t_end is not None and ep.d.time >= t_end:
            break
    res = score(ep, t_end is not None)
    res.update(seed=seed, min_pelvis_z=round(minz, 3), lifted=hmax > 0.15, phi=round(ep.phi, 2))
    return res, ep


def run_teacher(seed, jitter=0.04, sense="exact", push=0.0, phys=0.0, video=False, reach=None, **cfg):
    """The scripted controller (with a network driving part of the time if cfg has policy and beta < 1)."""
    import task_floor
    WBEpisode.CFG = dict(seed=seed, push=push, phys=phys, **cfg)
    old = expert.Episode
    expert.Episode = WBEpisode
    try:
        res, ep = task_floor.run(seed=seed, jitter=jitter, video=video, verbose=False, sense=sense, reach_ctrl=reach,
                                 look=cfg.get("look", 1.0), keep=cfg.get("keep", False))
    finally:
        expert.Episode = old
    q = score(ep, res["completed"])
    q.update(seed=seed, grasp=res["grasp"], attempts=res["attempts"], min_pelvis_z=res["min_pelvis_z"])
    return q, ep
