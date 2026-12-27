"""Rule-based planner for the floor pick-up: look, choose a skill, run it, check the result, and recover.

It is a set of written rules, not a language model. After every skill it asks its sensors what happened (head camera for the
mug on the floor or on the sideboard, fingertips for the mug in the hand) and picks the next skill from that:

    mug on the floor, robot standing    -> squat
    mug on the floor, robot low         -> grasp (reach + close), again with a corrected reach if the lift test fails
    mug in the hand, robot low          -> lift and stand up;  mug in the hand, robot standing -> place
    mug lost at any moment              -> stop the skill, let go, look again, start over from what is seen
    mug set down and let go             -> done (the result is not checked again by camera)

Two versions share these rules. "skills": the scripted skills of task_floor.py (whole-body IK). "learned": the whole-body
network does all the moving; the planner only watches and turns back its motion clock when something went wrong.

Concepts used: sense-plan-act loop with condition checks (as in behaviour trees, Colledanchise and Oegren); guarded moves.
"""

from __future__ import annotations

import numpy as np

import expert
import home_scene as hs
import perception
import whole_body as wb

COASTER = wb.COASTER3[:2]
TOP = wb.COASTER3[2]
T_MAX = 60.0


class Planner:
    def __init__(self, ep, sense):
        self.ep, self.log = ep, []
        if ep.percep is None:
            ep.percep = perception.Perception(ep, sense, ep.c["seed"], look=ep.c.get("look", 1.0), keep=ep.c.get("keep", False))
        ep.percep.jump = 0.025
        self.adj, self.tries = 0.0, 0
        h = ep.hands["right"]
        h.mode, h.opposed, h.force_ctrl, h.legacy_reflex = "preshape", True, True, False
        h.f_base = h.f_target = 4.0
        ep.slip_filter = True

    # ---- what the sensors say
    def held(self):
        t = self.ep.r.touch(self.ep.d, "right")
        return bool(t[0] > 0.3 and (t[1:] > 0.3).sum() >= 2)

    def lost(self, n=[0]):
        """True once the grip has been gone for 0.15 s."""
        self.miss = 0 if self.held() else getattr(self, "miss", 0) + 1
        return self.miss > 15

    def low(self):
        return self.ep.d.xpos[self.ep.r.pelvis, 2] < 0.55

    def say(self, skill, why):
        self.log.append((round(self.ep.d.time, 2), skill, why))

    # ---- skills
    def pose(self, mug, yaw=0.0):
        ep = self.ep
        p, R = ep.top_grasp_pose("right", [mug[0], mug[1], 2 * hs.MUG_HH], yaw, reach=0.008 + self.adj, above=0.018)
        return p + R[:, 0] * 0.006, R

    def squat(self):
        ep = self.ep
        p, R = self.pose(perception.MUG_START)
        ep.avoid = []
        ep.move(2.2, hands={"right": (p + [-0.02, -0.06, 0.15], R)}, pelvis_z=0.40, com_off=[0.035, 0.0], torso_w=0.1, lean=0.72)
        self.look()

    def look(self):
        for _ in range(12):
            if self.ep.percep.ready():
                return True
            self.ep.hold(0.1)
        return False

    def grasp(self):
        from learn_floor import Reach
        ep = self.ep
        mug, _ = ep.obj("mug")
        if float(np.hypot(mug[0] - 0.17, mug[1] + 0.11)) < 0.185 and not ep.avoid:
            b = lambda n: ep.m.body(n).id
            ep.avoid = [(b(a), b("right_knee_link"), d, 40.0) for a, d in
                        (("right_elbow_link", 0.13), ("right_wrist_roll_link", 0.13), ("right_shoulder_yaw_link", 0.13),
                         ("right_wrist_pitch_link", 0.12), ("right_wrist_yaw_link", 0.12))]
        yaw = [0, 8, -8][self.tries % 3]
        self.tries += 1
        ep.hands["right"].mode = "preshape"
        p, R = self.pose(mug, yaw)
        ep.move(0.7, hands={"right": (p + np.array([0, 0, 0.09]), R)})
        Reach(None, 1.0, None, np.random.default_rng(0), noise=0.0)(ep, lambda: self.pose(ep.obj("mug")[0], yaw))
        g = ep.grasp_multi([("right", "mug")], need=4)[0]
        t = ep.events[-1]["touch"]
        if g and t[0] < 18:
            pm, Rm = ep.obj("mug")
            ep.move(0.6, carry={"right": (pm + np.array([0, 0, 0.04]), Rm)})
            t = ep.r.touch(ep.d, "right")
            if t[0] > 0.5 and (t[1:] > 0.5).sum() >= 2:
                return True
        nf = int((np.asarray(t)[1:] > 0.3).sum())
        self.adj += -0.008 if t[0] < 0.3 and nf >= 2 else (0.008 if t[0] >= 0.3 and nf < 3 else 0.0)
        self.adj = float(np.clip(self.adj, -0.016, 0.016))
        self.let_go()
        return False

    def let_go(self):
        ep = self.ep
        if "right" in ep.grasp_T:
            ep.release("right", T=0.3)
        ep.hands["right"].mode = "preshape"
        ep.percep.look_again()
        self.miss = 0
        if self.low():
            p, R = ep.r.palm(ep.d, "right")
            ep.move(0.8, hands={"right": (np.array([p[0] - 0.01, p[1] - 0.05, max(p[2] + 0.07, 0.24)]), R)})
            self.look()

    def guarded(self, T, **k):
        """A move that stops as soon as the mug is gone from the hand."""
        self.ep.guard_hit = False
        self.ep.move(T, guard=self.lost, **k)
        return not self.ep.guard_hit and not self.ep.fell

    def stand(self):
        ep = self.ep
        pm, Rm = ep.obj("mug")
        knee = ep.d.xpos[ep.m.body("right_knee_link").id]
        d = pm[:2] - knee[:2]
        n = float(np.linalg.norm(d))
        if ep.avoid and n < 0.16:
            away = np.r_[d / max(n, 1e-6) * (0.16 - n), 0.0]
            if not self.guarded(0.7, carry={"right": (pm + away + np.array([0, 0, 0.03]), Rm)}):
                return False
            pm = pm + away
        if not self.guarded(0.8, carry={"right": (pm + np.array([0, 0, 0.07]), Rm)}):
            return False
        return (self.guarded(3.0, carry={"right": (np.array([0.30, -0.20, 0.80]), Rm)}, pelvis_z=0.74, torso_w=0.3,
                             com_off=[0.035, 0.0], torso_late=True, lean=0.0, carry_delay=0.25)
                and self.guarded(0.6, carry={"right": (np.array([0.40, -0.18, 0.86]), Rm)}))

    def place(self):
        ep = self.ep
        _, Rm = ep.obj("mug")
        above = np.array([*COASTER, TOP + 0.084])
        if not self.guarded(1.6, carry={"right": (above, Rm)}, torso_w=0.05, com_off=[0.045, 0.0]):
            return False
        for _ in range(3):
            e = COASTER - ep.obj("mug")[0][:2]
            if np.linalg.norm(e) < 0.006:
                break
            above = above + np.r_[np.clip(e, -0.04, 0.04), 0.0]
            if not self.guarded(0.5, carry={"right": (above, Rm)}):
                return False
        ep.move(1.2, carry={"right": (np.array([*above[:2], TOP + 0.004]), Rm)})
        ep.hold(0.3)
        ep.release("right")
        p, R = ep.r.palm(ep.d, "right")
        ep.move(0.8, hands={"right": (p + np.array([0, 0, 0.08]), R)})
        ep.move(1.0, hands={"right": (np.array([0.22, -0.26, 0.86]), R)}, torso_w=0.3, com_off=[0.025, 0.0])
        return True

    def rest(self):
        ep = self.ep
        ep.hands["right"].opposed = False
        ep.avoid = []
        ep.move(2.4, hands={"right": None}, pelvis_z=0.745, torso_w=0.3, com_off=[0.02, 0.0], lean=0.0)
        ep.move(0.6, pelvis_z=None)
        ep.hold(1.0)

    def rise_empty(self):
        ep = self.ep
        _, R = ep.r.palm(ep.d, "right")
        ep.move(2.4, hands={"right": (np.array([0.30, -0.22, 0.80]), R)}, pelvis_z=0.74, torso_w=0.3, com_off=[0.025, 0.0],
                torso_late=True, lean=0.0)

    # ---- the rules
    def run(self):
        ep = self.ep
        placed = False
        while not ep.fell and ep.d.time < T_MAX and len(self.log) < 24:
            if placed:
                self.say("rest", "mug set down")
                break
            if self.held() and "right" in ep.grasp_T:
                if self.low():
                    self.say("stand", "mug in the hand")
                    ok = self.stand()
                else:
                    self.say("place", "mug in the hand, standing")
                    ok = placed = self.place()
                if not ok:
                    self.say("let go", "fingers lost the mug")
                    self.let_go()
            elif not self.low():
                self.say("squat", "mug on the floor" if ep.d.time < 3 else "mug dropped, going down again")
                self.squat()
            else:
                if self.tries >= 6:
                    self.say("give up", "six tries")
                    self.rise_empty()
                    break
                self.say("grasp", f"try {self.tries + 1}")
                self.grasp()
        if not ep.fell:
            self.rest()
        return placed


def run(seed, jitter=0.04, sense="camera", video=False, **cfg):
    """Planner with the scripted skills."""
    wb.WBEpisode.CFG = dict(seed=seed, mode="noisy", **cfg)
    ep = wb.WBEpisode("floor", seed=seed, log_video=video, obj_jitter=jitter)
    pl = Planner(ep, sense)
    pl.run()
    res = wb.score(ep, True)
    res.update(seed=seed, attempts=pl.tries, plan=pl.log)
    return res, ep


def run_learned(P, seed, jitter=0.04, sense="camera", video=False, **cfg):
    """Planner over the learned whole-body policy: it only watches, and turns the motion clock back after a failure."""
    wb.WBEpisode.CFG = dict(seed=seed, mode=sense, policy=P, drive="policy", **cfg)
    ep = wb.WBEpisode("floor", seed=seed, log_video=video, obj_jitter=jitter)
    log, miss, t_end, tries = [], 0, None, 1
    while ep.d.time < T_MAX and not ep.fell:
        ep._physics()
        if ep.pc is not None:
            ep.pc.tick()
        t = ep.r.touch(ep.d, "right")
        grip = t[0] > 0.3 and (t[1:] > 0.3).sum() >= 2
        S = wb.SEG
        miss = 0 if grip or not S["test"][1] < ep.phi < S["lower"][1] - 0.3 else miss + 1
        if miss > 20 and tries < 6:
            low = ep.d.xpos[ep.r.pelvis, 2] < 0.50
            log.append((round(ep.d.time, 2), "grasp again" if low else "squat again", "fingers lost the mug"))
            ep.phi, miss, tries = (S["look"][0] if low else 0.0), 0, tries + 1
        if t_end is None and ep.phi >= wb.PHI_END - 0.05:
            t_end = ep.d.time + 1.0
        if t_end is not None and ep.d.time >= t_end:
            break
    res = wb.score(ep, t_end is not None)
    res.update(seed=seed, attempts=tries, plan=log)
    return res, ep
