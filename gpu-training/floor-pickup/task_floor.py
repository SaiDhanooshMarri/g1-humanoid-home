"""Task 2: squat down, pick a mug up from the floor and put it back on the sideboard (G1 + Wuji hands).

Sequence (object-centric expert with whole-body IK): the robot squats (pelvis down, torso leans,
centre of mass kept over the feet), the right hand comes in beside the mug with a human-like side
grasp (fingers angled down), closes finger by finger until the fingertip touch sensors fire, lifts
the mug, stands up while holding it upright, carries it over the coaster on the sideboard, lowers
it, releases and returns to a relaxed stance.

Robustness (P1X, 12-22): touch-guided retries (thumb missed -> pull back, fingers missed -> reach further),
a near-knee strategy when the mug lies close to where the right knee ends up in the squat (IK keeps the arm
off the knee, the mug is slid away from the knee and kept back from the sideboard while rising), and a safe
stand-up after a failed grasp (hand kept in front, CoM over the feet).

Metrics: grasp touch readings, mug placed (on the sideboard top, upright), distance to the coaster,
slip events, robot fall, lowest pelvis height.

Concepts used: see expert.py (keyframes in the object frame, whole-body IK with a CoM task,
touch-triggered grasp closure); a one-sided distance task in the IK for arm-leg clearance.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

if os.name == "posix":          # software rendering for the head camera; must be set before mujoco is imported
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np

import expert
import home_scene as hs

HERE = Path(__file__).resolve().parent
STOP = os.environ.get("STOP", "")
SB_TOP = 2 * hs.SIDEBOARD_H[2] + 0.024
COASTER = np.array([0.53, -0.22])


# where the fingers touch the mug (deg round its axis, 0 = thumb side of the palm, 90 = towards the wrist)
FINGER_ANG = np.array([69.0, -47.0, -83.0, -133.0, -162.0])


def handle_free_yaw(yaw0, Rmug, span=float(os.environ.get("YAW_SPAN", "0"))):
    """Off by default (span 0): needs the handle heading. Grasp yaw closest to yaw0 that keeps the handle between the fingers instead of under one of them."""
    h = np.degrees(np.arctan2(Rmug[1, 1], Rmug[0, 1]))              # handle heading in the world
    best = None
    for dy in np.arange(-span, span + 1, 2.0):
        a = np.radians(yaw0 + dy)                                   # palm axes for this yaw (palm down)
        rel = np.radians(h) - a
        x, z = -np.sin(rel) * -1.0 * HAND_SIGN, -np.cos(rel)        # thumb-side and wrist-side parts of the heading
        ang = np.degrees(np.arctan2(z, x))
        gap = np.min(np.abs((ang - FINGER_ANG + 180) % 360 - 180))
        cost = 0.02 * abs(dy) + max(0.0, 24.0 - gap)
        if best is None or cost < best[0]:
            best = (cost, yaw0 + dy)
    return float(best[1])


HAND_SIGN = 1.0


def run(seed=0, jitter=0.0, out=None, video=True, verbose=True, squat_z=None, tilt=None, reach_ctrl=None,
        sense=None, look=1.0, keep=False):
    """reach_ctrl(ep, target_fn) -> bool: optional learned reach + grasp-timing controller (learn_floor.py);
    target_fn() gives the expert's current grasp pose (p, R) for labels and the hand orientation.
    sense: None = simulator mug pose everywhere (as before); "camera" = head camera + touch (perception.py);
    "exact" = same controller as "camera", but fed with the simulator pose until the grasp (reference).
    look: strength of the random lights / textures / colours the camera sees; keep: store the camera images."""
    t_wall = time.time()
    squat_z = float(os.environ.get("SQUAT_Z", "0.40")) if squat_z is None else squat_z
    tilt = float(os.environ.get("GRASP_TILT", "0")) if tilt is None else tilt
    ep = expert.Episode("floor", seed=seed, log_video=video, obj_jitter=jitter)
    log = (lambda *a: print(f"[{ep.d.time:5.2f}]", *a, flush=True)) if verbose else (lambda *a: None)
    mug0, _ = ep.body_pose("mug")
    if sense:
        import perception
        ep.percep = perception.Perception(ep, sense, seed, look=look, keep=keep)
        mug0 = perception.MUG_START.copy()          # not seen yet: only the usual place is known
    gz = float(os.environ.get("GRASP_Z", "0.055"))
    phi = float(os.environ.get("GRASP_PHI", "-115"))
    mode = os.environ.get("FLOOR_GRASP", "top")
    yaw0 = float(os.environ.get("GRASP_YAW", "-20"))
    reach0 = float(os.environ.get("GRASP_REACH", "0.042"))
    above = float(os.environ.get("GRASP_ABOVE", "0.025"))
    # "opposed" (default since 12-22): thumb tip on the near wall, fingertips on the far wall. The older "rim" grasp
    # only hooked the far wall; the thumb rested on the top edge, so the mug slipped out in about 1 of 5 lifts.
    opposed = os.environ.get("GRASP_STYLE", "opposed") == "opposed" and mode == "top"
    lat = 0.0
    if opposed:
        yaw0 = float(os.environ.get("OPP_YAW", "0" if sense else "-20"))
        reach0, above, lat = (float(v) for v in os.environ.get("OPP_POSE", "0.008,0.018,0.006").split(","))

    def grasp_pose(mug, k):
        """Rim grasp from above; retries perturb the yaw and the reach a little."""
        if mode == "top":
            yaw = adj["yaw"] if "yaw" in adj else yaw0 + [0, 12, -12, 20][k % 4]
            if TOUCH_RETRY:     # reach corrected from the touch pattern of the failed attempt (see below)
                reach = reach0 + adj["reach"]
            else:
                reach = reach0 + [0, 0.007, 0.012, -0.005][k % 4]
            p, R = ep.top_grasp_pose("right", [mug[0], mug[1], 2 * hs.MUG_HH], yaw, reach=reach, above=above,
                                     pitch_deg=tilt)
            p = p + R[:, 0] * lat
            return p, R, p + np.array([0, 0, 0.09])
        p, R = ep.side_grasp_pose("right", [mug[0], mug[1], gz], hs.MUG_R, phi_deg=phi, tilt_deg=tilt)
        return p, R, p - R[:, 1] * 0.08 + np.array([0, 0, 0.06])

    if opposed and reach_ctrl is None:      # closed-loop reach at 10 Hz: the same controller that teaches the student
        from learn_floor import Reach
        reach_ctrl = Reach(None, 1.0, None, np.random.default_rng(0), noise=0.0)

    TOUCH_RETRY = os.environ.get("TOUCH_RETRY", "1") == "1"
    adj = {"reach": 0.0}
    pR, RR, pre = grasp_pose(mug0, 0)
    ep.hands["right"].mode = "preshape"
    ep.hands["right"].opposed = opposed
    # The rim grasp (thumb inside the rim, fingers outside) holds better with the fixed squeeze than with the
    # fingertip force servo used for the pour (tested: the servo curled the middle finger off the wall).
    ep.hands["right"].force_ctrl = os.environ.get("RIM_FORCE_CTRL", "1" if opposed else "0") == "1"
    # Honest note: the rim grasp only holds through the fast stand-up with the original reflex, which fires on
    # raw (unfiltered) hand-object motion and so keeps the grip near its maximum while moving. The filtered
    # onset-based reflex + force servo used for the pour dropped the mug here (tested 12-22).
    legacy = os.environ.get("FLOOR_LEGACY_GRIP", "0" if opposed else "1") == "1"
    ep.hands["right"].legacy_reflex = legacy
    ep.slip_filter = not legacy
    ep.hands["right"].f_base = ep.hands["right"].f_target = float(os.environ.get("RIM_FORCE", "4.0" if opposed else "9.0"))
    # Near-knee strategy only when the seen mug lies close to where the right knee ends up in the squat
    # (knee at about (0.17, -0.11) m, measured in the squat); otherwise the original motion is kept unchanged.
    def knee_close(p):
        return float(np.hypot(p[0] - 0.17, p[1] + 0.11)) < float(os.environ.get("NEAR_KNEE", "0.185"))
    # There the upper arm used to hit the knee: a soft one-sided IK task keeps elbow / wrist / upper arm off it.
    def keep_arm_off_knee():
        if os.environ.get("ARM_AVOID", "1") == "1":
            bid = lambda n: ep.m.body(n).id
            dmin = float(os.environ.get("AVOID_D", "0.13"))
            ep.avoid = [(bid(a), bid("right_knee_link"), dmin, 40.0)
                        for a in ("right_elbow_link", "right_wrist_roll_link", "right_shoulder_yaw_link")]
            if opposed:      # the hand sits further back than in the rim grasp, so the wrist needs room as well
                ep.avoid += [(bid(a), bid("right_knee_link"), float(os.environ.get("AVOID_W", "0.12")), 40.0)
                             for a in ("right_wrist_pitch_link", "right_wrist_yaw_link")]

    near_knee = knee_close(mug0) and not sense
    if near_knee:
        keep_arm_off_knee()
    log("near knee", near_knee)
    min_pz = [9.0]
    _tick = ep.tick

    def tick_track(*a, **k):
        _tick(*a, **k)
        min_pz[0] = min(min_pz[0], ep.d.xpos[ep.r.pelvis, 2])
    ep.tick = tick_track
    # a light "lean forward" target keeps the whole-body IK from ending in an upright-back squat that cannot reach
    lean_w = float(os.environ.get("LEAN_W", "0.1" if opposed else "0"))
    # squat + lean while the hand comes over the mug
    if sense:       # keep the hand beside the usual place so that the head camera sees the floor there
        pre = pre + np.array([-0.02, -0.06, 0.06])
    ok = ep.move(2.2, hands={"right": (pre, RR)}, pelvis_z=squat_z, com_off=[0.035, 0.0],
                 torso_w=lean_w, lean=0.72 if opposed else 0.0)
    if sense:
        for _ in range(10):
            if ep.percep.ready():
                break
            ep.hold(0.1)
        mug, Rmug = ep.obj("mug")
        near_knee = knee_close(mug)
        if near_knee:
            keep_arm_off_knee()
        adj["yaw"] = handle_free_yaw(yaw0, Rmug)
        log("seen mug", np.round(mug[:2] - ep.body_pose("mug")[0][:2], 4), "near knee", near_knee, "yaw", round(adj["yaw"]))
        _, RR, pre = grasp_pose(mug, 0)
        ok &= ep.move(0.7, hands={"right": (pre, RR)})
    attempts, g, seen_err = 0, False, []
    for k in range(int(os.environ.get("GRASP_TRIES", "3"))):
        attempts = k + 1
        mug, Rmug = ep.obj("mug")              # re-measure (the mug may have been nudged)
        if sense and k > 0:
            adj["yaw"] = handle_free_yaw(yaw0 + [0, 8, -8][k % 3], Rmug)
        pR, RR, pre = grasp_pose(mug, k)
        if k > 0:
            ok &= ep.move(0.8, hands={"right": (pre, RR)})
        if reach_ctrl is not None:
            reach_ctrl(ep, lambda: grasp_pose(ep.obj("mug")[0], k)[:2])
        else:
            ok &= ep.move(1.0, hands={"right": (pR, RR)})
            # visual-servo style correction: re-measure mug and palm, shift the command by the residual error
            for _ in range(int(os.environ.get("SERVO_STEPS", "3"))):
                mug, _ = ep.body_pose("mug")
                pT, _, _ = grasp_pose(mug, k)
                pm, _ = ep.r.palm(ep.d, "right")
                err = pT - pm
                if np.linalg.norm(err) < 0.006:
                    break
                pc, Rc = ep.cmd["hands"]["right"]
                ok &= ep.move(0.4, hands={"right": (pc + np.clip(err, -0.04, 0.04), Rc)})
            log("palm err", np.round(pT - ep.r.palm(ep.d, "right")[0], 3))
            log("reached", ok, "pelvis", round(ep.d.xpos[ep.r.pelvis, 2], 3))
        if sense:       # for the report only: position error of the controller's mug pose before and after the touch
            e0 = 1000 * float(np.linalg.norm(ep.obj("mug")[0][:2] - ep.body_pose("mug")[0][:2]))
            hv = ep.obj("mug")[1][:, 1] @ ep.body_pose("mug")[1][:, 1]
        g = ep.grasp_multi([("right", "mug")], need=int(os.environ.get("GRASP_NEED", "4")))[0]
        log("grasp", k, g, ep.events[-1]["touch"])
        if sense:
            e1 = 1000 * float(np.linalg.norm(ep.obj("mug")[0][:2] - ep.body_pose("mug")[0][:2]))
            seen_err.append([round(e0, 1), round(e1, 1), round(float(np.degrees(np.arccos(np.clip(hv, -1, 1)))), 1)])
        if STOP == "grasp":
            ep.hold(0.3)
            ep.save(out, dict(stop="grasp"))
            return {}, ep
        tilt_deg = float(np.degrees(np.arccos(np.clip(ep.body_pose("mug")[1][2, 2], -1, 1))))
        if sense and ep.events[-1]["touch"][0] > float(os.environ.get("THUMB_MAX", "18")):    # felt, not seen: a levered mug presses hard on the thumb
            log("thumb overload")
            g = False
        if opposed and tilt_deg > 10 and not sense:      # a finger pushed the mug over: let go (it rocks back) and try again
            log("mug tilted", round(tilt_deg, 1))
            g = False
        if g:   # lift test: does the mug come up with the hand?
            pm, Rm = ep.obj("mug")
            ok &= ep.move(0.6, carry={"right": (pm + np.array([0, 0, 0.04]), Rm)})
            rise = ep.obj("mug")[0][2] - pm[2]
            if sense:       # the hand always rises: ask the fingertips whether the mug is still in it
                t = ep.r.touch(ep.d, "right")
                rise *= float(t[0] > 0.5 and (t[1:] > 0.5).sum() >= 2)
            log("lift test rise", round(rise, 3))
            if rise > 0.025:
                break
            g = False
        # touch-guided re-centring for the next try: thumb missed but fingers on the wall -> the hand sits too far
        # over the mug, pull back; fingers missed but thumb inside -> reach further over the far wall
        t = ep.r.touch(ep.d, "right")
        nf = int((t[1:] > 0.3).sum())
        if t[0] < 0.3 and nf >= 2:
            adj["reach"] -= 0.008
        elif t[0] >= 0.3 and nf < 3:
            adj["reach"] += 0.008
        log("retry reach adj", round(adj["reach"], 3), "touch", np.round(t, 1))
        ep.release("right", T=0.4)
        ep.hands["right"].mode = "preshape"
        p, R = ep.r.palm(ep.d, "right")
        if sense:       # lift the hand clear to the side and look at the mug again
            ep.percep.look_again()
            ok &= ep.move(0.8, hands={"right": (p + np.array([-0.01, -0.05, 0.12]), R)})
            ep.hold(0.3)
        else:
            ok &= ep.move(0.6, hands={"right": (p + np.array([0, 0, 0.07]), R)})
    res = dict(grasp=g, attempts=attempts)
    if g:
        pm, Rm = ep.obj("mug")
        # clear the knee first: if the held mug is close to the right knee (proprioception: knee position
        # from the joint angles), slide it straight away from the knee before rising
        knee = ep.d.xpos[ep.m.body("right_knee_link").id]
        dxy = pm[:2] - knee[:2]
        dist = float(np.linalg.norm(dxy))
        need = float(os.environ.get("KNEE_CLEAR", "0.16"))
        log("knee", np.round(knee, 3), "mug-knee", round(dist, 3))
        if near_knee and dist < need:
            away = np.r_[dxy / max(dist, 1e-6) * (need - dist), 0.0]
            ok &= ep.move(0.7, carry={"right": (pm + away + np.array([0, 0, 0.03]), Rm)})
            pm = pm + away
        ok &= ep.move(0.8, carry={"right": (pm + np.array([0, 0, 0.07]), Rm)})
        # keep the mug well in front of the knee before rising (the knee swings up/back as the legs extend)
        knee = ep.d.xpos[ep.m.body("right_knee_link").id]
        fwd = float(os.environ.get("KNEE_FWD", "0.13"))
        if near_knee and pm[0] < knee[0] + fwd:
            ok &= ep.move(0.8, carry={"right": (np.array([knee[0] + fwd, pm[1], pm[2] + 0.07]), Rm)})
        # stand up holding the mug upright in front of the body
        # rise with the mug kept back from the sideboard front (fingers stick out ahead of the mug), then over it
        rise_t = float(os.environ.get("RISE_T", "3.0" if opposed else "2.4"))
        rise_com = float(os.environ.get("RISE_COM", "0.035" if opposed else "0.025"))
        if (near_knee or opposed) and os.environ.get("STAND_VIA", "1") == "1":
            ok &= ep.move(rise_t, carry={"right": (np.array([0.30, -0.20, 0.80]), Rm)}, pelvis_z=0.74, torso_w=0.3,
                          com_off=[rise_com, 0.0], torso_late=opposed, lean=0.0,
                          carry_delay=float(os.environ.get("CARRY_DELAY", "0.25" if opposed else "0")))
            ok &= ep.move(0.6, carry={"right": (np.array([0.40, -0.18, 0.86]), Rm)})
        else:
            ok &= ep.move(rise_t, carry={"right": (np.array([0.40, -0.18, 0.86]), Rm)}, pelvis_z=0.74, torso_w=0.3,
                          com_off=[0.025, 0.0], torso_late=opposed, lean=0.0)
        log("stood up", ok, "mug z", round(ep.body_pose("mug")[0][2], 3))
        tgt = np.array([COASTER[0], COASTER[1], SB_TOP + hs.MUG_HH + 0.004])
        ok &= ep.move(1.6, carry={"right": (tgt + np.array([0, 0, 0.08]), Rm)}, torso_w=0.05, com_off=[0.045, 0.0])
        log("above coaster", ok, "mug", np.round(ep.body_pose("mug")[0], 3), "pelvis", np.round(ep.d.qpos[:3], 3))
        # visual placement servo: shift the command by the seen mug-to-coaster error (xy) before lowering
        above = tgt + np.array([0, 0, 0.08])
        for _ in range(int(os.environ.get("PLACE_SERVO", "3" if opposed else "0"))):    # rim grasp: off (the coaster was at the reach limit)
            e = COASTER - ep.see("mug")[0][:2]
            if np.linalg.norm(e) < 0.006:
                break
            above = above + np.r_[np.clip(e, -0.04, 0.04), 0.0]
            ok &= ep.move(0.5, carry={"right": (above, Rm)})
        put = np.array([above[0], above[1], tgt[2]])
        ok &= ep.move(1.2, carry={"right": (put, Rm)})
        # set-down servo: keep lowering by the seen height residual until the mug stands on the top
        for _ in range(int(os.environ.get("SETDOWN_STEPS", "0"))):
            dz = ep.see("mug")[0][2] - (SB_TOP + hs.MUG_HH)
            log("set-down residual mm", round(1000 * dz, 1))
            if dz < 0.004:
                break
            put = put - np.array([0, 0, dz])
            ok &= ep.move(0.4, carry={"right": (put, Rm)})
        log("lowered", ok, "mug", np.round(ep.body_pose("mug")[0], 3), "tilt deg",
            round(float(np.degrees(np.arccos(np.clip(ep.body_pose("mug")[1][2, 2], -1, 1)))), 1),
            "pelvis", np.round(ep.d.qpos[:3], 3))
        ep.hold(0.3)
        ep.release("right", gentle=os.environ.get("FLOOR_GENTLE", "0") == "1")
        p, R = ep.r.palm(ep.d, "right")
        ok &= ep.move(0.8, hands={"right": (p + np.array([0, 0, 0.08]), R)})
        ok &= ep.move(1.0, hands={"right": (np.array([0.22, -0.26, 0.86]), R)}, torso_w=0.3, com_off=[0.025, 0.0])
    ep.hands["right"].opposed = False
    if not g:
        # no mug: rise the same way as with it (hand kept in front of the body, CoM over the feet), instead of
        # dropping the hand task in the deep squat (the arm swing + torso change tipped the robot backwards)
        _, Rh = ep.r.palm(ep.d, "right")
        ok &= ep.move(2.4, hands={"right": (np.array([0.30, -0.22, 0.80]), Rh)}, pelvis_z=0.74, torso_w=0.3,
                      com_off=[0.025, 0.0], torso_late=opposed, lean=0.0)
    ok &= ep.move(2.4, hands={"right": None}, pelvis_z=0.745, torso_w=0.3, com_off=[0.02, 0.0])
    ok &= ep.move(0.6, pelvis_z=None)
    ep.hold(1.0)
    if sense:
        res["seen_err_mm"] = seen_err
    pm, Rm = ep.body_pose("mug")
    on_top = bool(abs(pm[2] - (SB_TOP + hs.MUG_HH)) < 0.02 and 0.45 < pm[0] < 0.87 and abs(pm[1]) < 0.55)
    res.update(dict(seed=seed, jitter=jitter, placed=on_top, upright=bool(Rm[2, 2] > 0.95),
                    dist_to_coaster=float(np.linalg.norm(pm[:2] - COASTER)), fell=ep.fell,
                    completed=bool(ok and not ep.fell), min_pelvis_z=round(min_pz[0], 3),
                    slip_events=int(ep.hands["right"].slip_events), sim_time=round(ep.d.time, 2),
                    wall_s=round(time.time() - t_wall, 1)))
    res["success"] = bool(res["completed"] and on_top and res["upright"])
    log("RESULT", json.dumps(res))
    if out:
        ep.save(out, res)
    return res, ep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--out", default=str(HERE / "runs" / "floor_seed0.json"))
    a = ap.parse_args()
    run(a.seed, a.jitter, a.out)
