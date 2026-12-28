"""The floor pick-up on the GPU (MuJoCo MJX, Warp backend) for PPO on the whole-body network of whole_body.py.

A light copy of the scene: floor, sideboard, mug, G1 with both hands' mass; left-hand joints fixed, body meshes replaced
by a few capsules. Same servos, inputs and actions as the full scene; every result is measured in the full scene.
The teacher's recorded motion appears only in the reward and in the start states, never in the input or the action.

Concepts used: motion-tracking reward and reference state initialisation (DeepMimic, Peng et al.); domain randomisation;
random pushes of random strength; asymmetric training (the value network also sees the reference).
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx

import g1_wuji as gw
import home_scene as hs
import wbc
import whole_body as wb

SUB, STEP = 2, 0.005           # 5 ms with the full solver replays the recorded motion as well as 2 ms (0.4 mm mug error after 0.5 s)
TOP_Z = float(wb.COASTER3[2])


def light_model(add_objects=None):
    full, _ = hs.build("floor")
    robot = wbc.Robot(full)                     # stiffer leg and waist servos, same as in the full scene
    spec = gw.build_spec()
    spec.option.cone, spec.option.impratio, spec.option.timestep = mujoco.mjtCone.mjCONE_ELLIPTIC, 10, STEP
    left = [j.name for j in spec.joints if j.name.startswith("l_") or j.name.startswith("left_hand")]
    for a in list(spec.actuators):
        if a.name.startswith("l_"):
            spec.delete(a)
    for s in list(spec.sensors):
        if s.name.startswith("l_"):
            spec.delete(s)
    for j in list(spec.joints):
        if j.name in left:
            spec.delete(j)
    for g in list(spec.geoms):                  # keep feet and right-hand colliders
        b = g.parent.name
        foot = b.endswith("ankle_roll_link") and g.type == mujoco.mjtGeom.mjGEOM_SPHERE and g.contype
        if not (foot or (b.startswith("r_") and g.contype == gw.HAND_CT)):
            spec.delete(g)
    for b in spec.bodies:                       # masses are explicit in the G1 model; keep the hand masses explicit too
        if b.name and full.body(b.name).id > 0:
            i = full.body(b.name).id
            b.explicitinertial = True
            b.mass = float(full.body_mass[i])
            b.ipos, b.iquat, b.inertia = full.body_ipos[i].tolist(), full.body_iquat[i].tolist(), full.body_inertia[i].tolist()
            b.fullinertia = [np.nan] * 6
    for name in ("left_knee_link", "right_knee_link", "right_elbow_link", "right_wrist_pitch_link"):
        i = full.body(name).id
        g = next(k for k in range(full.ngeom) if full.geom_bodyid[k] == i and full.geom_contype[k] == 1)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, full.geom_quat[g])
        c = full.geom_pos[g] + R.reshape(3, 3) @ full.geom_aabb[g, :3]
        h = np.abs(R.reshape(3, 3)) @ full.geom_aabb[g, 3:]
        ax = int(np.argmax(h))
        knee = "knee" in name           # slim: the real shells clear each other by a few mm in the deep squat
        r = 0.042 if knee else 0.028
        a, b = c.copy(), c.copy()
        a[ax] -= max(h[ax] - r, 0.002)
        b[ax] += max(h[ax] - r, 0.002)
        spec.body(name).add_geom(name=name + "_cap", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b], size=[r, 0, 0],
                                 contype=1 if knee else 8, conaffinity=9 if knee else 0, density=0)
    w = spec.worldbody
    kw = dict(contype=1, conaffinity=gw.WORLD_CA)
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], **kw)
    for n in ("sideboard", "sideboard_top"):
        g = full.geom(n)
        w.add_geom(name=n, type=mujoco.mjtGeom.mjGEOM_BOX, size=g.size.tolist(), pos=g.pos.tolist(), contype=1, conaffinity=gw.WORLD_CA | 8)
    if add_objects is not None:                 # other scenes bring their own objects; the one to pick is called "mug"
        add_objects(w)
    else:
        mug = w.add_body(name="mug", pos=[*hs.MUG_FLOOR_XY, hs.MUG_HH + 0.001])
        mug.add_freejoint(name="mug_free")
        mk = dict(contype=1, conaffinity=gw.WORLD_CA, condim=4, friction=[1.0, 0.02, 0.002], density=500)
        mug.add_geom(name="mug_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[hs.MUG_R, hs.MUG_HH, 0], **mk)
        mug.add_geom(name="mug_handle", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.008, 0.024, 0], pos=[0, hs.MUG_R + 0.012, 0], **mk)
    m = spec.compile()
    m.opt.iterations, m.opt.ls_iterations = 25, 30         # fewer line-search steps make the light finger contacts explode
    for a in range(m.nu):                       # servo gains of the full scene
        i = full.actuator(m.actuator(a).name).id
        m.actuator_gainprm[a], m.actuator_biasprm[a], m.actuator_forcerange[a] = (full.actuator_gainprm[i], full.actuator_biasprm[i],
                                                                                  full.actuator_forcerange[i])
    return m, full, robot


class WBEnv:
    add_objects = None
    near_ok = 0.06
    n_act, n_obs = wb.N_ACT, wb.N_OBS

    def __init__(self, bank, worlds, p_start=0.25, push=120.0, phys=1.0, w_track=1.0, foot=0.03):
        """bank: arrays of teacher demonstrations resampled on the motion clock (build_bank)."""
        self.m, self.full, _ = light_model(self.add_objects)
        m, F = self.m, self.full
        self.w_track = w_track
        self.first, self.k_max = 0.0, 3200     # recovery practice: share of worlds pushed soon after the reset; episode length
        self.push, self.phys, self.p_start, self.foot = push, phys, p_start, foot       # foot: how far a foot may move before it costs (m)
        self.jid = [m.joint(j).id for j in gw.BODY_JOINTS]
        self.qa = np.array([m.jnt_qposadr[j] for j in self.jid])
        self.va = np.array([m.jnt_dofadr[j] for j in self.jid])
        self.act = np.array([m.actuator(j).id for j in gw.BODY_JOINTS])
        ha = [i for i in range(m.nu) if m.actuator(i).name.startswith("r_") and m.actuator(i).name[2:4].isupper()]
        self.ha = np.array(ha)
        hj = [m.joint(m.actuator_trnid[a, 0]).name for a in ha]
        self.hq = np.array([m.jnt_qposadr[m.joint(j).id] for j in hj])
        # addresses in the full scene (the demonstrations were recorded there)
        FJ = [F.joint(m.joint(j).name) for j in range(m.njnt)]
        qmap, vmap = [], []
        for j in range(m.njnt):
            nq, nv = (7, 6) if m.jnt_type[j] == 0 else (1, 1)
            qmap += list(range(FJ[j].qposadr[0], FJ[j].qposadr[0] + nq))
            vmap += list(range(FJ[j].dofadr[0], FJ[j].dofadr[0] + nv))
        self.qmap, self.vmap = np.array(qmap), np.array(vmap)
        self.cmap = np.array([F.actuator(m.actuator(a).name).id for a in range(m.nu)])
        self.pelvis, self.torso, self.mug = m.body("pelvis").id, m.body("torso_link").id, m.body("mug").id
        self.wrist = m.body("r_wrist").id
        self.feet = np.array([m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")])
        self.root = m.body("pelvis").id
        self.ja, self.jv = int(m.joint("mug_free").qposadr[0]), int(m.joint("mug_free").dofadr[0])
        self.ta = np.array([m.sensor(f"r_{f}_touch").adr[0] for f in gw.FINGERS])
        self.tm = int(m.sensor("r_thumb_mid_touch").adr[0])
        self.kp = jp.asarray(m.actuator_gainprm[:, 0])
        self.frc = jp.asarray(m.actuator_forcerange[self.act, 1])
        self.lo, self.hi = jp.asarray(m.jnt_range[self.jid, 0]), jp.asarray(m.jnt_range[self.jid, 1])
        # closures -> joint targets, linear pieces of wbc.HandSynergy
        op, cl, sp = [], [], []
        oa, ob = [], []
        for f in gw.FINGERS:
            k = "thumb" if f == "thumb" else "finger"
            op.append(wbc.OPEN[k]); cl.append(wbc.CLOSED[k]); sp.append(wbc.SPREAD.get(f, 0.0))
            oa.append(wbc.OPPOSED[f][0]); ob.append(wbc.OPPOSED[f][1])
        self.S = [jp.asarray(np.array(x)) for x in (op, cl, sp, oa, ob)]
        from mujoco.mjx.warp import types as wt
        # fixed staging buffers: the default mode records a new GPU graph for every buffer address and fills the memory
        self.mx = mjx.put_model(m, impl="warp", graph_mode=wt.GraphMode.WARP_STAGED if jax.default_backend() == "gpu" else wt.GraphMode.NONE)
        self.d0 = mjx.make_data(m, impl="warp", naconmax=40 * worlds, njmax=170)
        self.B = {k: jp.asarray(v) for k, v in bank.items()}
        self.nb, self.nt = self.B["qpos"].shape[:2]
        self.stand = self.B["stand"]
        hand = [g for g in range(m.ngeom) if m.geom_contype[g] == gw.HAND_CT]
        foot = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.feet]
        self.gh, self.gf = np.array(hand), np.array(foot)

    # ---------------------------------------------------------------- random physics, one draw per world
    def model(self, key):
        """Per-world model changes; same ranges as WBEpisode._random_physics."""
        u = jax.random.uniform(key, (5,), minval=-1.0, maxval=1.0) * self.phys
        mx = self.mx
        fm = 1 + jp.where(u[0] > 0, 0.4, 0.3) * u[0]
        mass = mx.body_mass.at[self.mug].multiply(fm).at[self.torso].add(self.phys * (1 + 2 * u[3]))
        fr = mx.geom_friction.at[self.gh, 0].multiply(1 + 0.25 * u[1]).at[self.gf, 0].multiply(1 + 0.3 * u[2])
        k = 1 + 0.06 * u[4]
        gp = mx.actuator_gainprm.at[self.act, 0].multiply(k)
        bp = mx.actuator_biasprm.at[self.act, 1].multiply(k)
        return dict(body_mass=mass, body_inertia=mx.body_inertia.at[self.mug].multiply(fm), geom_friction=fr,
                    actuator_gainprm=gp, actuator_biasprm=bp)

    # ---------------------------------------------------------------- sensing
    def palm(self, d):
        R = d.xmat[self.wrist].reshape(3, 3)
        return d.xpos[self.wrist] + R @ jp.asarray(wbc.PALM_OFS["right"]), R

    def touch(self, d):
        t = d.sensordata[self.ta]
        return t.at[0].add(d.sensordata[self.tm])

    def sense(self, d, s):
        """Jax copy of whole_body.MugSense in "noisy" mode."""
        t = self.touch(d)
        p, R = self.palm(d)
        x = d.xpos[self.mug]
        on = jp.where((t[0] > 0.3) & ((t[1:] > 0.3).sum() >= 2), s["on"] + 1, 0)
        off = jp.where((t > 0.3).any(), 0, s["off"] + 1)
        grab = (~s["held"]) & (on >= 10)
        drop = s["held"] & (off >= 10)
        grip = jp.where(grab, R.T @ (x + s["gerr"] - p), s["grip"])
        held = (s["held"] | grab) & ~drop
        placed = s["placed"] | (drop & (s["est"][2] >= 0.25))
        est = jp.where(held, p + R @ grip, jp.where(placed, s["est"], x + s["bias"]))
        return {**s, "on": on, "off": off, "grip": grip, "held": held, "placed": placed, "est": est}

    def obs(self, d, s):
        Rp = d.xmat[self.pelvis].reshape(3, 3)
        p, R = self.palm(d)
        return wb.features(jp, d.qpos[self.qa] - self.stand, d.qvel[self.va], Rp, d.qvel[3:6], d.qvel[:3],
                           d.subtree_com[self.root, :2] - s["fc"], d.xpos[self.pelvis], p, R, s["est"], self.goal(s),
                           self.touch(d), d.qpos[self.hq], s["phi"], s["held"].astype(float))

    def goal(self, s):
        return s["goal"] if "goal" in s else jp.asarray(wb.COASTER3)

    def hook(self, d, s, r, term, info):
        """For scenes that add something to state, reward or end of an episode."""
        return s, r, term, info

    def ref(self, s, phi=None):
        i = jp.clip(((s["phi"] if phi is None else phi) / wb.DT).astype(int), 0, self.nt - 1)
        return {k: self.B[k][s["b"], i] for k in ("body", "mug", "palm", "act", "pz")}

    def vobs(self, d, s, o):
        """Extra inputs of the value network: tracking errors, true mug state, physics draw."""
        r = self.ref(s)
        return jp.concatenate([o, (r["body"] - d.qpos[self.qa]) * 3, (r["mug"] - d.xpos[self.mug]) * 5,
                               (r["palm"] - self.palm(d)[0]) * 5, d.qvel[self.jv:self.jv + 3], (d.xpos[self.mug] - s["est"]) * 20,
                               s["mdl"]["body_mass"][jp.array([self.mug, self.torso])] * jp.array([3.0, 0.1]), s["pa"][:29] * 0.5])

    n_vobs = wb.N_OBS + 29 + 3 + 3 + 3 + 3 + 2 + 29

    # ---------------------------------------------------------------- episode
    def ctrl(self, a):
        c, bl = jp.clip(a[29:34], 0, wb.C_MAX), jp.clip(a[34], 0, 1)
        op, cl, sp, oa, ob = self.S
        q = op + c[:, None] * (cl - op)
        q = q.at[1:, 1].set((sp * (1 - 0.6 * jp.minimum(c, 1)))[1:])
        q = (1 - bl) * q + bl * (oa + c[:, None] * (ob - oa))
        u = jp.zeros(self.m.nu).at[self.act].set(self.stand + a[:29])
        return u.at[self.ha].set(q.reshape(-1))

    def reset(self, key):
        ks = jax.random.split(key, 8)
        b = jax.random.randint(ks[0], (), 0, self.nb)
        i = jp.where(jax.random.uniform(ks[1]) < self.p_start, 0, jax.random.randint(ks[2], (), 0, int(self.nt * 0.93)))
        qpos, qvel = self.B["qpos"][b, i], self.B["qvel"][b, i]
        free = self.B["held"][b, i] < 0.5
        early = i * wb.DT < wb.SEG["reach"][0]             # the mug may stand up to 1 cm off the recorded place
        dxy = jax.random.uniform(ks[3], (2,), minval=-0.01, maxval=0.01) * early
        qpos = qpos.at[self.ja:self.ja + 2].add(dxy)
        qvel = qvel.at[self.va].add(0.05 * jax.random.normal(ks[4], (29,)))
        qpos = qpos.at[self.qa].add(0.004 * jax.random.normal(ks[5], (29,)))
        a = self.B["act"][b, i]
        d = self.d0.replace(qpos=qpos, qvel=qvel, ctrl=self.ctrl(a), qacc_warmstart=jp.zeros_like(self.d0.qacc_warmstart))
        d = mjx.forward(self.mx, d)
        n = jax.random.normal(ks[6], (6,))
        p, R = self.palm(d)
        x = d.xpos[self.mug]
        held = ~free
        gerr = 0.002 * n[3:6]
        s = dict(b=b, phi=i * wb.DT, k=jp.zeros((), jp.int32), on=jp.zeros((), jp.int32), off=jp.zeros((), jp.int32), held=held,
                 grip=R.T @ (x + gerr - p), gerr=gerr, bias=n[:3] * jp.array([0.004, 0.004, 0.001]),
                 placed=free & (x[2] > 0.3), est=x, pa=a, fc=self.B["fc"][b], mdl=self.model(ks[7]), rng=ks[7], pl=jp.zeros((), jp.int32), pf=jp.zeros(2),
                 kp=(lambda u: jp.where(u[0] < self.first, 5 + (u[1] * 60).astype(jp.int32), -1))(jax.random.uniform(jax.random.fold_in(key, 4), (2,))),
                 lvl=(lambda u: jp.where(u < 0.15, 0.0, 0.4 + 0.6 * u))(jax.random.uniform(jax.random.fold_in(key, 3))),   # push strength of this world
                 feet=self.B["feet"][b], end=jp.zeros((), jp.int32), ok=jp.zeros((), bool))
        s["d"] = d
        s = {**s, **self.sense(d, s)}
        o = self.obs(d, s)
        return s, o, self.vobs(d, s, o)

    def step(self, s, a):
        d, pa = s["d"], s["pa"]
        key, k1, k2, k3 = jax.random.split(s["rng"], 4)
        a = a.at[:29].set(jp.clip(self.stand + a[:29], self.lo - 0.15, self.hi + 0.15) - self.stand)
        hit = (jax.random.uniform(k1) < wb.DT / 5.0) | (s["k"] == s["kp"])                   # a push about every 5 s, as a change of speed
        ang, mag = jax.random.uniform(k2) * 2 * jp.pi, jax.random.uniform(k3, minval=0.6) * self.push
        pl = jp.where(hit & (s["pl"] <= 0), 15, s["pl"] - 1)          # 0.15 s force on the torso, as in the full scene
        pf = jp.where(pl == 15, s["lvl"] * mag * jp.stack([jp.cos(ang), jp.sin(ang)]), s["pf"])
        s = {**s, "pl": pl, "pf": pf}
        xf = jp.zeros_like(d.xfrc_applied).at[self.torso, :2].set(pf * (pl > 0))
        mx = self.mx.replace(**s["mdl"])
        d = d.replace(ctrl=self.ctrl(a), xfrc_applied=xf)
        d = jax.lax.scan(lambda x, _: (mjx.step(mx, x), None), d, None, SUB)[0]
        rate = jp.clip(a[35], -wb.RATE_MAX, wb.RATE_MAX)
        s = {**s, "phi": jp.clip(s["phi"] + rate * wb.DT, 0, wb.PHI_END), "k": s["k"] + 1, "rng": key, "pa": a}
        s = self.sense(d, s)
        s["d"] = d
        rf = self.ref(s)
        q, x, (p, R) = d.qpos[self.qa], d.xpos[self.mug], self.palm(d)
        t = self.touch(d)
        up = d.xmat[self.mug].reshape(3, 3)[2, 2]
        e_q = jp.sum((q - rf["body"]) ** 2)
        e_m = jp.linalg.norm(x - rf["mug"])
        e_p = jp.linalg.norm(p - rf["palm"])
        com = d.subtree_com[self.root, :2] - (s["fc"] if self.foot < 0.1 else d.xpos[self.feet][:, :2].mean(0))     # steps allowed: balance over the feet where they are now
        fmove = jp.linalg.norm(d.xpos[self.feet] - s["feet"], axis=1).max()
        fvel = jp.linalg.norm(d.cvel[self.feet][:, 3:5], axis=1).max()
        tau = jp.abs(d.actuator_force[self.act]) / self.frc
        goal = self.goal(s)
        near = jp.linalg.norm(x[:2] - goal[:2])
        w = self.w_track
        go = 0.1 + 0.9 * jp.clip(rate, 0, 1)                           # a stopped clock earns little, so waiting does not pay
        pos = go * (w * (1.0 * jp.exp(-1.0 * e_q) + 1.0 * jp.exp(-e_p ** 2 / 0.05 ** 2)) + 1.5 * jp.exp(-e_m ** 2 / 0.04 ** 2)
                    + 0.5 * jp.exp(-e_m / 0.012) + 0.5 * up + 0.5 * jp.exp(-jp.sum(com ** 2) / 0.06 ** 2) + 0.5 * jp.exp(-fmove / self.foot))
        da = a[:29] - pa[:29]
        pen = (1.0 * jp.minimum(fvel, 1.0) + 40.0 * jp.sum(da ** 2) + 0.002 * jp.sum(jp.abs(d.qvel[self.va]))
               + 2.0 * jp.sum(jp.maximum(tau - 0.8, 0)) + 0.3 * jp.maximum(rate - 1.3, 0) + 0.05 * jp.maximum(t.max() - 15, 0))
        r = 0.02 * (pos - jp.minimum(pen, 0.6 * pos))                  # never negative: ending early must not pay
        fell = (d.xpos[self.pelvis, 2] < 0.2) | (d.xmat[self.torso].reshape(3, 3)[2, 2] < 0.2)       # as in the full scene
        bad = ~jp.isfinite(d.qpos).all() | ~jp.isfinite(d.qvel).all()
        lost = e_m > 0.16                                              # mug not where it should be by now
        far = e_q > 6.0
        s["end"] = jp.where(s["phi"] >= wb.PHI_END - 0.05, s["end"] + 1, 0)
        fin = s["end"] >= 50
        lean = d.xmat[self.torso].reshape(3, 3)[2, 2]
        fell = fell | ((s["phi"] > 10.6) & (lean < 0.6))               # toppled onto the sideboard after standing up
        ok = fin & (lean > 0.9) & (d.xpos[self.pelvis, 2] > 0.6) & (jp.abs(x[2] - goal[2]) < 0.02) & (up > 0.95) & (near < self.near_ok) & (t < 0.05).all()
        r = r + 8.0 * ok + 4.0 * ok * jp.exp(-near / 0.02) - 3.0 * (fell | bad | lost | far)
        term = fell | bad | lost | far | fin
        tout = s["k"] >= self.k_max
        info = dict(fin=fin, placed=(jp.abs(x[2] - goal[2]) < 0.02) & (near < self.near_ok), free=(t < 0.05).all(), far=far, near=near, ok=ok, fell=fell | bad, lost=lost, e_q=e_q, e_m=e_m, fmove=fmove, da=jp.sum(da ** 2), tau=tau.max(), phi=s["phi"])
        s, r, term, info = self.hook(d, s, r, term, info)
        o = self.obs(d, s)
        return s, jp.nan_to_num(o), jp.nan_to_num(self.vobs(d, s, o)), jp.nan_to_num(r), term, tout, info


def build_bank(files, env_maps, n_t=None):
    """Successful undisturbed teacher episodes resampled on the motion clock (one row per 10 ms of clock)."""
    qmap, vmap, jq, jv = env_maps
    T = int(wb.PHI_END / wb.DT)
    out = {k: [] for k in ("qpos", "qvel", "act", "held", "body", "mug", "palm", "pz", "fc", "feet")}
    m, _ = hs.build("floor")
    robot = wbc.Robot(m)
    d = mujoco.MjData(m)
    stand = None
    for f in files:
        z = np.load(f)
        if not bool(z["success"]) or not z["ok"].all():
            continue
        phi = z["phi"]
        if (np.diff(phi) < -1e-6).any():                 # retried grasps do not map to one clock
            continue
        idx = np.clip(np.searchsorted(phi, np.arange(T) * wb.DT + 1e-6, side="right") - 1, 0, len(phi) - 1)
        Q = z["qpos"]
        palm, mug, pz = [], [], []
        for q in Q[idx]:
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            palm.append(robot.palm(d, "right")[0])
            mug.append(d.xpos[m.body("mug").id].copy())
            pz.append(d.xpos[robot.pelvis, 2])
        d.qpos[:] = Q[0]
        mujoco.mj_kinematics(m, d)
        feet = np.array([d.xpos[robot.foot_bid[s]] for s in ("left", "right")])
        out["feet"].append(feet)
        out["fc"].append(feet[:, :2].mean(0))
        out["qpos"].append(Q[idx][:, qmap])
        out["qvel"].append(z["qvel"][idx][:, vmap])
        a = z["act"][idx].copy()
        out["act"].append(a)
        out["held"].append(z["held"][idx].astype(np.float32))
        out["body"].append(Q[idx][:, robot.body_qadr])
        out["mug"].append(mug)
        out["palm"].append(palm)
        out["pz"].append(pz)
    return {k: np.asarray(v, np.float32) for k, v in out.items()}
