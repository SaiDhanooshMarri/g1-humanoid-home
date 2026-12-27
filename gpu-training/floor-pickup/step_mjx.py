"""GPU training scene for recovery steps: wb_mjx.WBEnv with a gated recovery phase after pushes.

After a push that opens the gate, tracking of joints and feet is relaxed; the reward asks for the capture point over the feet, a calm
upright body, a short clean swing and feet that stay put after landing. Sliding, hopping, hard landings and more than two steps cost.
The motion clock may pause meanwhile. With the gate closed the pick-up reward counts as before.
Concepts used: capture point; foot air-time reward (Rudin et al.); push curriculum; reference state initialisation (DeepMimic).
"""
import jax
import jax.numpy as jp
import numpy as np
from mujoco import mjx

import step_common as sc
import wb_mjx
import whole_body as wb
from wb_mjx import SUB, TOP_Z


class StepEnv(wb_mjx.WBEnv):
    n_obs = sc.N_BASE + sc.N_EXTRA
    n_vobs = wb_mjx.WBEnv.n_vobs + sc.N_EXTRA + 6
    train = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        m = self.m
        self.fg = np.array([[g for g in range(m.ngeom) if m.geom_bodyid[g] == b] for b in self.feet])
        self.fr = float(m.geom_size[self.fg[0, 0], 0])

    def soles(self, d):
        R = d.xmat[self.feet].reshape(2, 3, 3)
        return d.xpos[self.feet] + R[:, :, 0] * sc.AHEAD, d.geom_xpos[self.fg][:, :, 2].min(1) - self.fr

    def obs(self, d, s):
        if "h" not in s:                       # called by the parent's reset, before the extra state exists
            return jp.zeros(self.n_obs)
        f, z = self.soles(d)
        com = d.subtree_com[self.root]
        base = super().obs(d, {**s, "fc": d.xpos[self.feet][:, :2].mean(0)})
        out, _, cp = sc.support(jp, com[:2], s["v"], f[:, :2], com[2])
        return jp.concatenate([base, sc.extra(jp, s["h"], out, cp, s["v"], f[:, :2], z, d.xpos[self.pelvis])])

    def vobs(self, d, s, o):
        if "h" not in s:
            return jp.zeros(self.n_vobs)
        return jp.concatenate([super().vobs(d, s, o), s["pf"] / 100 * (s["pl"] > 0), jp.stack([jp.clip(s["since"] / 100, 0, 4), s["steps"].astype(float)]), s["air"] * 3])

    def reset(self, key):
        s, _, _ = super().reset(key)
        d = s["d"]
        f, _ = self.soles(d)
        if self.train:                         # most worlds get full-range pushes; a tenth none, to keep the normal motion
            s["lvl"] = (jax.random.uniform(jax.random.fold_in(key, 3)) > 0.1).astype(float)
        s = {**s, "h": jp.zeros(()), "v": d.qvel[:2] * 1.0, "cm": d.subtree_com[self.root, :2], "fp": f, "air": jp.zeros(2), "since": jp.array(1000, jp.int32),
             "steps": jp.zeros((), jp.int32), "pm": jp.array(float(self.push)), "latch": d.xpos[self.feet]}
        o = self.obs(d, s)
        return s, o, self.vobs(d, s, o)

    def step(self, s, a):
        d, pa = s["d"], s["pa"]
        key, k1, k2, k3 = jax.random.split(s["rng"], 4)
        a = a.at[:29].set(jp.clip(self.stand + a[:29], self.lo - 0.15, self.hi + 0.15) - self.stand)
        hit = ((jax.random.uniform(k1) < wb.DT / 5.0) | (s["k"] == s["kp"])) & (s["pl"] <= 0)
        ang, mag = jax.random.uniform(k2) * 2 * jp.pi, jax.random.uniform(k3, minval=0.5 if self.train else 0.6) * s["pm"]
        if self.train:                         # practice: 60 % of the pushes within 40 degrees of straight ahead or back
            u4 = jax.random.uniform(jax.random.fold_in(k2, 1), (3,))
            ang = jp.where(u4[0] < 0.6, (u4[1] < 0.5) * jp.pi + (2 * u4[2] - 1) * 0.7, ang)
        pl = jp.where(hit, 15, s["pl"] - 1)
        pf = jp.where(pl == 15, s["lvl"] * mag * jp.stack([jp.cos(ang), jp.sin(ang)]), s["pf"])
        pushed = hit & (s["lvl"] > 0)
        since = jp.where(pushed, 0, jp.minimum(s["since"] + 1, 5000))
        steps = jp.where(pushed, 0, s["steps"])
        xf = jp.zeros_like(d.xfrc_applied).at[self.torso, :2].set(pf * (pl > 0))
        mx = self.mx.replace(**s["mdl"])
        d = d.replace(ctrl=self.ctrl(a), xfrc_applied=xf)
        d = jax.lax.scan(lambda x, _: (mjx.step(mx, x), None), d, None, SUB)[0]
        rate = jp.clip(a[35], -wb.RATE_MAX, wb.RATE_MAX)
        com = d.subtree_com[self.root]
        v = (com[:2] - s["cm"]) / wb.DT
        f, z = self.soles(d)
        fv = (f - s["fp"]) / wb.DT
        out, _, cp = sc.support(jp, com[:2], v, f[:, :2], com[2])
        h0 = s["h"]
        h = sc.gate(jp, h0, out)
        s = {**s, "phi": jp.clip(s["phi"] + rate * wb.DT, 0, wb.PHI_END), "k": s["k"] + 1, "rng": key, "pa": a, "pl": pl, "pf": pf,
             "since": since, "cm": com[:2], "v": v, "fp": f, "h": h}
        s = self.sense(d, s)
        s["d"] = d
        rf = self.ref(s)
        q, x, (p, R) = d.qpos[self.qa], d.xpos[self.mug], self.palm(d)
        t = self.touch(d)
        up = d.xmat[self.mug].reshape(3, 3)[2, 2]
        lean = d.xmat[self.torso].reshape(3, 3)[2, 2]
        e_q, e_m, e_p = jp.sum((q - rf["body"]) ** 2), jp.linalg.norm(x - rf["mug"]), jp.linalg.norm(p - rf["palm"])
        # recovery phase: opens with the gate after a push, over after 2.5 s
        win = jp.clip((250 - since) / 130, 0, 1)
        y = win * jp.minimum(1.0, 2 * h)
        # feet
        con = z < 0.004
        speed = jp.linalg.norm(fv[:, :2], axis=1)
        slide = jp.sum(con * jp.minimum(speed, 1.5))
        down = con & (s["air"] > 0.08)                                  # a foot lands after a real swing
        good = down & (s["air"] > 0.14) & (s["air"] < 0.55) & (s["steps"] < 2) & (y > 0.2)
        steps = steps + down.sum()
        impact = jp.sum(down * jp.maximum(-fv[:, 2] - 0.4, 0))
        air = jp.where(con, 0.0, s["air"] + wb.DT)
        hop = (~con).all()
        settled = con.all() & (speed.max() < 0.05) & (since > 60)
        latch = jp.where(settled, d.xpos[self.feet], s["latch"])          # new standing place: from now on stay there
        fmove = jp.linalg.norm(d.xpos[self.feet] - latch, axis=1).max()
        narrow = jp.maximum(0.15 - (f[0, 1] - f[1, 1]), 0)
        s = {**s, "steps": steps, "air": air, "latch": latch}
        c2 = com[:2] - d.xpos[self.feet][:, :2].mean(0)
        tau = jp.abs(d.actuator_force[self.act]) / self.frc
        near = jp.linalg.norm(x[:2] - jp.asarray(wb.COASTER3[:2]))
        mug = 1.5 * jp.exp(-e_m ** 2 / 0.04 ** 2) + 0.5 * jp.exp(-e_m / 0.012) + 0.5 * up
        go = 0.1 + 0.9 * jp.clip(rate, 0, 1)
        task = go * (jp.exp(-e_q) + jp.exp(-e_p ** 2 / 0.05 ** 2) + mug + 0.5 * jp.exp(-jp.sum(c2 ** 2) / 0.06 ** 2) + 0.5 * jp.exp(-fmove / 0.03))
        swing = jp.where(con[::-1], jp.clip(z / 0.04, 0, 1), 0).max()     # one foot lifted while the other stands
        rec = (0.3 + 1.0 * jp.exp(-jp.maximum(out, 0) ** 2 / 0.08 ** 2) + 0.5 * jp.exp(-jp.sum(v ** 2) / 0.25 ** 2) + 0.4 * jp.exp(-(d.xpos[self.pelvis, 2] - rf["pz"]) ** 2 / 0.08 ** 2)
               + 0.4 * jp.exp(-jp.sum(d.qvel[3:6] ** 2) / 1.5 ** 2) + 0.6 * swing * (out > 0.0) + 0.6 * mug)        # always less than the task pays (4.7 < 5.5)
        da = a[:29] - pa[:29]
        pen = (1.5 * slide + 40.0 * jp.sum(da ** 2) + 0.002 * jp.sum(jp.abs(d.qvel[self.va])) + 2.0 * jp.sum(jp.maximum(tau - 0.8, 0))
               + 0.3 * jp.maximum(rate - 1.3, 0) + 0.05 * jp.maximum(t.max() - 15, 0) + 1.0 * hop + 15 * narrow + (1 - y) * 1.0 * (~con).any())
        pos = (1 - y) * task + y * rec
        r = 0.02 * (pos - jp.minimum(pen, 0.6 * pos)) + 1.0 * (good * jp.exp(-jp.maximum(out, 0) / 0.05)).sum() - 0.25 * (down & ~good).sum() - 0.5 * impact
        fell = (d.xpos[self.pelvis, 2] < 0.2) | (lean < 0.2) | ((s["phi"] > 10.6) & (lean < 0.6))
        bad = ~jp.isfinite(d.qpos).all() | ~jp.isfinite(d.qvel).all()
        lost, far = e_m > 0.16 + 0.2 * win * (since < 250), e_q > 6.0 + 4.0 * win
        s["end"] = jp.where(s["phi"] >= wb.PHI_END - 0.05, s["end"] + 1, 0)
        fin = s["end"] >= 50
        ok = fin & (lean > 0.9) & (d.xpos[self.pelvis, 2] > 0.6) & (jp.abs(x[2] - TOP_Z) < 0.02) & (up > 0.95) & (near < 0.06) & (t < 0.05).all()
        dead = fell | bad | lost | far
        r = r + 8.0 * ok + 4.0 * ok * jp.exp(-near / 0.02) - 5.0 * dead
        o = self.obs(d, s)
        i = dict(fin=fin, placed=(jp.abs(x[2] - TOP_Z) < 0.02) & (near < 0.06), free=(t < 0.05).all(), far=far, ok=ok, fell=fell | bad, lost=lost,
                 surv=since == 200, fail=dead & (since < 200), good=good.sum(), down=down.sum(), hop=hop, slide=slide, h=h, quiet=since > 400, rate=rate, y=y)
        return s, jp.nan_to_num(o), jp.nan_to_num(self.vobs(d, s, o)), jp.nan_to_num(r), dead | fin, s["k"] >= self.k_max, i
