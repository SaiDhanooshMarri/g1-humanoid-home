"""GPU training scenes for picking the named object: one light scene per object kind (wb_mjx.WBEnv), each with the object at its true
size, its named mat and the neighbour that stands within reach. One network can learn from several of these scenes at once.

  obj_mjx.py bank            builds bank_<kind>.npz from the successful demonstrations of the scripted controller
  obj_mjx.py test            runs a few worlds of every scene and compares with the full scene
Concepts used: as in wb_mjx.py; per-world object sizes (domain randomisation).
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = Path(os.environ.get("OBJ_OUT", HERE / "runs" / "objects"))
KINDS = ["mug", "bottle", "box", "can"]


def load_bank(kind):
    B = dict(np.load(OUT / f"bank_{kind}.npz"))
    B["qpos"] = B["qpos"] * np.float32(1e-4)
    return {k: np.float32(v) for k, v in B.items()}


def nominal(kind):
    import obj_task as ot
    lay = ot.layout(KINDS.index(kind))
    for o in lay["objects"]:
        o["r"], o["h"] = ot.SIZE[o["kind"]]
    lay["objects"][1]["kind"] = "can"                   # the neighbour is always a can in the light scene
    lay["objects"][1]["r"], lay["objects"][1]["h"] = ot.SIZE["can"]
    return lay


def make_env(kind, worlds, bank=None, **k):
    import jax
    import jax.numpy as jp
    import obj_task as ot
    import wb_mjx
    import whole_body as wb
    lay = nominal(kind)
    ot.set_layout(lay)

    class ObjEnv(wb_mjx.WBEnv):
        n_obs, n_vobs = ot.N_OBS, wb_mjx.WBEnv.n_vobs + ot.N_EXTRA + 3
        near_ok = 0.05

        def add_objects(self, w):
            class B:
                world = w
            ot._add_object(B, "mug", lay["objects"][0])
            ot._add_object(B, "other1", lay["objects"][1])

        def __init__(self, bank, worlds, **k):
            super().__init__(bank, worlds, **k)
            m = self.m
            self.nbr = m.body("other1").id
            self.gi = {n: m.geom(f"mug_{n}").id for n in ("col", "handle", "cap") if f"mug_{n}" in [m.geom(i).name for i in range(m.ngeom)]}
            self.one = jp.eye(4)[KINDS.index(kind)]

        def sizes(self, r, h):
            """Per-world size of the object to pick, same shapes as in obj_task._add_object."""
            mx, g = self.mx, self.gi
            c = 0.012 if kind == "bottle" else 0.0
            sz = jp.stack([r, r, h]) if kind == "box" else jp.stack([r, h - c, 0.0])
            half = jp.stack([r, r, h - c])
            i = g["col"]
            out = dict(geom_size=mx.geom_size.at[i].set(sz), geom_pos=mx.geom_pos.at[i].set(jp.stack([0.0, 0.0, -c])),
                       geom_rbound=mx.geom_rbound.at[i].set(jp.linalg.norm(half) if kind == "box" else jp.sqrt(r ** 2 + (h - c) ** 2)))
            if "handle" in g:
                out["geom_pos"] = out["geom_pos"].at[g["handle"]].set(jp.stack([0.0, r + 0.012, 0.0]))
            if "cap" in g:
                out["geom_pos"] = out["geom_pos"].at[g["cap"]].set(jp.stack([0.0, 0.0, h - c]))
            if getattr(mx, "geom_aabb", None) is not None and getattr(mx.geom_aabb, "ndim", 0) == 3:
                out["geom_aabb"] = mx.geom_aabb.at[i, 1].set(half)
            return out

        def obs(self, d, s):
            if "goal" not in s:                          # called by the parent's reset, before the extra state exists
                return jp.zeros(self.n_obs)
            y = jp.stack([jp.sin(4 * s["yaw"]), jp.cos(4 * s["yaw"])]) * (kind == "box")
            nb = (d.xpos[self.nbr, :2] + s["nerr"] - d.xpos[self.pelvis, :2]) * 3
            return jp.concatenate([super().obs(d, s), self.one, jp.stack([(s["size"][0] - 0.035) * 150, (s["size"][1] - 0.058) * 40]), y, nb])

        def vobs(self, d, s, o):
            if "goal" not in s:
                return jp.zeros(self.n_vobs)
            return jp.concatenate([super().vobs(d, s, o), (d.xpos[self.nbr] - s["nb0"]) * 10])

        def heading(self, d):
            R = d.xmat[self.mug].reshape(3, 3)
            return jp.arctan2(R[1, 0], R[0, 0])

        def reset(self, key):
            s, _, _ = super().reset(key)
            d, b = s["d"], s["b"]
            k = jax.random.normal(jax.random.fold_in(key, 21), (3,))
            size = self.B["size"][b]
            yerr = k[0] * np.radians(2.0)
            s = {**s, "size": size, "goal": self.B["goal"][b], "yerr": yerr, "yaw": self.B["yaw0"][b] + yerr, "nerr": 0.005 * k[1:3], "nb0": self.B["nb0"][b]}
            s["mdl"] = {**s["mdl"], **self.sizes(size[0], size[1])}
            o = self.obs(d, s)
            return s, o, self.vobs(d, s, o)

        def hook(self, d, s, r, term, info):
            s["yaw"] = jp.where(s["held"] | s["placed"], s["yaw"], self.heading(d) + s["yerr"])
            mv = jp.linalg.norm(d.xpos[self.nbr] - s["nb0"])
            up = d.xmat[self.nbr].reshape(3, 3)[2, 2]
            hit = (mv > 0.05) | (up < 0.95)                # neighbour pushed away or knocked over: the task has failed
            r = r - 0.02 * 1.0 * jp.minimum(mv / 0.03, 1.0) - 3.0 * (hit & ~term) - (hit & info["ok"]) * 12.0
            return s, r, term | hit, {**info, "ok": info["ok"] & ~hit, "hit": hit}

    return ObjEnv(bank if bank is not None else load_bank(kind), worlds, **k)


def _bank(a):
    """One demonstration -> one entry (empty if it was no clean success)."""
    f, maps = a
    import obj_task as ot
    import task_floor
    import wb_mjx
    seed = int(Path(f).stem)
    lay = ot.layout(seed)
    ot.set_layout(lay)
    z = np.load(f)
    if not bool(z["success"]):
        return None
    B = wb_mjx.build_bank([f], maps)
    if not len(B["qpos"]):
        return None
    o, n = lay["objects"][0], lay["objects"][1]
    B["size"] = np.float32([[o["r"], o["h"]]])
    B["goal"] = np.float32([[ot.PLACE_X, ot.PLACES[lay["mat"]], task_floor.SB_TOP + o["h"]]])
    B["yaw0"] = np.float32([o["yaw"]])
    B["nb0"] = np.float32([[*n["xy"], ot.SIZE["can"][1]]])
    B["nb_h"] = np.float32([n["h"]])
    return B


def bank(data="data_teacher", per_kind=int(os.environ.get("BANK_N", "48")), workers=4):
    import g1_wuji as gw
    import home_scene as hs
    import obj_task as ot
    import wb_mjx
    for kind in KINDS:
        if (OUT / f"bank_{kind}.npz").exists():
            continue
        lay = nominal(kind)
        ot.set_layout(lay)

        class B:
            pass

        def add(w):
            B.world = w
            ot._add_object(B, "mug", lay["objects"][0])
            ot._add_object(B, "other1", lay["objects"][1])
        m, F, robot = wb_mjx.light_model(add)
        q, v = [], []
        for j in range(m.njnt):
            f = F.joint(m.joint(j).name)
            nq, nv = (7, 6) if m.jnt_type[j] == 0 else (1, 1)
            q += list(range(f.qposadr[0], f.qposadr[0] + nq))
            v += list(range(f.dofadr[0], f.dofadr[0] + nv))
        jid = [m.joint(j).id for j in gw.BODY_JOINTS]
        maps = (np.array(q), np.array(v), None, None)
        files = [str(f) for f in sorted((OUT / data).glob("[0-9]*.npz")) if not f.name.endswith(".tmp.npz") and int(f.stem) % 4 == KINDS.index(kind)]
        R = []
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for r in ex.map(_bank, [(f, maps) for f in files]):
                if r is not None:
                    R.append(r)
                if len(R) >= per_kind:
                    break
        out = {k: np.concatenate([r[k] for r in R]) for k in R[0]}
        adr = int(m.joint("other1_free").qposadr[0])
        out["qpos"][:, :, adr + 2] += ot.SIZE["can"][1] - out.pop("nb_h")[:, None]       # neighbour stands on the floor with the height of the can
        out["stand"] = hs.stand_qpos(F)[robot.body_qadr].astype(np.float32)
        half = {k: (np.float16(x) if x.ndim == 3 else x) for k, x in out.items()}
        assert np.abs(out["qpos"]).max() < 3.27
        half["qpos"] = np.int16(np.round(out["qpos"] * 1e4))                             # 0.1 mm / 0.1 mrad
        np.savez_compressed(OUT / f"bank_{kind}.tmp.npz", **half)
        os.replace(OUT / f"bank_{kind}.tmp.npz", OUT / f"bank_{kind}.npz")
        print("bank", kind, len(R), "of", len(files), {k: v.shape for k, v in out.items() if k in ("qpos", "act")}, flush=True)


def test(worlds=8, seconds=0.5):
    """Replays the recorded commands of the demonstrations from points of the motion where the object rests, is gripped, carried and put down;
    the light scene must follow the full one. Also checks that the per-world object size really reaches the physics."""
    import jax
    import jax.numpy as jp
    import whole_body as wb
    for kind in KINDS:
        env = make_env(kind, worlds, push=0.0, phys=0.0)
        env.p_start = 0.0
        B = env.B
        reset, step = jax.jit(jax.vmap(env.reset)), jax.jit(jax.vmap(env.step))
        s, o, v = reset(jax.random.split(jax.random.PRNGKey(0), worlds))
        assert o.shape[1] == env.n_obs and v.shape[1] == env.n_vobs, (o.shape, v.shape)
        out = []
        for phi in (0.5, 3.5, 6.5, 9.0, 13.0, 16.5):
            i = int(phi / wb.DT)
            b = jp.arange(worlds) % env.nb
            d = s["d"].replace(qpos=B["qpos"][b, i], qvel=B["qvel"][b, i], ctrl=jax.vmap(env.ctrl)(B["act"][b, i]), qacc_warmstart=jp.zeros_like(s["d"].qacc_warmstart))
            z = {**s, "d": d, "b": b, "phi": jp.full(worlds, phi), "size": B["size"][b], "goal": B["goal"][b], "yaw0": B["yaw0"][b], "nb0": B["nb0"][b],
                 "fc": B["fc"][b], "feet": B["feet"][b], "lvl": jp.zeros(worlds), "pa": B["act"][b, i]}
            z.pop("yaw0")
            z["mdl"] = {**z["mdl"], **jax.vmap(env.sizes)(B["size"][b, 0], B["size"][b, 1])}
            n, bad = int(seconds / wb.DT), jp.zeros(worlds, bool)
            for t in range(n):
                z, o, v, r, term, tout, inf = step(z, B["act"][b, i + t].at[:, 35].set(1.0))
                bad = bad | term
            e = jp.linalg.norm(z["d"].xpos[:, env.mug] - B["mug"][b, i + n], axis=1)
            q = jp.abs(z["d"].qpos[:, env.qa] - B["body"][b, i + n]).max(1)
            out.append(f"{phi}: object {1000 * float(jp.median(e)):.1f}/{1000 * float(e.max()):.1f} mm joints {float(jp.median(q)):.3f} ended {int(bad.sum())} finite {bool(jp.isfinite(o).all())}")
        rest = z["d"].xpos[:, env.mug, 2] - B["goal"][b, 2]
        print("TEST", kind, "| " + " | ".join(out), "| height error at rest mm", np.round(1000 * np.asarray(rest), 1).tolist(), "half heights mm", np.round(1000 * np.asarray(B["size"][b, 1]), 1).tolist(), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "bank":
        bank(workers=int(os.environ.get("BANK_WORKERS", "4")))
    else:
        test()
