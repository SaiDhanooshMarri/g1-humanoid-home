"""Full-scene evaluation of the recovery-step policy, with foot measurements for every controller.

  step_eval.py run  --pol FILE --name val --start 31000 --n 48 --conds push --sense noisy      one line per episode, finished ones are skipped
  step_eval.py table --name test            step_eval.py film --name test --pol FILE
Seeds: validation 31000-31047; held-out test 91000-91099 (fixed on 24 December, before any training of this policy).
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mujoco
import numpy as np

import step_common as sc
import whole_body as wb

OUT = Path(os.environ.get("WB_OUT", Path(__file__).resolve().parent / "runs" / "whole_body")) / "step"
wb.mlp = sc.mlp


class StepEpisode(wb.WBEpisode):
    """The full scene, with the inputs of the recovery network and a log of what the feet do."""

    def __init__(self, *a, **k):
        self.fs = None
        super().__init__(*a, **k)
        m = self.m
        self.fb = [self.r.foot_bid[s] for s in ("left", "right")]
        self.fg = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and m.geom_contype[g]] for b in self.fb]
        self.fr = m.geom_size[self.fg[0][0], 0]
        self.side = {g: i for i, G in enumerate(self.fg) for g in G}
        self.weight = 9.81 * m.body_subtreemass[self.r.pelvis]
        f, _ = self.soles()
        self.h, self.cm, self.fs = 0.0, self.d.subtree_com[1, :2].copy(), dict(prev=f, air=[0.0, 0.0], slide=0.0, swings=[], hop=0.0, peak=0.0, gate=0, t=[])

    def soles(self):
        d = self.d
        return (np.array([d.xpos[b] + d.xmat[b].reshape(3, 3)[:, 0] * sc.AHEAD for b in self.fb]),
                np.array([d.geom_xpos[G, 2].min() - self.fr for G in self.fg]))

    def observe(self):
        P = self.c["policy"]
        if P is None or "q0" not in P:
            return super().observe()
        d = self.d
        f, z = self.soles()
        com = d.subtree_com[1].copy()
        v = (com[:2] - self.cm) / wb.DT
        self.cm = com[:2].copy()
        out, _, cp = sc.support(np, com[:2], v, f[:, :2], com[2])
        self.h = float(sc.gate(np, self.h, out))
        self.fs["gate"] += self.h > 0.5
        keep, self.foot_c = self.foot_c, np.mean([d.xpos[b][:2] for b in self.fb], 0)
        o = super().observe()
        self.foot_c = keep
        return np.r_[o, sc.extra(np, self.h, out, cp, v, f[:, :2], z, d.xpos[self.r.pelvis])].astype(np.float32)

    def _measure(self):
        super()._measure()
        s, d = self.fs, self.d
        if s is None or self.fell:
            return
        f, z = self.soles()
        con = z < 0.004
        F = np.zeros(6)
        load = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in self.side or c.geom2 in self.side:
                mujoco.mj_contactForce(self.m, d, i, F)
                load += F[0]
        s["peak"] = max(s["peak"], load / self.weight)
        for i in range(2):
            if con[i]:
                s["slide"] += float(np.linalg.norm(f[i, :2] - s["prev"][i, :2]))
                if s["air"][i] > 0.08:
                    s["swings"].append(round(s["air"][i], 2))
                    s["t"].append(round(d.time, 2))
                s["air"][i] = 0.0
            else:
                s["air"][i] += wb.DT
        s["hop"] += wb.DT * (not con.any())
        s["prev"] = f


wb.WBEpisode = StepEpisode


def episode(P, seed, cond, sense, who="policy", video=False):
    k = dict(push=120.0 if cond == "push" else 0.0, phys=1.0, video=video)
    if who == "scripted":
        r, ep = wb.run_teacher(seed, 0.04, "camera" if sense == "camera" else "exact", **k)
    else:
        r, ep = wb.run_policy(P, seed, 0.04, sense, t_max=60.0, **k)
    s = ep.fs
    r.update(steps=len(s["swings"]), swing_s=s["swings"], step_t=s["t"], slide_mm=round(1000 * s["slide"], 1), hop_s=round(s["hop"], 2),
             peak_load=round(s["peak"], 2), gate_s=round(s["gate"] * wb.DT, 2), pushes=[[round(float(p[0]), 2), round(float(np.hypot(*p[1][:2]))), round(float(np.degrees(np.arctan2(p[1][1], p[1][0]))))] for p in ep.push])
    return r, ep


def job(a):
    pol, seed, cond, sense, who, label = a
    if sense == "camera":
        import perception
        perception.Perception.JUMP = 0.025
    try:
        P = dict(np.load(pol)) if pol else None
        r = episode(P, seed, cond, sense, who)[0]
    except Exception as e:
        import traceback
        r = dict(success=False, error=repr(e), tb=traceback.format_exc()[-600:])
    return dict(r, seed=seed, cond=cond, method=label)


def wilson(k, n, z=1.96):
    p, q = k / n, z * z / n
    c, h = (p + q / 2) / (1 + q), z * np.sqrt(p * (1 - p) / n + q / (4 * n)) / (1 + q)
    return [round(100 * float(c - h)), round(100 * float(c + h))]


def table(R):
    T = []
    for c in ("none", "push"):
        for m in sorted({r["method"] for r in R}):
            X = [r for r in R if r["method"] == m and r["cond"] == c]
            if not X:
                continue
            ok = [r for r in X if r["success"]]
            med = lambda q, Y: round(float(np.median([r[q] for r in Y if q in r])), 2) if any(q in r for r in Y) else None
            st = [r["steps"] for r in ok]
            T.append(dict(cond=c, method=m, n=len(X), ok=len(ok), ci95=wilson(len(ok), len(X)), fell=sum(bool(r.get("fell")) for r in X),
                          tipped=sum(not r.get("standing", False) and not r.get("fell") for r in X), ok_with_step=sum(s > 0 for s in st), ok_1_or_2_steps=sum(1 <= s <= 2 for s in st),
                          ok_more_than_4=sum(s > 4 for s in st), swing_s=round(float(np.median([a for r in ok for a in r["swing_s"]] or [0])), 2), slide_mm=med("slide_mm", ok), hop_s=med("hop_s", ok),
                          peak_load=med("peak_load", ok), jerk=med("jerk", ok), time_s=med("sim_time", ok), errors=sum("error" in r for r in X)))
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "table", "film"])
    ap.add_argument("--pol", default="")
    ap.add_argument("--who", default="policy")
    ap.add_argument("--label", default="step")
    ap.add_argument("--name", default="val")
    ap.add_argument("--start", type=int, default=31000)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--conds", default="push")
    ap.add_argument("--sense", default="noisy")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{a.name}.jsonl"
    R = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    if a.stage == "run":
        have = {(r["method"], r["cond"], r["seed"]) for r in R}
        J = [(a.pol, a.start + i, c, a.sense, a.who, a.label) for i in range(a.n) for c in a.conds.split(",") if (a.label, c, a.start + i) not in have]
        with ProcessPoolExecutor(a.workers, max_tasks_per_child=25) as ex, open(f, "a") as fh:
            for q in as_completed([ex.submit(job, j) for j in J]):
                R.append(q.result())
                fh.write(json.dumps(R[-1], default=lambda o: o.item()) + "\n")
                fh.flush()
    if a.stage == "film":
        # typical case by rule: the first push start that the policy survives with a step and the policy without steps does not
        import film_floor as ff
        B = {r["seed"]: r["success"] for r in R if r["method"] == "ppo" and r["cond"] == "push"}
        S = [r for r in R if r["method"] == "step" and r["cond"] == "push" and r["success"] and r["steps"] > 0]
        S = sorted(S, key=lambda r: (B.get(r["seed"], False), r["seed"]))
        if not S:
            print("no success with a step: no film")
            return
        s = S[0]["seed"]
        import perception
        perception.Perception.JUMP = 0.025
        r, ep = episode(dict(np.load(a.pol)), s, "push", "camera", video=True)
        ff.FILM.mkdir(parents=True, exist_ok=True)
        ff.NAMES["step"] = "PPO with recovery steps"
        meta = dict(method="step", cond="push", seed=s, success=bool(r["success"]), fell=bool(r["fell"]), placed=bool(r["placed"]), standing=bool(r["standing"]),
                    ev=dict(push=[float(p[0] + ep.t0) for p in ep.push]), plan=[], time=r["sim_time"])
        np.savez_compressed(ff.FILM / f"push_step_{s}.npz", q=np.array(ep.frames, np.float32), touch=np.array(ep.touch_log, np.float32), meta=json.dumps(meta))
        n = len(ep.frames)
        parts = []
        with ProcessPoolExecutor(a.workers) as ex:
            J = [("step", "push", s, [int(i) for i in p], str(ff.FILM / f"part_step_{j:03d}.mp4")) for j, p in enumerate(np.array_split(np.arange(n), 8))]
            parts = list(ex.map(ff.solo_chunk, J))
        lst = OUT / "parts.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in parts))
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(ff.FILM / "p1y_floor_step_push.mp4")], check=True)
        for p in parts:
            Path(p).unlink()
        print("saved film, seed", s, "steps", r["steps"], "success", r["success"])
        return
    T = table(R)
    (OUT / f"{a.name}_table.json").write_text(json.dumps(T, indent=1))
    for t in T:
        print("##", json.dumps(t), flush=True)
    e = next((r["tb"] for r in R if "tb" in r), None)
    if e:
        print("## first error", e)


if __name__ == "__main__":
    main()
