"""Fair comparison of controllers on the floor pick-up: same seeds, head camera, random physics, disturbances and success rule.

  compare_floor.py run --start 90000 --n 100 --methods scripted,dagger,ppo,planner,planner_ppo --conds none,push,moved,slip
  compare_floor.py table

Methods
  scripted     the hand-written controller (whole-body IK), with its built-in retries before the lift
  dagger       the same controller with the learned reach-and-close student (imitation, DAgger); the rest is scripted
  clone        one network for the whole body, imitation only
  ppo          the same network after reinforcement learning (PPO); nothing scripted
  planner      rule-based planner over the scripted skills (not a language model)
  planner_ppo  the same rules over the PPO network
Disturbances: push = two torso pushes of 0.15 s at fixed random times; moved = the mug is moved when the hand comes near it;
slip = slippery fingers and a tug on the mug in the air. Every episode notes whether its disturbance really happened.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = Path(os.environ.get("CMP_OUT", HERE / "runs" / "compare_floor"))
METHODS = ["scripted", "dagger", "clone", "ppo", "planner", "planner_ppo"]
CONDS = dict(none={}, push=dict(push=120.0), moved=dict(move=0.04), slip=dict(slip=float(os.environ.get("SLIP_N", "5"))))


def episode(method, cond, seed, jitter=0.04, phys=1.0, video=False, **extra):
    import numpy as np
    import perception
    import whole_body as wb
    perception.Perception.JUMP = 0.025             # everybody notices a moved mug the same way
    k = dict(phys=phys, video=video, **CONDS[cond], **extra)
    W = lambda n: {q: v for q, v in np.load(os.environ[n]).items()}
    if method == "scripted":
        return wb.run_teacher(seed, jitter, "camera", **k)
    if method == "dagger":
        from learn_floor import Reach
        par, norm = pickle.loads(Path(os.environ["DAGGER_PKL"]).read_bytes())
        return wb.run_teacher(seed, jitter, "camera", reach=Reach(par, 0.0, norm, np.random.default_rng(seed + 7)), **k)
    if method in ("ppo", "clone"):
        return wb.run_policy(W("PPO_NPZ" if method == "ppo" else "CLONE_NPZ"), seed, jitter, "camera", t_max=60.0, **k)
    import planner_floor as pf
    if method == "planner":
        return pf.run(seed, jitter, "camera", **k)
    return pf.run_learned(W("PPO_NPZ"), seed, jitter, "camera", **k)


def fired(cond, r):
    e = r.get("events", {})
    return dict(none=True, push=e.get("push", 0) >= 30, moved=e.get("moved_mm", 0) > 15, slip=e.get("slip_mm", 0) >= 10)[cond]


def job(a):
    m, c, s, jitter, phys = a
    try:
        r = episode(m, c, s, jitter, phys)[0]
    except Exception as e:
        import traceback
        r = dict(success=False, error=repr(e), tb=traceback.format_exc()[-500:])
    return dict(r, method=m, cond=c, seed=s, fired=fired(c, r))


def table(R):
    import numpy as np
    from learn_wb import wilson
    med = lambda X, q: round(float(np.median([r[q] for r in X if q in r])), 1) if any(q in r for r in X) else None
    T = []
    for c in CONDS:
        for m in METHODS:
            X = [r for r in R if r["method"] == m and r["cond"] == c]
            if X:
                k = sum(bool(r["success"]) for r in X)
                T.append(dict(cond=c, method=m, n=len(X), ok=k, ci95=wilson(k, len(X)), fell=sum(bool(r.get("fell")) for r in X),
                              fired=sum(r["fired"] for r in X), time_s=med([r for r in X if r["success"]], "sim_time"), jerk=med(X, "jerk"),
                              foot_mm=med(X, "foot_move_mm"), coaster_mm=round(1000 * float(np.median([r["dist_to_coaster"] for r in X if r["success"]])), 1) if k else None,
                              slip_mm=med([dict(s=r["events"]["slip_mm"]) for r in X if c == "slip" and "events" in r and r["fired"]], "s"),
                              errors=sum("error" in r for r in X)))
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "table", "fix"])
    ap.add_argument("--start", type=int, default=21400)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--methods", default="scripted,dagger,ppo,planner,planner_ppo")
    ap.add_argument("--conds", default="none,push,moved,slip")
    ap.add_argument("--jitter", type=float, default=0.04)
    ap.add_argument("--phys", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="dev")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{a.name}.jsonl"
    R = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    if a.stage == "fix":
        # episodes recorded before the standing check: repeat the successes in which the robot was pushed or its feet moved
        X = [r for r in R if r["success"] and "standing" not in r and (r["cond"] == "push" or r["foot_move_mm"] > 30)]
        print("repeat", len(X), "of", len(R), flush=True)
        with ProcessPoolExecutor(a.workers, max_tasks_per_child=25) as ex:
            N = list(ex.map(job, [(r["method"], r["cond"], r["seed"], a.jitter, a.phys) for r in X]))
        same = sum(n.get("success_old") == r["success"] and abs(n["foot_move_mm"] - r["foot_move_mm"]) < 0.2 for n, r in zip(N, X))
        print("repeated exactly:", same, "; old success but not standing:", sum(bool(n.get("success_old")) and not n["success"] for n in N), flush=True)
        N = {(r["method"], r["cond"], r["seed"]): r for r in N}
        R = [N.get((r["method"], r["cond"], r["seed"]), r) for r in R]
        tmp = f.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, default=lambda o: o.item()) + "\n" for r in R))
        os.replace(tmp, f)
    if a.stage == "run":
        have = {(r["method"], r["cond"], r["seed"]) for r in R}
        J = [(m, c, a.start + i, a.jitter, a.phys) for i in range(a.n) for c in a.conds.split(",") for m in a.methods.split(",")]
        J = [j for j in J if j[:3] not in have]
        t = time.time()
        with ProcessPoolExecutor(a.workers, max_tasks_per_child=25) as ex, open(f, "a") as fh:
            for i, q in enumerate(as_completed([ex.submit(job, j) for j in J])):
                R.append(q.result())
                fh.write(json.dumps(R[-1], default=lambda o: o.item()) + "\n")
                fh.flush()
                if i % 50 == 49:
                    print(i + 1, "of", len(J), round((time.time() - t) / 60, 1), "min", flush=True)
    T = table(R)
    (OUT / f"{a.name}_table.json").write_text(json.dumps(T, indent=1))
    for t in T:
        print("##", json.dumps(t), flush=True)
    err = next((r["tb"] for r in R if "tb" in r), None)
    if err:
        print("## first error", err)


if __name__ == "__main__":
    main()
