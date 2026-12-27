"""Clones the scripted controller into the whole-body network of whole_body.py (DAgger), and evaluates both.

  learn_wb.py collect --it 0 --eps 200          teacher drives, with disturbances; it > 0: the network drives, teacher labels
  learn_wb.py train --it 0                      fits the network on all rounds so far (GPU)
  learn_wb.py loop --rounds 6                   collect + train + validate, resumable
  learn_wb.py eval --who policy --start 90000 --n 100 --push 60 --phys 1 --mode camera
Seeds: training 100000+, development 21000-21999, validation 31000-31999, test 90000-90099 (only for the final table).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = Path(os.environ.get("WB_OUT", HERE / "runs" / "whole_body"))
WARM = None

import numpy as np


def wilson(k, n, z=1.96):
    p, q = k / n, z * z / n
    c, h = (p + q / 2) / (1 + q), z * np.sqrt(p * (1 - p) / n + q / (4 * n)) / (1 + q)
    return [round(float(c - h), 3), round(float(c + h), 3)]


def load(path):
    return {k: v for k, v in np.load(path).items()}


def job(a):
    import whole_body as wb
    try:
        if a["kind"] == "collect":
            P = load(a["pol"]) if a["pol"] else None
            f = Path(a["out"]) / f"{a['seed']}.npz"
            if f.exists():
                return dict(seed=a["seed"], cached=True)
            r, ep = wb.run_teacher(a["seed"], a["jitter"], push=a["push"], phys=a["phys"], noise=a["noise"], policy=P,
                                   beta=a["beta"], mode="noisy", move=a.get("move", 0.0), slip=a.get("slip", 0.0))
            R = {k: np.array(v) for k, v in ep.rec.items() if len(v)}
            tmp = f.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, success=r["success"], **R)
            os.replace(tmp, f)
            return r
        if a["kind"] == "policy":
            return wb.run_policy(load(a["pol"]), a["seed"], a["jitter"], a["mode"], a["push"], a["phys"])[0]
        return wb.run_teacher(a["seed"], a["jitter"], a["mode"], push=a["push"], phys=a["phys"], mode="noisy")[0]
    except Exception as e:
        import traceback
        return dict(seed=a["seed"], success=False, error=repr(e), tb=traceback.format_exc()[-600:])


def pmap(jobs, workers):
    with ProcessPoolExecutor(workers, max_tasks_per_child=25) as ex:
        return list(ex.map(job, jobs))


def summary(R):
    f = lambda k: round(float(np.mean([float(r.get(k, 0) or 0) for r in R])), 3)
    k = sum(bool(r.get("success")) for r in R)
    med = lambda q: round(float(np.median([r[q] for r in R if q in r])), 2) if any(q in r for r in R) else None
    d = [r["dist_to_coaster"] for r in R if r.get("success")]
    return dict(n=len(R), ok=k, ci95=wilson(k, len(R)), lifted=f("lifted"), placed=f("placed"), fell=f("fell"),
                completed=f("completed"), coaster_mm=round(1000 * float(np.median(d)), 1) if d else None, jerk=med("jerk"),
                tau=med("tau_max"), qd=med("qd_max"), foot_mm=med("foot_move_mm"), time=med("sim_time"),
                errors=sum("error" in r for r in R), err=next((r["tb"] for r in R if "tb" in r), None))


def dataset(its):
    O, A = [], []
    for i in its:
        for f in sorted((OUT / f"data{i}").glob("[0-9]*.npz")):
            if f.name.endswith(".tmp.npz"):
                continue
            z = np.load(f)
            ok = z["ok"] & (np.abs(z["obs"][:, 29:58]).max(1) < 0.6)      # drop the thrashing of a fall (> 6 rad/s)
            O.append(z["obs"][ok])
            A.append(z["act"][ok])
    return np.concatenate(O), np.concatenate(A)


def wb_noise():
    """Sensor-like noise on the network input while cloning. Without it the clone reads its targets off the current joint
    angles ("the target is where I am"), which takes the stiffness out of the servos and lets small errors grow."""
    n = [(29, 0.03), (29, 0.06), (3, 0.01), (3, 0.03), (3, 0.03), (2, 0.05), (1, 0.03), (3, 0.015), (6, 0.015), (3, 0.03),
         (3, 0.015), (3, 0.02), (5, 0.03), (20, 0.02), (2, 0.0), (10, 0.0), (3, 0.08), (2, 0.1), (1, 0.1)]
    return np.concatenate([np.full(k, s) for k, s in n])


def train(it, steps, width=512, init=None, only=False, noise=1.0, name=None):
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.40")
    import jax
    import jax.numpy as jp
    import optax
    O, A = dataset([it] if only else range(it + 1))
    mu, sd = O.mean(0), np.maximum(O.std(0), 0.02)
    a_mu, a_sd = A.mean(0), np.maximum(A.std(0), 0.03)
    X = jp.asarray(np.clip((O - mu) / sd, -8, 8), jp.float32)
    Y = jp.asarray(A, jp.float32)
    # error scale of each output: 1.5 cm-level arm accuracy needs about 0.01-0.02 rad
    scale = jp.asarray(np.r_[np.full(29, 0.03), np.full(5, 0.08), 0.1, 0.5], jp.float32)
    sizes = [X.shape[1], width, width, 256, A.shape[1]]
    k = jax.random.PRNGKey(it)
    P = []
    for i, (n, m) in enumerate(zip(sizes[:-1], sizes[1:])):
        k, k1 = jax.random.split(k)
        P.append((jax.random.normal(k1, (n, m)) * (0.1 if i == 3 else 1.0) / np.sqrt(n), jp.zeros(m)))
    if init is not None:            # warm start: keep the old scaling so that the weights stay valid
        z = load(init)
        P = [(jp.asarray(z[f"w{i}"]), jp.asarray(z[f"b{i}"])) for i in range(4)]
        mu, sd, a_mu, a_sd = z["mu"], z["sd"], z["a_mu"], z["a_sd"]
        X = jp.asarray(np.clip((O - mu) / sd, -8, 8), jp.float32)
    am, asd = jp.asarray(a_mu, jp.float32), jp.asarray(a_sd, jp.float32)

    def net(P, x):
        for i, (w, b) in enumerate(P):
            x = x @ w + b
            if i < 3:
                x = jax.nn.elu(x)
        return x * asd + am

    nz = jp.asarray(np.maximum(noise * wb_noise() / sd, 0.02), jp.float32)

    def loss(P, x, y, k):
        x = x + nz * jax.random.normal(k, x.shape)
        e = (net(P, x) - y) / scale
        return jp.where(jp.abs(e) < 1, 0.5 * e ** 2, jp.abs(e) - 0.5).mean()

    tx = optax.adamw(optax.cosine_decay_schedule(8e-4, steps, 0.02), weight_decay=1e-5)

    @jax.jit
    def many(P, op, k):
        def f(c, k):
            P, op = c
            k1, k2 = jax.random.split(k)
            i = jax.random.randint(k1, (4096,), 0, X.shape[0])
            l, g = jax.value_and_grad(loss)(P, X[i], Y[i], k2)
            up, op = tx.update(g, op, P)
            return (optax.apply_updates(P, up), op), l
        (P, op), l = jax.lax.scan(f, (P, op), jax.random.split(k, 1000))
        return P, op, l.mean()
    op = tx.init(P)
    for j in range(steps // 1000):
        k, k1 = jax.random.split(k)
        P, op, l = many(P, op, k1)
    e = np.abs(np.asarray(net(P, X[:100000]) - Y[:100000])).mean(0)
    out = dict(mu=mu, sd=sd, a_mu=a_mu, a_sd=a_sd, layers=4)
    for i, (w, b) in enumerate(P):
        out[f"w{i}"], out[f"b{i}"] = np.asarray(w), np.asarray(b)
    out = {q: np.asarray(v, np.float32) if q != "layers" else v for q, v in out.items()}
    np.savez(OUT / f"{name or f'policy_{it}'}.npz", **out)
    return dict(samples=len(O), loss=round(float(l), 4), body_mrad=round(1000 * float(e[:29].mean()), 1),
                arm_mrad=round(1000 * float(e[22:29].mean()), 1), close=round(float(e[29:34].mean()), 3), clock=round(float(e[35]), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["collect", "train", "loop", "eval"])
    ap.add_argument("--it", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--eps", type=int, default=160)
    ap.add_argument("--eps0", type=int, default=240)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--jitter", type=float, default=0.10)
    ap.add_argument("--push", type=float, default=0.0)
    ap.add_argument("--phys", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.012)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--who", default="policy")
    ap.add_argument("--mode", default="noisy")
    ap.add_argument("--pol", default="")
    ap.add_argument("--start", type=int, default=31000)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--tag", default="")
    ap.add_argument("--teacher", type=int, default=0, help="collect with the teacher driving all the time")
    ap.add_argument("--clean", type=int, default=0, help="collect without pushes (demonstrations for the PPO reward)")
    ap.add_argument("--only", type=int, default=0)
    ap.add_argument("--in_noise", type=float, default=1.0)
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    def say(*x):
        line = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(line, flush=True)
        open(OUT / "log.txt", "a").write(line + "\n")

    def evaluate(who, pol, start, n, push, phys, mode, jitter, tag=""):
        R = pmap([dict(kind=who, pol=str(pol), seed=start + i, jitter=jitter, push=push, phys=phys, mode=mode) for i in range(n)], a.workers)
        S = summary(R)
        f = OUT / f"eval_{who}_{start}_p{push:g}_r{phys:g}_j{jitter:g}_{mode}{tag}.json"
        f.write_text(json.dumps(dict(summary=S, pol=str(pol), runs=R), default=lambda o: o.item()))
        say("EVAL", who, Path(str(pol)).stem, f"push {push:g} N phys {phys:g} jitter {jitter:g} {mode} seeds {start}+{n}", S)
        return S

    def collect(it, eps):
        d = OUT / f"data{it}"
        d.mkdir(exist_ok=True)
        rng = np.random.default_rng(it)
        J = []
        for i in range(eps):
            pert = i % 4 if not a.clean else i % 2     # a quarter each: clean, random physics, pushes, both
            J.append(dict(kind="collect", out=str(d), seed=100000 + 1000 * it + i, jitter=a.jitter, pol=str(OUT / f"policy_{it - 1}.npz") if it and not a.teacher else "",
                          beta=0.0 if it > 1 else 0.3, push=(a.push * rng.uniform(0.3, 1.0)) if pert >= 2 else 0.0,
                          phys=1.0 if pert in (1, 3) else 0.0, noise=a.noise * (i % 3 > 0), move=rng.uniform(0.02, 0.05) * (i % 10 in (3, 7, 8)) * (it > 0),
                          slip=rng.uniform(2, 6) * (i % 10 in (1, 5)) * (it > 0)))
        t = time.time()
        R = pmap(J, a.workers)
        R = [r for r in R if "cached" not in r] or [dict(success=False)]
        say("collect", it, summary(R), f"{(time.time() - t) / 60:.1f} min")

    if a.stage == "collect":
        collect(a.it, a.eps)
    elif a.stage == "train":
        say("train", a.it, train(a.it, a.steps, only=bool(a.only), noise=a.in_noise, name=a.name or None))
    elif a.stage == "eval":
        evaluate(a.who, a.pol or OUT / "policy.npz", a.start, a.n, a.push, a.phys, a.mode, a.jitter, a.tag)
    else:
        for it in range(a.rounds):
            if (OUT / f"DONE{it}").exists():
                continue
            collect(it, a.eps if it else a.eps0)
            # a fresh process for the GPU part, so that the memory is given back afterwards
            import subprocess
            subprocess.run([sys.executable, __file__, "train", "--it", str(it), "--steps", str(a.steps)], check=True)
            evaluate("policy", OUT / f"policy_{it}.npz", 31000, 48, 0.0, 0.0, "noisy", 0.04)
            evaluate("policy", OUT / f"policy_{it}.npz", 31000, 48, a.push, 1.0, "noisy", a.jitter)
            (OUT / f"DONE{it}").touch()


if __name__ == "__main__":
    main()
