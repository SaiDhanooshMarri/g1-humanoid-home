"""Can the PPO policy move more smoothly without new training? Development starts 22400-22543 only (never the test starts).
Variants: earlier snapshots, a weaker correction, the mean of several snapshots, a low-pass filter on the correction network.
  obj_smooth.py [--n 144] [--workers 8]      restartable; table at the end
Concepts used: weight averaging of snapshots (Izmailov et al.); first-order low-pass filter.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import obj_learn as ol
import obj_task as ot
import whole_body as wb

PPO = ol.OUT / "ppo" / "shared"
RES = ol.OUT / "smooth"
V = {"u300": dict(u=300), "u500": dict(u=500), "u1000": dict(u=1000), "u2000": dict(u=2000), "u3800": dict(u=3800),
     "u3800 x0.7": dict(u=3800, scale=0.7), "mean 3000-4800": dict(u=range(3000, 4801, 200)),
     "u3800 filter 0.3": dict(u=3800, a=0.3), "u3800 filter 0.15": dict(u=3800, a=0.15)}


def policy(v):
    u = v["u"]
    Z = [dict(np.load(PPO / f"u{i}.npz")) for i in (u if isinstance(u, range) else [u])]
    P = Z[0]
    for k in [f"{c}{i}" for c in "rc" for i in range(3)]:
        P[k] = np.mean([z[k] for z in Z], 0)
    P["r_scale"] = P["r_scale"] * v.get("scale", 1.0)
    return P


base_mlp = wb.mlp


def one(j):
    name, seed = j
    v = V[name]
    P, st = policy(v), {}

    def mlp(Q, x):
        if "a" not in v:
            return base_mlp(Q, x)
        b = base_mlp({k: q for k, q in Q.items() if k != "r_scale"}, x)
        c = base_mlp(Q, x) - b
        st["y"] = c if "y" not in st else st["y"] + v["a"] * (c - st["y"])
        return b + st["y"]
    wb.mlp = mlp
    try:
        r, _ = ot.run("policy", seed, P=P, phys=1.0)
        return name, {**r, "seed": seed}
    except Exception as e:
        return name, dict(seed=seed, success=False, kind=ol.KINDS[seed % 4], error=repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=144)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    S = range(22400, 22400 + a.n)
    for name in V:
        f = RES / (name.replace(" ", "_") + ".jsonl")
        t, have = time.time(), ol.rows(f)
        with ProcessPoolExecutor(a.workers, max_tasks_per_child=20) as ex:
            for _, r in ex.map(one, [(name, s) for s in S if s not in have]):
                with open(f, "a") as g:
                    g.write(json.dumps(r, default=lambda o: o.item()) + "\n")
        R = [r for s, r in ol.rows(f).items() if s in S]
        ol.say("SMOOTH", f"{name:18s}", ol.short(ol.by_kind(R)), f"{(time.time() - t) / 60:.0f} min")
    print("SMOOTH_END")


if __name__ == "__main__":
    main()
