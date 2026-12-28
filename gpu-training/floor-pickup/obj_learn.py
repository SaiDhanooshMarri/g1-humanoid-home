"""Picking the named object: teacher check, demonstrations, DAgger, and the comparison "one policy for all objects" against
"one policy per object". Every stage appends one line per episode and skips what is already there, so it can be restarted.

  obj_learn.py run --who teacher|shared|single|mugppo --start 22000 --n 48 --tag dev [--pol_round 3]     evaluate
  obj_learn.py collect --arm shared|single --it 1                                                  the network drives, the teacher labels
  obj_learn.py fit --arm shared|single --it 1 [--kind bottle]                                      fit on all rounds so far (CPU or GPU)
  obj_learn.py pick                                                                                best round of each arm on validation
  obj_learn.py table --tag test
Seeds: training 200000+, development 22000-22999, validation 32000-32095, test 93000-93399 (100 per object, fixed before training).
Both arms get the same number of episodes in total: the shared network learns from all of them, each single network from a quarter.

Concepts used: DAgger (Ross, Gordon, Bagnell); disturbance injection (Laskey et al.); multi-task against single-task imitation.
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
OUT = Path(os.environ.get("OBJ_OUT", HERE / "runs" / "objects"))
KINDS = ["mug", "bottle", "box", "can"]

import numpy as np

from learn_wb import load, wb_noise, wilson


def pol_path(arm, it, kind):
    if arm.startswith(("try", "ppo")):                # fits made only to find out what helps
        return OUT / "pol" / f"{arm}_{it}.npz"
    if arm == "mugppo":                      # the finished mug policy, unchanged, on all objects (baseline)
        return HERE / "runs" / "mug_policy.npz"
    return OUT / "pol" / (f"shared_{it}.npz" if arm == "shared" else f"single_{kind}_{it}.npz")


def job(a):
    try:
        import obj_task as ot
        t = time.time()
        P = load(a["pol"]) if a.get("pol") else None
        if a["do"] == "collect":
            f = Path(a["out"])
            if f.exists():
                return dict(seed=a["seed"], cached=True)
            r, ep = ot.run("teacher", a["seed"], policy=P, beta=a["beta"], push=a["push"], phys=a["phys"], noise=a["noise"], own_clock=1)
            keep = ["obs", "act", "phi", "phi_t", "ok"] + (["qpos", "qvel", "held"] if P is None else [])
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez_compressed(tmp, success=r["success"], **{k: np.array(ep.rec[k]) for k in keep})
            os.replace(tmp, f)
        else:
            r, ep = ot.run(a["who"], a["seed"], P=P, push=a["push"], phys=a["phys"])
        r["wall"] = round(time.time() - t, 1)
        return {**r, "seed": a["seed"]}
    except Exception as e:
        import traceback
        return dict(seed=a["seed"], kind=KINDS[a["seed"] % 4], success=False, error=repr(e), tb=traceback.format_exc()[-500:])


def pmap(jobs, workers, sink=None):
    out = []
    with ProcessPoolExecutor(workers, max_tasks_per_child=20) as ex:
        for r in ex.map(job, jobs):
            out.append(r)
            if sink:
                with open(sink, "a") as f:
                    f.write(json.dumps(r, default=lambda o: o.item()) + "\n")
    return out


def rows(f):
    R = {}
    if Path(f).exists():
        for l in open(f):
            try:
                r = json.loads(l)
                if "error" not in r:
                    R[r["seed"]] = r
            except json.JSONDecodeError:
                pass
    return R


def summary(R):
    k = sum(bool(r.get("success")) for r in R)
    f = lambda q: sum(bool(r.get(q)) for r in R)
    med = lambda q: round(float(np.median([r[q] for r in R if q in r] or [0])), 1)
    d = [1000 * r["dist_to_coaster"] for r in R if r.get("success")]
    return dict(n=len(R), ok=k, ci95=wilson(k, max(len(R), 1)), placed=f("placed"), on_mat=f("on_mat"), fell=f("fell"),
                others_hit=sum(not r.get("others_ok", True) for r in R), mm=round(float(np.median(d)), 1) if d else None,
                time=med("sim_time"), jerk=med("jerk"), foot=med("foot_move_mm"), wall=med("wall"), err=sum("error" in r for r in R))


def by_kind(R):
    return {**{k: summary([r for r in R if r.get("kind") == k]) for k in KINDS}, "all": summary(R)}


def say(*x):
    line = time.strftime("%d %H:%M:%S ") + " ".join(str(v) for v in x)
    print(line, flush=True)
    with open(OUT / "log.txt", "a") as f:
        f.write(line + "\n")


def short(S):
    return " ".join(f"{k} {v['ok']}/{v['n']}" for k, v in S.items()) + f" | fell {S['all']['fell']} others {S['all']['others_hit']} err {S['all']['err']} mm {S['all']['mm']} jerk {S['all']['jerk']} wall {S['all']['wall']}"


def evaluate(who, start, n, tag, it, push, phys, workers):
    name = who if who == "teacher" else f"{who}{it}"
    f = OUT / "ev" / f"{tag}_{name}.jsonl"
    have = rows(f)
    J = []
    for s in range(start, start + n):
        if s not in have:
            J.append(dict(do="eval", who="teacher" if who == "teacher" else "policy", seed=s, push=push, phys=phys,
                          pol=None if who == "teacher" else str(pol_path(who, it, KINDS[s % 4]))))
    pmap(J, workers, f)
    S = by_kind([r for s, r in rows(f).items() if start <= s < start + n])
    (OUT / "ev" / f"{tag}_{name}.json").write_text(json.dumps(S, indent=1))
    say("EVAL", tag, name, short(S))
    return S


def val_scores(arm):
    c = {}
    for f in (OUT / "ev").glob(f"val_{arm}[0-9]*.json"):
        c[int(f.stem.split(arm)[1])] = json.loads(f.read_text())["all"]["ok"]
    return c


def best_round(arm):
    c = val_scores(arm)
    return max(c, key=lambda i: (c[i], -i))


def collect(arm, it, eps, push, workers):
    """Round 0: the teacher drives (shared by both arms). Later rounds: each arm collects with its own best network so far, which
    drives alone from start to end and runs its own clock. (Before, the clock came from the teacher even while the network drove, and
    the two took turns every second: 210 falls in 384 episodes.)"""
    d = OUT / f"data_{'teacher' if it == 0 else f'{arm}_{it}'}"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([it, arm == "single"])
    f = OUT / "ev" / f"driver_{arm}_{it}.json"                # which network drove: the same one if the round has to be recorded again
    drv = None if not it else json.loads(f.read_text()) if f.exists() else best_round(arm)
    f.write_text(json.dumps(drv))
    base = 200000 + 10000 * it + (5000 if arm == "single" and it else 0)
    J = []
    for i in range(eps):
        u = rng.uniform(0.3, 1.0)
        J.append(dict(do="collect", out=str(d / f"{base + i}.npz"), seed=base + i, beta=0.0,
                      pol=str(pol_path(arm, drv, KINDS[(base + i) % 4])) if it else None,
                      push=push * u if (i // 4) % 4 == 3 else 0.0, phys=1.0 if (i // 4) % 4 in (1, 3) else 0.0, noise=0.003 * ((i // 4) % 3 > 0) * (it == 0)))      # 0.012 rad was too much for the teacher (32 of 320 ok, 134 of 160 without)
    t = time.time()
    R = pmap([j for j in J if not Path(j["out"]).exists()], workers)
    if R:
        say("COLLECT", arm, it, short(by_kind(R)), f"{(time.time() - t) / 60:.0f} min", next((r["tb"] for r in R if "tb" in r), ""))


def usable(z, student):
    """Rows whose teacher label can be trusted. The teacher follows its own plan; once the robot is no longer where that plan
    has it, the label leads back to a place the robot has left. So an episode driven by the network counts only up to the first of:
    label more than 0.12 rad (rms) from the measured joints, the two motion clocks more than 0.3 s apart, teacher's clock running
    backwards (it tries the grasp again),
    trunk or pelvis on the way down (1 s before a fall). Everything after that point is dropped, not only the bad rows."""
    ok = z["ok"] & (np.abs(z["obs"][:, 29:58]).max(1) < 0.6)
    if not student:
        return ok
    e = np.sqrt(((z["act"][:, :29] - z["obs"][:, :29]) ** 2).mean(1))
    n = len(ok)
    cut = [n]
    for bad in (e > 0.12, z["act"][:, 35] < -0.5, np.abs(z["phi"] - z["phi_t"]) > 0.3):
        i = np.flatnonzero(bad)
        if len(i):
            cut.append(max(0, i[0] - 20))                   # the drift starts a little earlier
    i = np.flatnonzero(~z["ok"])
    if len(i):
        cut.append(max(0, i[0] - 100))
    ok = ok.copy()
    ok[min(cut):] = False
    return ok


def fit(arm, it, kind, steps, threads, scratch=False, filt=True, rounds=None, name=""):
    import torch
    out = OUT / "pol" / f"{name}_0.npz" if name else pol_path(arm, it, kind)
    if out.exists():
        return
    torch.set_num_threads(threads)
    dev = "cuda" if torch.cuda.is_available() and os.environ.get("OBJ_GPU") == "1" else "cpu"
    O, A = [], []
    for i in (range(it + 1) if rounds is None else rounds):
        for f in sorted((OUT / f"data_{'teacher' if i == 0 else f'{arm}_{i}'}").glob("[0-9]*.npz")):
            if f.name.endswith(".tmp.npz") or (arm == "single" and KINDS[int(f.stem) % 4] != kind):
                continue
            z = np.load(f)
            ok = usable(z, i > 0 and filt)
            if ok.sum() < 50:
                continue
            if i == 0 and not z["success"]:
                continue                                                    # a demonstration has to show the task done
            O.append(z["obs"][ok])
            A.append(z["act"][ok])
    n_ep, O, A = len(O), np.concatenate(O), np.concatenate(A)
    mu, sd = O.mean(0), np.maximum(O.std(0), 0.02)
    a_mu, a_sd = A.mean(0), np.maximum(A.std(0), 0.03)
    T = lambda x: torch.tensor(np.asarray(x, np.float32), device=dev)
    X, Y = T(np.clip((O - mu) / sd, -8, 8)), T(A)
    scale = T(np.r_[np.full(29, 0.03), np.full(5, 0.08), 0.1, 0.5])
    nz = T(np.maximum(np.r_[wb_noise(), np.zeros(6), 0.05, 0.05, 0.02, 0.02] / sd, 0.02))
    am, asd = T(a_mu), T(a_sd)
    torch.manual_seed(it)
    sizes = [X.shape[1], 512, 512, 256, Y.shape[1]]
    W = [(torch.randn(n, m, device=dev) * (0.1 if i == 3 else 1.0) / n ** 0.5) for i, (n, m) in enumerate(zip(sizes[:-1], sizes[1:]))]
    B = [torch.zeros(m, device=dev) for m in sizes[1:]]
    ck, j0 = out.with_suffix(".ck.pt"), 0
    warm = None if scratch or not it else pol_path(arm, best_round(arm), kind)         # start from the best round, keep its scaling
    if warm is not None and warm.exists():
        z = load(warm)
        W, B = [T(z[f"w{i}"]) for i in range(4)], [T(z[f"b{i}"]) for i in range(4)]
        mu, sd, a_mu, a_sd = z["mu"], z["sd"], z["a_mu"], z["a_sd"]
        X, am, asd = T(np.clip((O - mu) / sd, -8, 8)), T(a_mu), T(a_sd)
    P = [p.requires_grad_() for p in W + B]
    opt = torch.optim.AdamW(P, lr=8e-4, weight_decay=1e-5)
    if ck.exists():
        c = torch.load(ck, map_location=dev)
        j0 = c["j"]
        opt.load_state_dict(c["opt"])
        with torch.no_grad():
            for p, q in zip(P, c["P"]):
                p.copy_(q)

    def net(x):
        for i in range(4):
            x = x @ P[i] + P[4 + i]
            if i < 3:
                x = torch.nn.functional.elu(x)
        return x * asd + am

    t, tot = time.time(), 0.0
    for j in range(j0, steps):
        for g in opt.param_groups:
            g["lr"] = 8e-4 * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * j / steps)))
        i = torch.randint(0, len(X), (2048,), device=dev)
        x = X[i]
        l = torch.nn.functional.smooth_l1_loss(net(x + nz * torch.randn_like(x)) / scale, Y[i] / scale)
        opt.zero_grad(set_to_none=True)
        l.backward()
        opt.step()
        tot = 0.999 * tot + 0.001 * l.item() if tot else l.item()
        if j % 2000 == 1999:
            torch.save(dict(j=j + 1, opt=opt.state_dict(), P=[p.detach() for p in P]), str(ck) + ".tmp")
            os.replace(str(ck) + ".tmp", ck)
    with torch.no_grad():
        e = (net(X[:200000]) - Y[:200000]).abs().mean(0).cpu().numpy()
    r = dict(mu=mu, sd=sd, a_mu=a_mu, a_sd=a_sd)
    for i in range(4):
        r[f"w{i}"], r[f"b{i}"] = P[i].detach().cpu().numpy(), P[4 + i].detach().cpu().numpy()
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, layers=4, **{k: np.asarray(v, np.float32) for k, v in r.items()})
    os.replace(tmp, out)
    ck.unlink(missing_ok=True)
    say("FIT", name or arm, it, kind or "all", f"{n_ep} episodes {len(O)} rows loss {tot:.4f} arm {1000 * e[22:29].mean():.1f} mrad {(time.time() - t) / 60:.0f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "collect", "fit", "pick", "table", "more"])
    ap.add_argument("--who", default="teacher")
    ap.add_argument("--arm", default="shared")
    ap.add_argument("--kind", default="")
    ap.add_argument("--it", type=int, default=0)
    ap.add_argument("--start", type=int, default=22000)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--eps", type=int, default=240)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--push", type=float, default=0.0)
    ap.add_argument("--phys", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--scratch", type=int, default=0)
    ap.add_argument("--filt", type=int, default=1)
    ap.add_argument("--rounds", default="", help="use only these rounds, e.g. 0")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    for q in ("ev", "pol"):
        (OUT / q).mkdir(parents=True, exist_ok=True)
    if a.stage == "run":
        it = a.it
        if a.it < 0:                                                        # the round chosen on validation
            it = json.loads((OUT / "chosen.json").read_text())[a.who]
        evaluate(a.who, a.start, a.n, a.tag, it, a.push, a.phys, a.workers)
    elif a.stage == "collect":
        collect(a.arm, a.it, a.eps, a.push, a.workers)
    elif a.stage == "fit":
        fit(a.arm, a.it, a.kind, a.steps, a.workers, bool(a.scratch), bool(a.filt), [int(x) for x in a.rounds.split(",")] if a.rounds else None, a.name)
    elif a.stage == "pick":
        best = {}
        for arm in ("shared", "single"):
            best[arm] = best_round(arm)
            say("PICK", arm, "round", best[arm], "validation", val_scores(arm))
        (OUT / "chosen.json").write_text(json.dumps(best))
    elif a.stage == "more":                                                 # exit code 0: another round is worth it
        c = val_scores(a.arm)                                               # stop rule: more than 10 of 96 below the best so far, or two rounds without a new best
        last, best = max(c), best_round(a.arm)
        stop = c[last] < c[best] - 10 or last - best >= 2
        say("RULE", a.arm, "rounds", dict(sorted(c.items())), "best", best, "-> stop, keep the best" if stop else "-> go on")
        sys.exit(1 if stop else 0)
    else:
        T = {f.stem.split("_", 1)[1]: json.loads(f.read_text()) for f in sorted((OUT / "ev").glob(f"{a.tag}_*.json"))}
        (OUT / f"table_{a.tag}.json").write_text(json.dumps(T, indent=1))
        for k, v in T.items():
            print(k, short(v))
            print("   ", {q: x["ci95"] for q, x in v.items()})


if __name__ == "__main__":
    main()
