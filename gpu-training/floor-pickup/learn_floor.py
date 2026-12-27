"""Learned stage for the floor pick: a DAgger student over the touch-guided expert.

The student replaces the expert's reach / final-alignment / grasp-timing logic (the part that
needed visual-servo corrections). At 10 Hz it sees
    mug position and palm position in the pelvis frame, palm orientation (6D), the 5 right-hand
    touch values, pelvis height, time in the phase
and outputs a palm displacement command (3) plus a "close the hand now" logit. Whole-body IK,
balance, touch-driven finger closing, lift test, stand-up and placing stay with the expert stack.

Labels come from the expert: a* = clip(0.6 (p_grasp - p_palm), +-2.5 cm) added to the palm command, close* = |p_grasp - p_palm| < 8 mm.
DAgger: iteration 0 is pure expert (beta = 1), then beta = 0.5^i mixing, aggregate, retrain.
Every iteration's policy is scored on validation seeds (30000+); the best one is kept and only that one is
tested: student alone (beta = 0) vs expert on held-out seeds (--test_start, default 60000) with +-4 cm mug jitter.
Note: "rollouts" in the log are training episodes with action noise and mixing, not a measure of the expert.

Usage (restartable, every stage caches to runs/learn_floor/):
    learn_floor.py all --iters 4 --eps 24 --eval 20 --workers 8
Concepts used: DART noise injection (Laskey et al.); DAgger (Ross, Gordon, Bagnell 2011); behaviour cloning with an MLP; tactile input
for grasp timing.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if os.name == "posix":          # software rendering for the head camera; must be set before mujoco is imported
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("LEARN_OUT", HERE / "runs" / "learn_floor"))
OBS_DIM, ACT_DIM = 3 + 3 + 6 + 5 + 1 + 1 + 2, 4
MAX_T = 3.0
NOISE = float(os.environ.get("DART_NOISE", "0.3"))
SAFE_LEAD = float(os.environ.get("SAFE_LEAD", "0.04"))     # max command lead over the measured palm (m)
SAFE_Z = float(os.environ.get("SAFE_Z", "0.10"))           # lowest palm command (m): mug rim is at 0.10


# ------------------------------------------------------------------ tiny numpy MLP for rollouts
def mlp_forward(params, x):
    h = x
    n = len(params) // 2
    for i in range(n):
        h = h @ params[2 * i] + params[2 * i + 1]
        if i < n - 1:
            h = np.tanh(h)
    return h


def make_obs(ep, t_phase):
    d, r = ep.d, ep.r
    pel = d.xpos[r.pelvis]
    Rp = d.xmat[r.pelvis].reshape(3, 3)
    mug = ep.obj("mug")[0]
    palm, Rh = r.palm(d, "right")
    Rl = Rp.T @ Rh
    return np.concatenate([Rp.T @ (mug - pel), Rp.T @ (palm - pel), Rl[:, 0], Rl[:, 1],
                           np.clip(r.touch(d, "right"), 0, 20) / 10.0, [pel[2]], [t_phase / MAX_T],
                           # balance cue (P1X): measured centre of mass relative to the feet centre, in dm
                           (d.subtree_com[1, :2] - ep.foot_c) * 10.0]).astype(np.float32)


def expert_label(ep, pT):
    palm, _ = ep.r.palm(ep.d, "right")
    err = pT - palm
    # funnel: stay above the mug until the open hand is centred, so no finger lands on the rim
    lat = float(np.linalg.norm(err[:2]))
    err = err + np.array([0, 0, np.clip(2.5 * (lat - 0.010), 0, 0.06)])
    a = np.clip(0.6 * err, -0.025, 0.025)
    close = float(np.linalg.norm(err) < 0.008)      # funnel is zero here (lat < 8 mm)
    return np.r_[a / 0.025, close].astype(np.float32)


class Reach:
    """reach_ctrl hook for task_floor.run: mixes expert and student, records (obs, expert label)."""

    def __init__(self, params, beta, norm, rng, noise=None):
        self.noise = NOISE if noise is None else noise
        self.params, self.beta, self.norm, self.rng = params, beta, norm, rng
        self.data = []

    def __call__(self, ep, target_fn):
        t0 = ep.d.time
        while ep.d.time - t0 < MAX_T:
            pT, RT = target_fn()
            o = make_obs(ep, ep.d.time - t0)
            lab = expert_label(ep, pT)
            self.data.append((o, lab))
            if self.params is None or self.rng.random() < self.beta:
                act = lab.copy()
                if self.params is None or self.beta < 1.0:   # DART-style noise on executed expert actions
                    act[:3] = np.clip(act[:3] + self.rng.normal(0, self.noise, 3), -1, 1)
                close = lab[3] > 0.5
            else:
                mu, sd = self.norm
                out = mlp_forward(self.params, (o - mu) / sd)
                act = np.r_[np.tanh(out[:3]), out[3]]
                close = out[3] > 0.0
            if close:
                break
            pc, _ = ep.cmd["hands"]["right"]     # integrate on the command (removes arm sag)
            nxt = pc + act[:3] * 0.025
            # safety envelope (P1X), identical for expert and student: the command may lead the measured
            # palm by at most 4 cm (no wind-up into the floor or the knee) and stays above the mug rim
            palm, _ = ep.r.palm(ep.d, "right")
            lead = nxt - palm
            n = np.linalg.norm(lead)
            if n > SAFE_LEAD:
                nxt = palm + lead * SAFE_LEAD / n
            nxt[2] = max(nxt[2], SAFE_Z)
            ep.move(0.1, hands={"right": (nxt, RT)})


def rollout(args):
    seed, jitter, params, beta, norm, record, sense = args
    sys.path.insert(0, str(HERE))
    os.environ.setdefault("GRASP_TRIES", "3")     # same as the expert evaluation
    import task_floor
    rc = Reach(params, beta, norm, np.random.default_rng(seed + 7))
    try:
        res, _ = task_floor.run(seed=seed, jitter=jitter, out=None, video=False, verbose=False,
                                reach_ctrl=rc if params is not None or record else None, sense=sense or None)
    except Exception as e:
        res = dict(seed=seed, success=False, error=repr(e))
    return res, (rc.data if record else [])


def train(D, epochs=300, hidden=128, seed=0):
    import torch
    torch.manual_seed(seed)
    X = np.stack([o for o, _ in D])
    Y = np.stack([y for _, y in D])
    mu, sd = X.mean(0), X.std(0) + 1e-3
    Xt = torch.tensor((X - mu) / sd)
    Yt = torch.tensor(Y)
    net = torch.nn.Sequential(torch.nn.Linear(OBS_DIM, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, hidden),
                              torch.nn.Tanh(), torch.nn.Linear(hidden, ACT_DIM))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0))
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]
            out = net(Xt[b])
            loss = ((torch.tanh(out[:, :3]) - Yt[b, :3]) ** 2).mean() + 0.3 * bce(out[:, 3], Yt[b, 3])
            opt.zero_grad()
            loss.backward()
            opt.step()
    params = []
    for layer in net:
        if isinstance(layer, torch.nn.Linear):
            params += [layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy()]
    return params, (mu, sd), float(loss)


def wilson(k, n, z=1.96):
    """95 % Wilson interval of a success rate."""
    p, q = k / n, z * z / n
    c, h = (p + q / 2) / (1 + q), z * np.sqrt(p * (1 - p) / n + q / (4 * n)) / (1 + q)
    return [round(float(c - h), 3), round(float(c + h), 3)]


def pmap(jobs, workers):
    with ProcessPoolExecutor(workers, max_tasks_per_child=20) as ex:
        return list(ex.map(rollout, jobs))


def summarize(results):
    keys = ["success", "grasp", "placed", "fell", "attempts"]      # an episode with an error counts as a failure
    k = sum(bool(r.get("success")) for r in results)
    d = [r["dist_to_coaster"] for r in results if r.get("success")]
    return {q: round(float(np.mean([float(r.get(q, 0) or 0) for r in results])), 3) for q in keys} | \
        dict(n=len(results), ok=k, ci95=wilson(k, len(results)), on_coaster=sum(x < 0.025 for x in d),
             median_coaster_mm=round(1000 * float(np.median(d)), 1) if d else None,
             errors=sum("error" in r for r in results))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "eval", "video"])
    ap.add_argument("--seed", type=int, default=50001)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--eps", type=int, default=24)
    ap.add_argument("--eval", type=int, default=20)
    ap.add_argument("--val", type=int, default=24)
    ap.add_argument("--test_start", type=int, default=60000)
    ap.add_argument("--sense", default="", choices=["", "exact", "camera"],
                    help="mug pose: simulator everywhere (default), simulator until the grasp, or head camera")
    ap.add_argument("--look", type=float, default=0.0, help="video: strength of the random look (0 = default room)")
    ap.add_argument("--tag", default="", help="suffix of the eval files (several test sets)")
    ap.add_argument("--jitter", type=float, default=0.04)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "log.txt"

    def say(*x):
        line = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x)
        print(line, flush=True)
        with open(log, "a") as f:
            f.write(line + "\n")

    data_f, pol_f = OUT / "dataset.pkl", OUT / "policy.pkl"
    state_f = OUT / "state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else dict(iter=0, history=[])
    D = pickle.loads(data_f.read_bytes()) if data_f.exists() else []
    params, norm = (pickle.loads(pol_f.read_bytes()) if pol_f.exists() else (None, None))
    if a.stage == "video":      # one student episode with qpos log, for render.py
        sys.path.insert(0, str(HERE))
        import task_floor
        rc = Reach(params, 0.0, norm, np.random.default_rng(0))
        res, ep = task_floor.run(seed=a.seed, jitter=a.jitter, out=str(OUT / f"student_seed{a.seed}.json"),
                                video=True, verbose=True, reach_ctrl=rc, sense=a.sense or None, look=a.look, keep=a.sense == "camera")
        if a.sense == "camera":
            S = ep.percep.shots
            np.savez_compressed(OUT / f"student_seed{a.seed}.cam.npz", t=[s[0] for s in S], rgb=[s[1] for s in S],
                                z=[s[2] for s in S], uv=[s[3] for s in S], b=[s[4] for s in S], looking=[s[5] for s in S],
                                est=np.array(ep.percep.log))
        say("video run", json.dumps(res))
        return
    if a.stage == "all":
        while state["iter"] < a.iters:
            i = state["iter"]
            beta = 1.0 if i == 0 else 0.5 ** i
            seeds = [10000 + 1000 * i + k for k in range(a.eps)]
            t = time.time()
            out = pmap([(s, a.jitter, params if i > 0 else None, beta, norm, True, a.sense) for s in seeds], a.workers)
            for _, dat in out:
                D += dat
            summ = summarize([r for r, _ in out])
            params, norm, loss = train(D)
            data_f.write_bytes(pickle.dumps(D))
            vr = pmap([(30000 + k, a.jitter, params, 0.0, norm, False, a.sense) for k in range(a.val)], a.workers)
            val = summarize([r for r, _ in vr])
            (OUT / f"policy_{i}.pkl").write_bytes(pickle.dumps((params, norm)))
            pol_f.write_bytes(pickle.dumps((params, norm)))         # the latest one drives the next rollouts
            state["history"].append(dict(iter=i, beta=beta, samples=len(D), rollout=summ, val=val, loss=loss,
                                         minutes=round((time.time() - t) / 60, 1)))
            state["iter"] = i + 1
            state_f.write_text(json.dumps(state, indent=1))
            say("iter", i, "beta", beta, "samples", len(D), "rollouts", summ, "VAL", val, "loss", round(loss, 4))
        # keep the policy with the best validation success (ties: fewer attempts, then the later one)
        best = max(state["history"], key=lambda h: (h["val"]["ok"], -h["val"]["attempts"], h["iter"]))["iter"]
        state["best"] = best
        state_f.write_text(json.dumps(state, indent=1))
        pol_f.write_bytes((OUT / f"policy_{best}.pkl").read_bytes())
        params, norm = pickle.loads(pol_f.read_bytes())
        say("selected on validation: iter", best)
    # evaluation: student alone vs expert alone, same held-out seeds
    seeds = [a.test_start + k for k in range(a.eval)]
    ev = {}
    for name, p, beta in (("expert", None, 1.0), ("student", params, 0.0)):
        f = OUT / f"eval_{name}{a.tag}.json"
        if f.exists():
            ev[name] = json.loads(f.read_text())
            continue
        out = pmap([(s, a.jitter, p, beta, norm, False, a.sense) for s in seeds], a.workers)
        ev[name] = dict(summary=summarize([r for r, _ in out]), runs=[r for r, _ in out])
        f.write_text(json.dumps(ev[name]))
        say("eval", name, ev[name]["summary"])
    (OUT / f"summary{a.tag}.json").write_text(json.dumps(dict(dagger=state["history"],
                                                      eval={k: v["summary"] for k, v in ev.items()},
                                                      jitter=a.jitter, test_seeds=[seeds[0], seeds[-1]],
                                                      selected_iter=state.get("best")), indent=1))
    say("RESULT", json.dumps({k: v["summary"] for k, v in ev.items()}))


if __name__ == "__main__":
    main()
