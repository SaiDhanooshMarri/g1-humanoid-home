"""PPO for recovery steps on top of the trained pick-up policy (see step_common, step_mjx). Restartable; checkpoint every 50 updates.

Concepts used: PPO with GAE and a KL-adaptive step size (Schulman et al.); asymmetric critic; push curriculum; residual policy.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("WB_OUT", HERE / "runs" / "whole_body"))
STD0 = np.r_[np.full(12, 0.0040), np.full(3, 0.0040), np.full(7, 0.006), np.full(7, 0.007), np.full(5, 0.04), 0.02, 0.10]
RHO = 0.92          # exploration noise is smooth over about 0.1 s (--rho): white noise at 100 Hz on stiff legs shakes the feet loose


def pack(x, kind):
    return x if kind == "raw" else np.float16(x) if kind == "half" else np.float16(np.sqrt(x))


def unpack(x, kind):
    return x if kind != "root" else np.float32(x) ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train"])
    ap.add_argument("--data", nargs="*", default=["data0"])
    ap.add_argument("--init", default="policy_0.npz")
    ap.add_argument("--out", default="ppo")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--res", type=int, default=1, help="1: the start policy is kept and a second network, whose output is scaled to the noise, is trained and added")
    ap.add_argument("--noise", type=float, default=1.0, help="exploration noise relative to STD0")
    ap.add_argument("--foot", type=float, default=0.03, help="foot movement (m) at which the reward for still feet fades")
    ap.add_argument("--leg", type=float, default=0.0, help="noise of legs and waist relative to STD0 (0: as --noise)")
    ap.add_argument("--rho", type=float, default=0.92, help="smoothness of the exploration noise of body joints per 10 ms")
    ap.add_argument("--first", type=float, default=0.0, help="share of worlds that are pushed soon after a reset")
    ap.add_argument("--k_max", type=int, default=3200, help="episode length in training (10 ms steps)")
    ap.add_argument("--leg_rec", type=float, default=0.05, help="extra leg noise (rad) while the recovery gate is open")
    ap.add_argument("--push0", type=float, default=80.0)
    ap.add_argument("--push_max", type=float, default=135.0)
    ap.add_argument("--lr_min", type=float, default=2e-5)
    ap.add_argument("--T", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--mb", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl", type=float, default=0.012)
    ap.add_argument("--warm", type=int, default=100, help="first updates that train only the value network")
    ap.add_argument("--bc", type=float, default=0.3)
    ap.add_argument("--bc_half", type=float, default=500, help="updates after which the imitation weight has halved")
    ap.add_argument("--track", type=float, default=1.0)
    ap.add_argument("--track_end", type=float, default=0.3)
    ap.add_argument("--fade", type=float, default=600)
    ap.add_argument("--push", type=float, default=120.0)
    ap.add_argument("--max_min", type=float, default=120)
    ap.add_argument("--max_u", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.res = 1
    import jax
    import jax.numpy as jp
    import optax
    import learn_wb
    import wb_mjx
    N, T = a.envs, a.T
    import step_common as sc
    import step_mjx
    env = step_mjx.StepEnv(dict(np.load(OUT / "bank.npz")), N, push=a.push, foot=a.foot)
    env.first, env.k_max = a.first, a.k_max
    RHO = jp.asarray(np.r_[np.full(29, a.rho), np.full(env.n_act - 29, 0.92)], jp.float32)
    Z = dict(np.load(a.init if os.path.isabs(a.init) else OUT / a.init))
    nl = int(Z["layers"])
    mu0, sd0, am, asd = (jp.asarray(Z[k], jp.float32) for k in ("mu", "sd", "a_mu", "a_sd"))
    std0 = jp.asarray(STD0 * np.r_[np.full(15, a.leg or a.noise), np.full(env.n_act - 15, a.noise)], jp.float32)
    vsz = [env.n_vobs, 512, 512, 256, 1]
    k = jax.random.PRNGKey(a.seed)
    par = dict(pi=[(jp.asarray(Z[f"w{i}"]), jp.asarray(Z[f"b{i}"])) for i in range(nl)], ls=jp.zeros(env.n_act), v=[])
    for i, (n, m) in enumerate(zip(vsz[:-1], vsz[1:])):
        k, k1 = jax.random.split(k)
        par["v"].append((jax.random.normal(k1, (n, m)) * (0.01 if i == 3 else 1) / np.sqrt(n), jp.zeros(m)))

    base = [(jp.asarray(Z[f"w{i}"]), jp.asarray(Z[f"b{i}"])) for i in range(nl)]
    rsc, qsc = jp.asarray(Z["r_scale"]), jp.asarray(sc.R_SCALE)
    par["pi"] = dict(r=[(jp.asarray(Z[f"r{i}"]), jp.asarray(Z[f"c{i}"])) for i in range(3)], q=[])
    rs = [env.n_obs, 256, 256, env.n_act]
    for i, (n, m) in enumerate(zip(rs[:-1], rs[1:])):
        k, k1 = jax.random.split(k)
        par["pi"]["q"].append((jax.random.normal(k1, (n, m)) * (0.0 if i == 2 else 1.0) / np.sqrt(n), jp.zeros(m)))
    NB = sc.N_BASE
    # more exploration while the recovery gate is open: slow and large in the legs
    rec0 = jp.asarray(np.r_[np.tile([1.0, 0.8, 0.5, 3.0, 0.7, 0.6], 2) * a.leg_rec, np.full(3, 0.02), np.full(14, 0.012), np.zeros(6), 0.15], jp.float32)

    def mlp(L, x):
        for i, (w, b) in enumerate(L):
            x = x @ w + b
            if i < len(L) - 1:
                x = jax.nn.elu(x)
        return x

    MX, UM = jp.asarray(sc.MIX).T, jp.asarray(sc.UNMIX).T
    mix = lambda u: u @ MX

    def pi(p, o):
        x = jp.clip((o[..., :NB] - mu0) / sd0, -8, 8)
        # in mixed coordinates (see step_common.MIX); mix() turns them into joint targets
        return ((mlp(base, x) * asd + am + mlp(p["pi"]["r"], x / 2) * rsc) @ UM
                + o[..., NB:NB + 1] * mlp(p["pi"]["q"], jp.concatenate([x / 2, o[..., NB:]], -1)) * qsc)
    std = lambda p, o: jp.sqrt(1 - RHO ** 2) * (std0 + o[..., NB:NB + 1] * rec0) * jp.exp(jp.clip(p["ls"], -1.6, 0.7))
    val = lambda p, v, st: mlp(p["v"], jp.clip((v - st[0]) / jp.sqrt(st[1] + 1e-4), -8, 8))[..., 0]
    logp = lambda p, o, mu, act: (-0.5 * ((act - mu) / std(p, o)) ** 2 - jp.log(std(p, o))).sum(-1)
    vreset, vstep = jax.vmap(env.reset), jax.vmap(env.step)
    pool, NE = 256, 512

    def pick(dn, i, a0, b0):
        # per-world arrays only: the Warp backend keeps contacts in one shared buffer, rebuilt at every step
        return (jp.where(dn.reshape((-1,) + (1,) * (b0.ndim - 1)), a0[i], b0)
                if b0.ndim and b0.shape[0] == N and a0.shape[0] == pool else b0)

    def rollout(par, st, s, o, v, P, key, e0):
        def f(c, k):
            (s, o, v), e = c
            k1, k2 = jax.random.split(k)
            m0 = pi(par, o)
            m = m0 + RHO * e                                      # the last noise is known, so it only shifts the mean
            act = m + std(par, o) * jax.random.normal(k1, m.shape)
            s2, o2, v2, r, term, tout, info = vstep(s, mix(act))
            r = r + 0.0
            r2 = r + 0.995 * val(par, v2, st) * (tout & ~term)
            dn = term | tout
            i = jax.random.randint(k2, (N,), 0, pool)
            s3, o3, v3 = jax.tree.map(lambda x, y: pick(dn, i, x, y), P, (s2, o2, v2))
            e2 = jp.where(dn[:, None], 0.0, act - m0)
            return ((s3, o3, v3), e2), (o, v, act, logp(par, o, m, act), val(par, v, st), r2, dn, info, r, RHO * e)
        (c, e1), tr = jax.lax.scan(f, ((s, o, v), e0), jax.random.split(key, T))
        return c, tr, val(par, c[2], st), e1

    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.inject_hyperparams(optax.adam)(learning_rate=a.lr))
    # imitation term: DAgger data
    DO = DA = None
    if a.bc > 0 and a.stage == "train":
        ds = [int(p.name[4:]) for p in OUT.glob("data*") if any(p.glob("*.npz"))]
        X, Y = learn_wb.dataset(sorted(ds))
        ii = np.random.default_rng(0).permutation(len(X))[:400000]
        DO, DA = jp.asarray(np.pad(X[ii], ((0, 0), (0, env.n_obs - X.shape[1]))), jp.float32), jp.asarray(Y[ii], jp.float32)
    bnz = jp.asarray(np.maximum(learn_wb.wb_noise(), 0.02 * np.asarray(Z["sd"])), jp.float32)
    bnz = jp.pad(bnz, (0, env.n_obs - bnz.shape[0]))     # as in cloning
    bsc = jp.asarray(np.r_[np.full(29, 0.03), np.full(5, 0.08), 0.1, 0.5], jp.float32)

    def update(par, opt, st, tr, vl, key, w, actor):
        O, V, A, L, Vv, R, D = tr[:7]

        def g(c, x):
            v, r, d = x
            dl = r + 0.995 * c[1] * (1 - d) - v
            ad = dl + 0.995 * 0.95 * (1 - d) * c[0]
            return (ad, v), ad
        ad = jax.lax.scan(g, (jp.zeros(N), vl), (Vv, R, D.astype(float)), reverse=True)[1]
        ret = ad + Vv
        x = V.reshape(-1, V.shape[-1])
        m, vv, n = st
        bn, bm, bv = x.shape[0], x.mean(0), x.var(0)
        tot = n + bn
        d = bm - m
        st2 = (m + d * bn / tot, (vv * n + bv * bn + d ** 2 * n * bn / tot) / tot, jp.minimum(tot, 2e7))
        F = [q.reshape((N * T,) + q.shape[2:]) for q in (O, V, A, L, ad, ret, Vv, tr[9])]

        def loss(p, b, k):
            o, v, ac, l0, ad, rt, v0, of = b
            mu = pi(p, o)
            l = logp(p, o, mu + of, ac)
            ra = jp.exp(l - l0)
            ad = (ad - ad.mean()) / (ad.std() + 1e-6)
            pg = -jp.minimum(ra * ad, jp.clip(ra, 0.8, 1.2) * ad).mean()
            vf = 0.5 * ((val(p, v, st) - rt) ** 2).mean()
            bc = 0.0
            if DO is not None:
                j = jax.random.randint(k, (2048,), 0, DO.shape[0])
                e = (mix(pi(p, DO[j] + bnz * jax.random.normal(jax.random.fold_in(k, 7), DO[j].shape))) - DA[j]) / bsc
                bc = w * jp.where(jp.abs(e) < 1, 0.5 * e ** 2, jp.abs(e) - 0.5).mean()
            ent = jp.clip(p["ls"], -1.6, 0.7).sum()
            return actor * (pg + bc - 0.0 * ent) + vf, ((ra - 1) - (l - l0)).mean()

        def epoch(c, k):
            idx = jax.random.permutation(k, N * T)[: (N * T // a.mb) * a.mb].reshape(a.mb, -1)

            def mb(c, ik):
                p, op = c
                i, kk = ik
                (l, kl), gr = jax.value_and_grad(loss, has_aux=True)(p, [q[i] for q in F], kk)
                up, op = tx.update(gr, op, p)
                # value network: ten times the policy's step
                up = dict(pi=dict(r=jax.tree.map(lambda u: u * actor * 0.3, up["pi"]["r"]), q=jax.tree.map(lambda u: u * actor, up["pi"]["q"])), ls=up["ls"] * actor,
                          v=jax.tree.map(lambda u: u * (3e-4 / op[1].hyperparams["learning_rate"]), up["v"]))
                lr = op[1].hyperparams["learning_rate"]
                lr = jp.where(actor > 0, jp.clip(jp.where(kl > 2 * a.kl, lr / 1.2, jp.where(kl < a.kl / 2, lr * 1.2, lr)), a.lr_min, 1e-3), lr)
                op[1].hyperparams["learning_rate"] = lr
                return (optax.apply_updates(p, up), op), kl
            return jax.lax.scan(mb, c, (idx, jax.random.split(jax.random.fold_in(k, 1), a.mb)))
        (par, opt), kl = jax.lax.scan(epoch, (par, opt), jax.random.split(key, a.epochs))
        return par, opt, st2, kl.mean()

    ro, up = jax.jit(rollout), jax.jit(update)
    mk = jax.jit(lambda k: vreset(jax.random.split(k, pool)))
    first = jax.jit(lambda k: vreset(jax.random.split(k, N)))

    cache = {}

    def deterministic(par, key, n_steps, ns=0.0):
        """The clone / policy without exploration noise, started from the beginning of the motion."""
        env.p_start, env.first, env.k_max, env.train = 1.1, 0.0, 3200, False                # the test is always the whole task
        s, o, v = cache.setdefault("r", jax.jit(lambda k: vreset(jax.random.split(k, NE))))(key)

        def f(par, ns, key, s, o, over, ok, fell, lost, n):
            def g(c, k):
                s, o, over, ok, fell, lost, n = c
                n = RHO * n + ns * std(par, o) * jax.random.normal(k, n.shape)
                s, o, v, r, term, tout, inf = vstep(s, mix(pi(par, o) + n))
                ok, fell, lost = ok | (inf["ok"] & ~over), fell | (inf["fell"] & ~over), lost | (inf["lost"] & ~inf["fell"] & ~over)
                return (s, o, over | term | tout, ok, fell, lost, n), {q: (inf[q] & inf["fin"] & ~over).sum() for q in ("fin", "placed", "free")} | dict(far=(inf["far"] & ~over).sum())
            return jax.lax.scan(g, (s, o, over, ok, fell, lost, n), jax.random.split(key, 50))
        f = cache.setdefault("f", jax.jit(f))
        z = jp.zeros(NE, bool)
        c, tot = (s, o, z, z, z, z, jp.zeros((NE, env.n_act))), {}
        for w in range(n_steps // 50):
            c, i = f(par, ns, jax.random.fold_in(key, w), *c)
            i = {q: float(x.sum()) / NE for q, x in i.items()}
            tot = {q: tot.get(q, 0) + x for q, x in i.items()}
        env.p_start, env.first, env.k_max, env.train = 0.25, a.first, a.k_max, True
        return {q: round(x, 3) for q, x in tot.items()} | {n: round(float(x.mean()), 3) for n, x in zip(("over", "ok", "fell", "lost"), c[2:6])}

    key = jax.random.PRNGKey(a.seed + 1)
    t = time.time()
    s, o, v = first(key)
    jax.block_until_ready(o)
    print("reset", o.shape, v.shape, env.n_vobs, "finite", bool(jp.isfinite(o).all()), round(time.time() - t, 1), "s", flush=True)
    st = (jp.zeros(env.n_vobs), jp.ones(env.n_vobs), jp.array(1e-3))
    d = OUT / a.out
    d.mkdir(exist_ok=True)
    opt, u, mins, best, P_N, cnt = tx.init(par), 0, 0.0, -1.0, a.push0, np.zeros(2)
    ck = d / "ckpt.pkl"
    if ck.exists():
        c = pickle.loads(ck.read_bytes())
        par, st, u, mins, best = (c[q] for q in ("par", "st", "u", "mins", "best"))
        opt = tx.init(par)
        if "opt" in c:                        # Adam's state, stored in half precision (second moments as square roots)
            lv, td = jax.tree.flatten(opt)
            opt = jax.tree.unflatten(td, [jp.asarray(unpack(x, k), y.dtype) for x, k, y in zip(c["opt"], c["kind"], lv)])
        opt[1].hyperparams["learning_rate"] = jp.asarray(c["lr"], jp.float32)
        P_N = c["P_N"]
        print("resumed at update", u, flush=True)

    def export(par, name):
        out = dict(Z)
        for i in range(3):
            (out[f"r{i}"], out[f"c{i}"]), (out[f"q{i}"], out[f"d{i}"]) = [tuple(np.asarray(w) for w in par["pi"][n][i]) for n in "rq"]
        out["q_scale"], out["q_mix"] = sc.R_SCALE, sc.MIX
        np.savez(d / name, **out)
    t0, m0, eps = time.time(), mins, jp.zeros((N, env.n_act))
    say = lambda x: (print(x, flush=True), open(d / "log.txt", "a").write(x + "\n"))
    while mins < a.max_min and u < a.max_u:
        key, k1, k2, k3 = jax.random.split(jax.random.fold_in(key, u), 4)
        if u % 10 == 0 or "P" not in dir():
            P = mk(k3)
            P[0]["pm"] = jp.full(pool, P_N, jp.float32)
            s = {**s, "pm": jp.full(N, P_N, jp.float32)}
        c, tr, vl, eps = ro(par, st, s, o, v, P, k1, eps)
        s, o, v = c
        par, opt, st, kl = up(par, opt, st, tr, vl, k2, jp.asarray(a.bc * 0.5 ** (u / a.bc_half), jp.float32),
                              jp.asarray(float(u >= a.warm), jp.float32))
        u += 1
        cnt += [float(tr[7]["surv"].sum()), float(tr[7]["fail"].sum())]
        if u % 10 == 0:                       # push curriculum: harder when most pushes are survived
            sr = cnt[0] / max(cnt.sum(), 1)
            P_N = float(np.clip(P_N * (1.04 if sr > 0.70 else 0.97 if sr < 0.50 else 1.0), 60, a.push_max))
        mins = m0 + (time.time() - t0) / 60
        if u % 10 == 0:
            inf, nd = tr[7], max(float(tr[6].sum()), 1)
            rec = dict(u=u, min=round(mins, 1), r=round(float(tr[8].mean()), 4), ends=int(nd), ok=round(float(inf["ok"].sum()) / nd, 3),
                       fell=round(float(inf["fell"].sum()) / nd, 3), lost=round(float(inf["lost"].sum()) / nd, 3),
                       push_N=round(P_N), survived=round(sr, 3), good_steps=round(float(inf["good"].sum()) / max(cnt.sum(), 1), 3), landings=round(float(inf["down"].sum()) / max(cnt.sum(), 1), 3),
                       hop=round(float(inf["hop"].mean()), 4), slide=round(float(inf["slide"].mean()), 4), gate=round(float(inf["h"].mean()), 3), gate_quiet=round(float((inf["h"] * inf["quiet"]).sum() / jp.maximum(inf["quiet"].sum(), 1)), 3),
                       kl=round(float(kl), 4), std=round(float(jp.exp(par["ls"]).mean()), 3), lr=float(opt[1].hyperparams["learning_rate"]))
            if u % 50 == 0 or u == 10:
                e = deterministic(par, jax.random.PRNGKey(777), 2600)
                rec.update(eval=e)
                if e["ok"] >= best:
                    best = e["ok"]
                    export(par, "best.npz")
                export(par, f"u{u}.npz")
            say(json.dumps(rec))
            cnt[:] = 0
        if u % 50 == 0 or u == 10:            # about every 5 minutes
            lv = [np.asarray(x) for x in jax.tree.leaves(opt)]
            kind = ["raw" if x.ndim == 0 else "half" if (x < 0).any() else "root" for x in lv]
            ck.with_suffix(".tmp").write_bytes(pickle.dumps(dict(jax.device_get(dict(par=par, lr=opt[1].hyperparams["learning_rate"], st=st, u=u, mins=mins, best=best, P_N=P_N)),
                                                                 opt=[pack(x, k) for x, k in zip(lv, kind)], kind=kind)))
            os.replace(ck.with_suffix(".tmp"), ck)
    export(par, "last.npz")
    say("training complete")


if __name__ == "__main__":
    main()
