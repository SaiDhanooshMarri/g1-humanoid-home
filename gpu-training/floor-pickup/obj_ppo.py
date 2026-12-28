"""PPO fine-tuning of the "pick the named object" policy: one network, one GPU scene per object kind (obj_mjx), restartable.

The imitation policy stays fixed; a second network, scaled to the exploration noise, is trained and added to it. The scripted
motion appears only in the reward and the start states. Checkpoint every 25 updates, networks u<N>.npz with a test every 100; ends early if the test result no longer improves.
  obj_ppo.py --init pol/shared_2.npz --out ppo/shared --envs 2048 --max_min 300
  obj_ppo.py ... --kinds bottle --envs 512                 one object only

Concepts used: PPO with GAE and a KL-adaptive step size (Schulman et al.); asymmetric critic; residual policy; multi-task training.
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

from obj_mjx import KINDS, OUT, make_env
from step_ppo import STD0, pack, unpack


def imitation_rows(kinds, n):
    """Rows of the demonstrations (stored small as bc.npz, because episodes are not in the backup)."""
    f = OUT / "bc.npz"
    if not f.exists():
        import obj_learn as ol
        O, A, K = [], [], []
        g = np.random.default_rng(0)
        F = [p for p in sorted((OUT / "data_teacher").glob("[0-9]*.npz")) if not p.name.endswith(".tmp.npz")]
        for p in F:
            z = np.load(p)
            if z["success"]:
                i = g.choice(np.flatnonzero(ol.usable(z, False)), 250, replace=False)
                O.append(np.float16(z["obs"][i])); A.append(np.float16(z["act"][i])); K.append(np.full(250, int(p.stem) % 4, np.int8))
        i = g.permutation(250 * len(O))[:100000]
        np.savez_compressed(OUT / "bc.tmp.npz", o=np.concatenate(O)[i], a=np.concatenate(A)[i], k=np.concatenate(K)[i])
        os.replace(OUT / "bc.tmp.npz", f)
    z = np.load(f)
    m = np.isin(z["k"], [KINDS.index(k) for k in kinds])
    return np.float32(z["o"][m][:n]), np.float32(z["a"][m][:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", default="ppo/shared")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--envs", type=int, default=2048, help="worlds in total")
    ap.add_argument("--T", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--mb", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_min", type=float, default=2e-5)
    ap.add_argument("--kl", type=float, default=0.015)
    ap.add_argument("--warm", type=int, default=80)
    ap.add_argument("--bc", type=float, default=0.1)
    ap.add_argument("--bc_half", type=float, default=500)
    ap.add_argument("--rho", type=float, default=0.95)
    ap.add_argument("--push", type=float, default=40.0)
    ap.add_argument("--evals", type=int, default=512, help="worlds of the deterministic test in total")
    ap.add_argument("--eval_steps", type=int, default=2600)
    ap.add_argument("--max_min", type=float, default=300)
    ap.add_argument("--every", type=int, default=100, help="updates between two tests")
    ap.add_argument("--patience", type=float, default=130, help="stop after so many minutes without a better test result")
    ap.add_argument("--max_u", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import jax
    import jax.numpy as jp
    import optax
    import learn_wb
    kinds = a.kinds.split(",")
    E, T = len(kinds), a.T
    n = a.envs // E
    N, NE, pool = n * E, a.evals // E, min(64, n)
    envs = [make_env(k, max(n, NE), push=a.push) for k in kinds]
    e0 = envs[0]
    RHO = jp.asarray(np.r_[np.full(29, a.rho), np.full(e0.n_act - 29, 0.92)], jp.float32)
    Z = dict(np.load(a.init if os.path.isabs(a.init) else OUT / a.init))
    nl = int(Z["layers"])
    assert len(Z["mu"]) == e0.n_obs, "start policy must know the object inputs"
    mu0, sd0, am, asd = (jp.asarray(Z[k], jp.float32) for k in ("mu", "sd", "a_mu", "a_sd"))
    std0 = jp.asarray(STD0, jp.float32)
    base = [(jp.asarray(Z[f"w{i}"]), jp.asarray(Z[f"b{i}"])) for i in range(nl)]
    r_scale = np.float32(4 * STD0) if "r_scale" not in Z else Z["r_scale"]
    rsc = jp.asarray(r_scale)
    k = jax.random.PRNGKey(a.seed)
    par = dict(r=[], ls=jp.zeros(e0.n_act), v=[])
    for name, sz, last in (("r", [e0.n_obs, 256, 256, e0.n_act], 0.0), ("v", [e0.n_vobs, 512, 512, 256, 1], 0.01)):
        for i, (p, q) in enumerate(zip(sz[:-1], sz[1:])):
            k, k1 = jax.random.split(k)
            par[name].append((jax.random.normal(k1, (p, q)) * (last if i == len(sz) - 2 else 1.0) / np.sqrt(p), jp.zeros(q)))
    if "r_scale" in Z:
        par["r"] = [(jp.asarray(Z[f"r{i}"]), jp.asarray(Z[f"c{i}"])) for i in range(3)]

    def mlp(L, x):
        for i, (w, b) in enumerate(L):
            x = x @ w + b
            if i < len(L) - 1:
                x = jax.nn.elu(x)
        return x

    def pi(p, o):
        x = jp.clip((o - mu0) / sd0, -8, 8)
        return mlp(base, x) * asd + am + mlp(p["r"], x / 2) * rsc
    std = lambda p: jp.sqrt(1 - RHO ** 2) * std0 * jp.exp(jp.clip(p["ls"], -1.6, 0.7))
    val = lambda p, v, st: mlp(p["v"], jp.clip((v - st[0]) / jp.sqrt(st[1] + 1e-4), -8, 8))[..., 0]
    logp = lambda p, mu, act: (-0.5 * ((act - mu) / std(p)) ** 2 - jp.log(std(p))).sum(-1)

    def pick(dn, i, x, y):          # per-world arrays only: the Warp backend keeps contacts in one shared buffer, rebuilt at every step
        return jp.where(dn.reshape((-1,) + (1,) * (y.ndim - 1)), x[i], y) if y.ndim and y.shape[0] == n and x.shape[0] == pool else y

    def mk_rollout(env):
        vstep = jax.vmap(env.step)

        def rollout(par, st, s, o, v, P, key, e0):
            def f(c, k):
                (s, o, v), e = c
                k1, k2 = jax.random.split(k)
                m0 = pi(par, o)
                m = m0 + RHO * e                              # the last noise is known, so it only shifts the mean
                act = m + std(par) * jax.random.normal(k1, m.shape)
                s2, o2, v2, r, term, tout, info = vstep(s, act)
                r2 = r + 0.995 * val(par, v2, st) * (tout & ~term)
                dn = term | tout
                i = jax.random.randint(k2, (n,), 0, pool)
                s3, o3, v3 = jax.tree.map(lambda x, y: pick(dn, i, x, y), P, (s2, o2, v2))
                info = {q: info[q] for q in ("ok", "fell", "lost", "hit")}
                return ((s3, o3, v3), jp.where(dn[:, None], 0.0, act - m0)), (o, v, act, logp(par, m, act), val(par, v, st), r2, dn, RHO * e, r, info)
            (c, e1), tr = jax.lax.scan(f, ((s, o, v), e0), jax.random.split(key, T))
            return c, tr, val(par, c[2], st), e1
        return jax.jit(rollout)

    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.inject_hyperparams(optax.adam)(learning_rate=a.lr))
    X, Y = imitation_rows(kinds, 100000)
    DO, DA = jp.asarray(X), jp.asarray(Y)
    bnz = jp.asarray(np.maximum(np.r_[learn_wb.wb_noise(), np.zeros(6), 0.05, 0.05, 0.02, 0.02], 0.02 * np.asarray(Z["sd"])), jp.float32)
    bsc = jp.asarray(np.r_[np.full(29, 0.03), np.full(5, 0.08), 0.1, 0.5], jp.float32)

    def update(par, opt, st, tr, vl, key, w, actor):
        O, V, A, L, Vv, R, D, OF = tr

        def g(c, x):
            v, r, d = x
            dl = r + 0.995 * c[1] * (1 - d) - v
            ad = dl + 0.995 * 0.95 * (1 - d) * c[0]
            return (ad, v), ad
        ad = jax.lax.scan(g, (jp.zeros(N), vl), (Vv, R, D.astype(float)), reverse=True)[1]
        ret = ad + Vv
        x = V.reshape(-1, V.shape[-1])
        m, vv, cnt = st
        bn, bm, bv = x.shape[0], x.mean(0), x.var(0)
        tot, d = cnt + bn, bm - m
        st2 = (m + d * bn / tot, (vv * cnt + bv * bn + d ** 2 * cnt * bn / tot) / tot, jp.minimum(tot, 2e7))
        F = [q.reshape((N * T,) + q.shape[2:]) for q in (O, V, A, L, ad, ret, OF)]

        def loss(p, b, k):
            o, v, ac, l0, ad, rt, of = b
            mu = pi(p, o)
            l = logp(p, mu + of, ac)
            ra = jp.exp(l - l0)
            ad = (ad - ad.mean()) / (ad.std() + 1e-6)
            pg = -jp.minimum(ra * ad, jp.clip(ra, 0.8, 1.2) * ad).mean()
            vf = 0.5 * ((val(p, v, st) - rt) ** 2).mean()
            j = jax.random.randint(k, (2048,), 0, DO.shape[0])
            e = (pi(p, DO[j] + bnz * jax.random.normal(jax.random.fold_in(k, 7), DO[j].shape)) - DA[j]) / bsc
            bc = w * jp.where(jp.abs(e) < 1, 0.5 * e ** 2, jp.abs(e) - 0.5).mean()
            return actor * (pg + bc) + vf, ((ra - 1) - (l - l0)).mean()

        def epoch(c, k):
            idx = jax.random.permutation(k, N * T)[: (N * T // a.mb) * a.mb].reshape(a.mb, -1)

            def mb(c, ik):
                p, op = c
                (l, kl), gr = jax.value_and_grad(loss, has_aux=True)(p, [q[ik[0]] for q in F], ik[1])
                up, op = tx.update(gr, op, p)
                lr = op[1].hyperparams["learning_rate"]
                up = dict(r=jax.tree.map(lambda u: u * actor, up["r"]), ls=up["ls"] * actor, v=jax.tree.map(lambda u: u * (3e-4 / lr), up["v"]))
                lr = jp.where(actor > 0, jp.clip(jp.where(kl > 2 * a.kl, lr / 1.2, jp.where(kl < a.kl / 2, lr * 1.2, lr)), a.lr_min, 1e-3), lr)
                op[1].hyperparams["learning_rate"] = lr
                return (optax.apply_updates(p, up), op), kl
            return jax.lax.scan(mb, c, (idx, jax.random.split(jax.random.fold_in(k, 1), a.mb)))
        (par, opt), kl = jax.lax.scan(epoch, (par, opt), jax.random.split(key, a.epochs))
        return par, opt, st2, kl.mean()

    ro, up = [mk_rollout(e) for e in envs], jax.jit(update)
    mk = [jax.jit(lambda k, e=e: jax.vmap(e.reset)(jax.random.split(k, pool))) for e in envs]
    test_reset, test_run = [None] * E, [None] * E

    def test(par, j, key):
        """Whole task without exploration noise."""
        env = envs[j]
        keep = env.p_start
        env.p_start = 1.1
        if test_reset[j] is None:
            test_reset[j] = jax.jit(lambda k: jax.vmap(env.reset)(jax.random.split(k, NE)))
            vs = jax.vmap(env.step)

            def run(par, s, o, over, res):
                def g(c, _):
                    s, o, over, res = c
                    s, o, v, r, term, tout, inf = vs(s, pi(par, o))
                    res = {q: res[q] | (inf[q] & ~over) for q in res}
                    return (s, o, over | term | tout, res), None
                return jax.lax.scan(g, (s, o, over, res), None, 50)[0]
            test_run[j] = jax.jit(run)
        s, o, _ = test_reset[j](key)
        env.p_start = keep
        z = jp.zeros(NE, bool)
        c = (s, o, z, {q: z for q in ("ok", "fell", "lost", "hit")})
        for _ in range(a.eval_steps // 50):
            c = test_run[j](par, *c)
        return {q: round(float(x.mean()), 3) for q, x in c[3].items()}

    key = jax.random.PRNGKey(a.seed + 1)
    t = time.time()
    S = [jax.jit(lambda k, e=e: jax.vmap(e.reset)(jax.random.split(k, n)))(jax.random.fold_in(key, 100 + j)) for j, e in enumerate(envs)]
    print("reset", [x[1].shape for x in S], "finite", all(bool(jp.isfinite(x[1]).all()) for x in S), f"{time.time() - t:.0f} s", flush=True)
    st = (jp.zeros(e0.n_vobs), jp.ones(e0.n_vobs), jp.array(1e-3))
    d = OUT / a.out
    d.mkdir(parents=True, exist_ok=True)
    opt, u, mins, best, best_min = tx.init(par), 0, 0.0, -1.0, 0.0
    ck = d / "ckpt.pkl"
    if ck.exists():
        c = pickle.loads(ck.read_bytes())
        par, st, u, mins, best = (jax.tree.map(jp.asarray, c[q]) if q in ("par", "st") else c[q] for q in ("par", "st", "u", "mins", "best"))
        best_min = c.get("best_min", 0.0)
        opt = tx.init(par)
        lv, td = jax.tree.flatten(opt)
        opt = jax.tree.unflatten(td, [jp.asarray(unpack(x, k), y.dtype) for x, k, y in zip(c["opt"], c["kind"], lv)])
        opt[1].hyperparams["learning_rate"] = jp.asarray(c["lr"], jp.float32)
        print("resumed at update", u, flush=True)

    def export(par, name):
        out = {q: x for q, x in Z.items()}
        for i in range(3):
            out[f"r{i}"], out[f"c{i}"] = (np.asarray(w, np.float32) for w in par["r"][i])
        out["r_scale"] = r_scale
        np.savez(d / ("tmp_" + name), **out)
        os.replace(d / ("tmp_" + name), d / name)

    say = lambda x: (print(x, flush=True), open(d / "log.txt", "a").write(x + "\n"))
    t0, m0, eps = time.time(), mins, [jp.zeros((n, e0.n_act)) for _ in envs]
    P = None
    while mins < a.max_min and u < a.max_u:
        key, k2, k3 = jax.random.split(jax.random.fold_in(key, u), 3)
        if u % 10 == 0 or P is None:
            P = [m(jax.random.fold_in(k3, j)) for j, m in enumerate(mk)]
        TR, VL = [], []
        for j in range(E):
            S[j], tr, vl, eps[j] = ro[j](par, st, *S[j], P[j], jax.random.fold_in(key, j), eps[j])
            TR.append(tr)
            VL.append(vl)
        joint = tuple(jp.concatenate([tr[i] for tr in TR], axis=1) for i in range(8))
        par, opt, st, kl = up(par, opt, st, joint, jp.concatenate(VL), k2, jp.asarray(a.bc * 0.5 ** (u / a.bc_half), jp.float32), jp.asarray(float(u >= a.warm), jp.float32))
        u += 1
        mins = m0 + (time.time() - t0) / 60
        if u % 10 == 0 or u == 1:
            rec = dict(u=u, min=round(mins, 1), r=[round(float(tr[8].mean()), 4) for tr in TR])
            for q in ("ok", "fell", "lost", "hit"):
                rec[q] = [round(float(tr[9][q].sum() / jp.maximum(tr[6].sum(), 1)), 3) for tr in TR]
            rec.update(kl=round(float(kl), 4), std=round(float(jp.exp(par["ls"]).mean()), 3), lr=round(float(opt[1].hyperparams["learning_rate"]), 6), finite=bool(jp.isfinite(joint[5]).all()))
            if u % a.every == 0 or u == 1:
                ev = {k: test(par, j, jax.random.PRNGKey(777)) for j, k in enumerate(kinds)}
                rec["eval"] = round(float(np.mean([x["ok"] for x in ev.values()])), 3)
                rec["by_kind"] = ev
                if rec["eval"] > best + 0.01:
                    best, best_min = rec["eval"], mins
                export(par, f"u{u}.npz")
            say(json.dumps(rec))
        if u % 25 == 0 or u == 1:
            lv = [np.asarray(x) for x in jax.tree.leaves(opt)]
            kind = ["raw" if x.ndim == 0 else "half" if (x < 0).any() else "root" for x in lv]
            tmp = ck.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(dict(jax.device_get(dict(par=par, st=st, lr=opt[1].hyperparams["learning_rate"])), u=u, mins=mins, best=best, best_min=best_min, opt=[pack(x, k) for x, k in zip(lv, kind)], kind=kind)))
            os.replace(tmp, ck)
        if u > a.warm and mins - best_min > a.patience:
            say(f"stopped: no better test result for {a.patience:.0f} min (best {best})")
            break
    export(par, "last.npz")
    say("training complete")


if __name__ == "__main__":
    main()
