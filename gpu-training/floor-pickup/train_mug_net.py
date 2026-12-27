"""Make the head-camera dataset and train the mug keypoint network (perception.MugNet). CPU only, every stage is cached.

    train_mug_net.py states --eps 48          robot poses from expert episodes (squat and reach, seeds 70000+)
    train_mug_net.py render --n 14000         random mug pose / look / camera mount for these poses -> uint8 cache
    train_mug_net.py train --epochs 30        train; the last 10 % (other episodes and looks) is for validation
Concepts used: see perception.py.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if os.name == "posix":          # software rendering for the head camera; must be set before mujoco is imported
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("VISION_OUT", HERE / "runs" / "vision"))
IMGS = 40              # images per look


def state_ep(seed):
    import perception
    import task_floor
    Q = []
    o = perception.Perception.tick

    def tick(self):
        if self.looking and self.ep.d.time >= self.t_next and self.ep.d.time > 1.0:
            self.t_next = self.ep.d.time + 0.1 - 1e-6
            Q.append(self.ep.d.qpos.copy())
        o(self)
    perception.Perception.tick = tick
    try:
        task_floor.run(seed=seed, jitter=0.05, video=False, verbose=False, sense="exact")
    finally:
        perception.Perception.tick = o
    return seed, np.array(Q, np.float32)


def render_part(a):
    part, n, f = a
    import mujoco
    import perception as P
    D = np.load(OUT / "states.npz")
    val = part >= 900
    eps = [k for k in D.files if (int(k) % 10 == 9) == val]
    rng = np.random.default_rng([part, 5])
    cam = P.HeadCam.get()
    adr = cam.m.jnt_qposadr[cam.m.joint("mug_free").id]
    I, Z, Y = np.zeros((n, P.H, P.W, 3), np.uint8), np.zeros((n, P.H, P.W), np.uint16), np.zeros((n, 3), np.float32)
    for i in range(n):
        if i % IMGS == 0:
            P.randomize_look(cam.m, cam.base, rng, 1.0)
        cam.set_mount(rng.normal(0, 0.006, 3), rng.normal(0, np.radians(1.5), 3))
        q = D[eps[rng.integers(len(eps))]]
        q = q[rng.integers(len(q))].astype(float).copy()
        if rng.random() < 0.5:
            q[adr:adr + 2] += rng.normal(0, 0.012, 2)
        else:
            q[adr:adr + 2] = np.array([0.30, -0.25]) + rng.uniform(-0.09, 0.09, 2)
        q[7:adr] += rng.normal(0, 0.02, adr - 7) if adr > 7 else 0
        yaw = rng.uniform(-np.pi, np.pi)
        q[adr + 2:adr + 7] = [0.0505, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        rgb, z, c, R = cam.shoot(q, shadow=rng.random() < 0.7)
        rgb, z = P.sensor_noise(rgb, z, rng)
        b = cam.m.body("mug").id
        I[i], Z[i] = rgb, np.round(z * 5000).clip(0, 65535)
        Y[i] = R.T @ (cam.d.xpos[b] - c)
    np.savez(f, I=I, Z=Z, Y=Y)
    return part


def load(files):
    A = [np.load(f) for f in files]
    return tuple(np.concatenate([a[k] for a in A]) for k in "IZY")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["states", "render", "train"])
    ap.add_argument("--eps", type=int, default=48)
    ap.add_argument("--n", type=int, default=14000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--init", default="")
    ap.add_argument("--lr", type=float, default=3e-3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "states":
        with ProcessPoolExecutor(a.workers) as ex:
            R = list(ex.map(state_ep, range(70000, 70000 + a.eps)))
        np.savez(OUT / "states.npz", **{str(s): q for s, q in R if len(q)})
        print("states", sum(len(q) for _, q in R))
        return
    if a.stage == "render":
        n = 500
        k = a.n // n
        parts = list(range(k - max(1, k // 10))) + [900 + i for i in range(max(1, k // 10))]
        jobs = [(p, n, OUT / f"img_{p:03d}.npz") for p in parts if not (OUT / f"img_{p:03d}.npz").exists()]
        t = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            for p in ex.map(render_part, jobs):
                print("part", p, round(time.time() - t), "s", flush=True)
        return
    import torch
    import perception as P
    torch.set_num_threads(a.workers)
    torch.manual_seed(0)
    tr = load(sorted(OUT.glob("img_[0-8]*.npz")))
    va = load(sorted(OUT.glob("img_9*.npz")))
    net = P.make_net()
    if a.init and Path(a.init).exists():        # continue from earlier weights where the shapes agree
        old, new = torch.load(a.init, map_location="cpu", weights_only=True), net.state_dict()
        net.load_state_dict({k: old[k] if k in old and old[k].shape == v.shape else v for k, v in new.items()})
    print("train", len(tr[0]), "val", len(va[0]), "weights", sum(p.numel() for p in net.parameters()), flush=True)

    def batch(D, idx, aug):
        I = torch.from_numpy(D[0][idx]).permute(0, 3, 1, 2).float() / 127.5 - 1
        z = torch.from_numpy(D[1][idx].astype(np.float32) / 5000)[:, None]
        if aug:
            g = torch.Generator().manual_seed(int(idx[0]) * 7919 + int(idx[-1]))
            b = len(idx)
            I = I * (0.75 + 0.5 * torch.rand(b, 3, 1, 1, generator=g)) + 0.3 * (torch.rand(b, 1, 1, 1, generator=g) - 0.5)
            grey = I.mean(1, keepdim=True)
            I = grey + (I - grey) * (0.3 + 1.1 * torch.rand(b, 1, 1, 1, generator=g))
        return torch.cat([I.clamp(-1.3, 1.3), (z - 0.7) * 2 * (z > 0) - 2.0 * (z == 0)], 1), torch.from_numpy(D[2][idx])[:, :3]

    def seen(Y, m=0):       # keypoint projects inside the image
        u = Y[..., 0] / -Y[..., 2] * P.F + P.W / 2
        v = -Y[..., 1] / -Y[..., 2] * P.F + P.H / 2
        return (u > m) & (u < P.W - m) & (v > m) & (v < P.H - m)

    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    B = 64
    steps = a.epochs * (len(tr[0]) // B)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, steps, pct_start=0.15)
    rng = np.random.default_rng(0)
    for ep in range(a.epochs):
        net.train()
        t, L = time.time(), []
        for idx in np.array_split(rng.permutation(len(tr[0]))[: len(tr[0]) // B * B], len(tr[0]) // B):
            X, Y = batch(tr, idx, True)
            Q, logb, _ = net(X)
            e = (Q - Y).norm(dim=-1)
            s = seen(Y)
            huge = (~s).float()
            # Laplace likelihood; a mug outside the image should give a large scale (10 cm), not a guess
            loss = (s * (e / logb.exp() + logb + 20 * e.clamp(max=0.5))).mean() + (huge * (logb + 2.3).abs()).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sch.step()
            L.append(float(loss))
        if ep % 3 == 2 or ep == a.epochs - 1:
            net.eval()
            with torch.no_grad():
                E, S, V = [], [], []
                for i in range(0, len(va[0]), 100):
                    X, Y = batch(va, np.arange(i, min(i + 100, len(va[0]))), False)
                    Q, logb, _ = net(X)
                    E.append((Q - Y).norm(dim=-1)), S.append(logb.exp()), V.append(seen(Y))
                E, S, V = (torch.cat(x) for x in (E, S, V))
                e, c = E[V] * 1000, S[V]
                c = c <= max(0.008, float(c.min()))
                print(f"ep {ep} loss {np.mean(L):.2f} val mm med {e.median():.1f} p90 {e.quantile(.9):.1f} | sure {c.float().mean():.2f}:"
                      f" med {e[c].median():.1f} p95 {e[c].quantile(.95):.1f} | {time.time() - t:.0f} s/ep", flush=True)
            torch.save(net.state_dict(), OUT / "mug_net.pt")


if __name__ == "__main__":
    main()
