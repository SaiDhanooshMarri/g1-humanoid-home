"""Project 1: does the robot really SEE? A vision + language grounding test.

So far every policy gets privileged state (exact positions from the simulator) - the
robot "knows" where things are without looking. This test removes that:

  Scene  : the G1 stands at the work table; the 4 mugs (red, white, blue, yellow) are
           scattered at random on the table; the robot pose is jittered.
  Input  : ONLY the 128x128 head-camera image + an instruction ("the blue mug").
  Output : where that mug is, relative to the robot (x forward, y left), in metres.

Two models are trained on the same data:
  * vision + language : CNN on the image, conditioned on the instruction (FiLM)
  * language only     : same network but the image is blanked ("blind" baseline)
If vision matters, the first should be far more accurate. Then a "wrong word" check:
we ask for a different mug colour and see whether the prediction moves to that mug.

  python vision_test.py --make 6000      # render the dataset (MuJoCo, offscreen)
  python vision_test.py --train          # train both models + evaluate + sample images
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_vision"
MUGS = ["mug_red", "mug_white", "mug_blue", "mug_yellow"]
WORDS = ["red", "white", "blue", "yellow"]
TABLE_TOP_Z = 0.775
IMG = 128


def yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def make(n, seed=0):
    from realistic_room import build_realistic_scene
    model, data, ids = build_realistic_scene()
    key = ids["key_stand"]
    renderer = mujoco.Renderer(model, IMG, IMG)
    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
    jadr = {m: model.jnt_qposadr[model.body_jntadr[ids["objects"][m]]] for m in MUGS}
    rng = np.random.default_rng(seed)
    imgs = np.zeros((n, IMG, IMG, 3), np.uint8)
    rel = np.zeros((n, 4, 2), np.float32)
    for i in range(n):
        mujoco.mj_resetDataKeyframe(model, data, key)
        # robot in front of the work table, facing it (+y), with jitter
        rx, ry = 2.3 + rng.uniform(-0.25, 0.25), 0.92 + rng.uniform(-0.12, 0.08)
        yaw = np.pi / 2 + rng.uniform(-0.3, 0.3)
        data.qpos[0:3] = [rx, ry, data.qpos[2]]
        data.qpos[3:7] = yaw_quat(yaw)
        # mugs at random non-overlapping spots on the table
        pts = []
        while len(pts) < 4:
            p = np.array([rng.uniform(1.75, 2.85), rng.uniform(1.55, 2.25)])
            if all(np.linalg.norm(p - q) > 0.12 for q in pts):
                pts.append(p)
        for m, p in zip(MUGS, pts):
            a = jadr[m]
            data.qpos[a:a + 3] = [p[0], p[1], TABLE_TOP_Z + 0.051]
            data.qpos[a + 3:a + 7] = yaw_quat(rng.uniform(0, 2 * np.pi))
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        imgs[i] = renderer.render()
        c, s = np.cos(yaw), np.sin(yaw)
        for k, p in enumerate(pts):
            d = p - [rx, ry]
            rel[i, k] = [c * d[0] + s * d[1], -s * d[0] + c * d[1]]     # robot frame
        if (i + 1) % 1000 == 0:
            print(f"  rendered {i + 1}/{n}", flush=True)
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / "head_cam_mugs.npz", imgs=imgs, rel=rel)
    print("saved", DATA / "head_cam_mugs.npz", imgs.shape)


def train(epochs=25):
    import torch
    import torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(DATA / "head_cam_mugs.npz")
    imgs, rel = d["imgs"], d["rel"]
    n = len(imgs)
    n_te = n // 6
    X = torch.tensor(imgs).permute(0, 3, 1, 2).float() / 255.0
    R = torch.tensor(rel)

    class Net(nn.Module):
        """CNN + instruction FiLM + spatial softmax (Levine et al. 2016 style keypoints)."""

        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(4, 64)
            ch = [5, 32, 64, 64, 64]                       # RGB + 2 coordinate channels
            strides = [2, 1, 2, 1]                          # 128 -> 64 -> 64 -> 32 -> 32
            self.convs = nn.ModuleList(nn.Conv2d(ch[i], ch[i + 1], 3, strides[i], 1) for i in range(4))
            self.film = nn.ModuleList(nn.Linear(64, 2 * ch[i + 1]) for i in range(4))
            self.kp = nn.Conv2d(64, 32, 1)
            self.head = nn.Sequential(nn.Linear(64 + 64, 256), nn.ReLU(), nn.Linear(256, 2))

        def forward(self, x, w):
            B, _, H, W = x.shape
            ys, xs = torch.meshgrid(torch.linspace(-1, 1, H, device=x.device),
                                    torch.linspace(-1, 1, W, device=x.device), indexing="ij")
            x = torch.cat([x, xs.expand(B, 1, H, W), ys.expand(B, 1, H, W)], 1)
            e = self.emb(w)
            for conv, film in zip(self.convs, self.film):
                g, b = film(e).chunk(2, 1)
                x = torch.relu(conv(x) * (1 + g[..., None, None]) + b[..., None, None])
            k = self.kp(x)                                  # [B, 32, h, w]
            h, wd = k.shape[-2:]
            sm = torch.softmax(k.flatten(2), -1).view(B, 32, h, wd)
            gy, gx = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device),
                                    torch.linspace(-1, 1, wd, device=x.device), indexing="ij")
            pts = torch.cat([(sm * gx).sum((2, 3)), (sm * gy).sum((2, 3))], 1)   # 64 keypoint coords
            return self.head(torch.cat([pts, e], 1))

    def run(blind):
        torch.manual_seed(0)
        net = Net().to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        tr = torch.arange(n_te, n)
        for ep in range(epochs):
            perm = tr[torch.randperm(len(tr))]
            for i in range(0, len(perm), 64):
                b = perm[i:i + 64]
                w = torch.randint(0, 4, (len(b),))
                x = X[b].to(dev)
                if blind:
                    x = torch.zeros_like(x)
                y = R[b, w].to(dev)
                loss = nn.functional.smooth_l1_loss(net(x, w.to(dev)), y, beta=0.05)
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        errs, moved = [], []
        with torch.no_grad():
            for w in range(4):
                x = X[:n_te].to(dev)
                if blind:
                    x = torch.zeros_like(x)
                p = net(x, torch.full((n_te,), w, device=dev)).cpu()
                errs.append((p - R[:n_te, w]).norm(dim=1))
                # which mug is the prediction closest to? (does the word steer the gaze?)
                dists = (p[:, None, :] - R[:n_te]).norm(dim=2)
                moved.append((dists.argmin(1) == w).float())
        err = torch.cat(errs)
        return net, dict(mean_err_cm=float(err.mean() * 100), median_err_cm=float(err.median() * 100),
                         picked_right_mug_pct=float(torch.cat(moved).mean() * 100))

    print(f"device: {dev}; {n} images ({n - n_te} train / {n_te} test)")
    net, vis = run(blind=False)
    print(f"  vision + language : {vis}")
    _, blind = run(blind=True)
    print(f"  language only     : {blind}")
    (DATA / "results.json").write_text(json.dumps(dict(vision_language=vis, language_only=blind), indent=2))
    torch.save(net.state_dict(), DATA / "vision_language_net.pt")

    # sample sheet: image + predicted (x) vs true (o) for each word, drawn in a top-down inset
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    cols = ["red", "grey", "blue", "gold"]
    with torch.no_grad():
        for j in range(4):
            i = j * 7
            axes[0, j].imshow(imgs[i])
            axes[0, j].set_title(f"head camera, test image {i}")
            axes[0, j].axis("off")
            ax = axes[1, j]
            for w in range(4):
                p = net(X[i:i + 1].to(dev), torch.tensor([w], device=dev)).cpu().numpy()[0]
                t = rel[i, w]
                ax.scatter(-t[1], t[0], s=200, facecolors="none", edgecolors=cols[w], linewidths=2)
                ax.scatter(-p[1], p[0], s=80, marker="x", c=cols[w])
            ax.set_title('o = true mug, x = predicted for "the <colour> mug"')
            ax.set_xlabel("right  [m]")
            ax.set_ylabel("forward [m]")
            ax.set_aspect("equal")
            ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(DATA / "vision_test_samples.png", dpi=80)
    print("saved", DATA / "vision_test_samples.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make", type=int, default=0)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--epochs", type=int, default=25)
    a = ap.parse_args()
    if a.make:
        make(a.make)
    if a.train:
        train(a.epochs)
