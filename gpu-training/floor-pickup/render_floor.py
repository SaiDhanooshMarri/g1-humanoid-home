"""Polished 1280x720 video of a floor pick-up episode: moving main camera, hand close-up inset, live touch bars.

Usage: render_floor.py RUN.json --out NAME --title "..." [--sub "..."] [--workers 4] [--stills 2,5,9]
With RUN.cam.npz next to the run (camera episodes of learn_floor.py) the panel also shows the head-camera image the
network saw, its mug keypoint and the position error of the fused estimate.
Works without a GPU: on Linux it uses MuJoCo's software renderer (osmesa) unless MUJOCO_GL is set.
Concepts used: camera key-framing with smooth-step interpolation; picture-in-picture sensor panel.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import home_scene as hs

HERE = Path(__file__).resolve().parent
VID = HERE.parent / "videos"
W, H, IW = 1280, 720, 384
SHORT = ["thumb", "index", "middle", "ring", "little"]


def font(size, bold=False):
    for f in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def keys(ev_t):
    """Camera key-frames (time, look-at, distance, azimuth, elevation) around the grasp time."""
    g = ev_t
    return [(0.0, (0.15, -0.10, 0.62), 2.35, 112, -12), (1.2, (0.15, -0.10, 0.58), 2.25, 110, -12),
            (g - 1.4, (0.25, -0.20, 0.25), 1.35, 100, -14), (g + 0.4, (0.26, -0.20, 0.22), 1.20, 98, -14),
            (g + 4.0, (0.25, -0.15, 0.70), 1.75, 118, -12), (g + 6.5, (0.42, -0.18, 0.76), 1.45, 128, -20),
            (g + 9.0, (0.45, -0.18, 0.74), 1.30, 130, -22), (g + 12.5, (0.30, -0.10, 0.72), 2.0, 140, -14)]


def cam_at(K, t):
    c = mujoco.MjvCamera()
    i = max(0, min(len(K) - 2, sum(k[0] <= t for k in K) - 1))
    a, b = K[i], K[i + 1]
    s = float(np.clip((t - a[0]) / (b[0] - a[0]), 0, 1))
    s = s * s * (3 - 2 * s)
    c.lookat[:] = np.array(a[1]) * (1 - s) + np.array(b[1]) * s
    c.distance, c.azimuth, c.elevation = (a[j] * (1 - s) + b[j] * s for j in (2, 3, 4))
    return c


def head_view(im, dr, V, t, mug, f):
    """Head-camera image (as the network got it, 176 x 104), keypoints, and the state of the estimate."""
    k = max(0, int(np.searchsorted(V["t"], t + 1e-6)) - 1)
    x0, y0, s = W - IW - 18, 18, IW / V["rgb"].shape[2]
    h = int(round(V["rgb"].shape[1] * s))
    im.paste(Image.fromarray(V["rgb"][k]).resize((IW, h), Image.BICUBIC), (x0, y0))
    dr.rectangle([x0, y0, x0 + IW, y0 + h], outline=(255, 255, 255, 220), width=2)
    e = V["est"][k]
    if e[4] > 0 and V["looking"][k]:
        u, v = (V["uv"][k] + 0.5) * s + [x0, y0]
        if V["b"][k] < 0.03:
            dr.ellipse([u - 9, v - 9, u + 9, v + 9], outline=(255, 230, 60, 255), width=3)
            dr.line([u - 14, v, u + 14, v], fill=(255, 230, 60, 255), width=1)
            dr.line([u, v - 14, u, v + 14], fill=(255, 230, 60, 255), width=1)
        msg = f"mug found, estimate off by {1000 * np.hypot(e[1] - mug[0], e[2] - mug[1]):.0f} mm"
    else:
        msg = "looking for the mug" if V["looking"][k] else ("mug held: pose from hand and touch" if t < V["t_open"] else "mug placed")
    f = font(16, True)
    for y, s1 in ((y0 + 2, "head camera (RGB-D, 10 Hz)"), (y0 + h - 25, msg)):
        dr.rectangle([x0 + 2, y, x0 + 14 + dr.textlength(s1, f), y + 23], fill=(0, 0, 0, 170))
        dr.text((x0 + 8, y + 2), s1, font=f, fill=(255, 255, 255, 255))


def chunk(args):
    run, idx, title, sub, still = args
    meta = json.loads(Path(run).read_text())
    Q = np.load(Path(run).with_suffix(".qpos.npy"))
    m, d = hs.build(meta["task"])
    m.vis.quality.shadowsize = 4096
    m.vis.headlight.ambient[:] = 0.32
    m.vis.headlight.diffuse[:] = 0.45
    cf = Path(run).with_suffix(".cam.npz")
    V = dict(np.load(cf)) if cf.exists() else None
    IH = 216 if V else 288
    ys = 18 + (237 if V else 0)          # top of the close-up
    big, small = mujoco.Renderer(m, H, W), mujoco.Renderer(m, IH, IW)
    for rd in (big, small):          # the faint floor reflection leaves black patches in the software renderer
        rd.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    tg = [e["t"] for e in meta["events"] if e["ev"].startswith("grasp")]
    K = keys(tg[-1] if tg else 5.0)
    touch = np.load(Path(run).with_suffix(".touch.npy"))[:, :5]     # forces measured during the episode, not replayed
    mug = m.body("mug").id
    if V:           # moment the hand lets go = last touch
        V["t_open"] = np.flatnonzero(touch.max(1) > 0.3)[-1] / 30
    f1, f2, f3 = font(24, True), font(17), font(14)
    out = Path(run).with_suffix(f".part{idx[0]:05d}.mp4")
    pipe = None
    if still is None:
        pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                 "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", str(out)],
                                stdin=subprocess.PIPE)
    for i in idx:
        d.qpos[:] = Q[i]
        mujoco.mj_forward(m, d)
        big.update_scene(d, cam_at(K, i / 30))
        im = Image.fromarray(big.render())
        c = mujoco.MjvCamera()
        c.lookat[:] = d.xpos[mug] + [0, 0, 0.03]
        c.distance, c.azimuth, c.elevation = 0.42, 118, -14
        small.update_scene(d, c)
        im.paste(Image.fromarray(small.render()), (W - IW - 18, ys))
        dr = ImageDraw.Draw(im, "RGBA")
        if V:
            head_view(im, dr, V, i / 30, d.xpos[mug], f3)
        dr.rectangle([W - IW - 18, ys, W - 18, ys + IH], outline=(255, 255, 255, 220), width=2)
        dr.text((W - IW - 8, ys + 6), "mug close-up", font=f3, fill=(255, 255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0, 200))
        w = 24 + max(dr.textlength(title, f1), dr.textlength(sub, f2))
        dr.rounded_rectangle([18, 18, 18 + w, 84], 8, fill=(0, 0, 0, 140))
        dr.text((30, 24), title, font=f1, fill=(255, 255, 255, 255))
        dr.text((30, 56), sub, font=f2, fill=(215, 225, 235, 255))
        y0 = ys + IH + 10
        dr.rounded_rectangle([W - IW - 18, y0, W - 18, y0 + 138], 8, fill=(0, 0, 0, 140))
        dr.text((W - IW - 6, y0 + 5), "fingertip touch, right hand (N)", font=f3, fill=(255, 255, 255, 255))
        t = touch[max(0, i - 2):i + 3].mean(0)
        for k, (n, v) in enumerate(zip(SHORT, t)):
            y = y0 + 27 + 21 * k
            dr.text((W - IW - 6, y), n, font=f3, fill=(230, 230, 230, 255))
            dr.rectangle([W - IW + 50, y + 3, W - 80, y + 14], fill=(255, 255, 255, 40))
            dr.rectangle([W - IW + 50, y + 3, W - IW + 50 + (IW - 130) * min(v / 12, 1), y + 14], fill=(90, 200, 150, 255))
            dr.text((W - 70, y), f"{v:4.1f}", font=f3, fill=(255, 255, 255, 255))
        if still is not None:
            im.save(still.replace("%", f"{i / 30:.1f}"))
        else:
            pipe.stdin.write(im.tobytes())
    if pipe:
        pipe.stdin.close()
        assert pipe.wait() == 0
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="p1x_floor")
    ap.add_argument("--title", default="Unitree G1 + Wuji Hand 2")
    ap.add_argument("--sub", default="")
    ap.add_argument("--stills", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    VID.mkdir(exist_ok=True)
    run = str(Path(a.run).resolve())
    n = len(np.load(Path(run).with_suffix(".qpos.npy")))
    if a.stills:
        S = [min(n - 1, int(float(s) * 30)) for s in a.stills.split(",")]
        chunk((run, S, a.title, a.sub, str(VID / f"{a.out}_%s.png")))
        return
    parts = [list(map(int, p)) for p in np.array_split(np.arange(n), a.workers * 3)]
    with ProcessPoolExecutor(a.workers) as ex:
        files = list(ex.map(chunk, [(run, p, a.title, a.sub, None) for p in parts]))
    lst = Path(run).with_suffix(".parts.txt")
    lst.write_text("".join(f"file '{f}'\n" for f in files))
    out = VID / f"{a.out}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    "-movflags", "+faststart", str(out)], check=True)
    for f in [*files, lst]:
        Path(f).unlink()
    print("saved", out, n, "frames")


if __name__ == "__main__":
    main()
