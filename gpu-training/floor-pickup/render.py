"""Render a saved episode (qpos at 30 fps) to MP4 or still PNGs. Never opens a viewer.

Usage: render.py RUN.json --cams task_front,task_close [--stills 0.2,0.5] [--out NAME]
The camera can switch during the clip: --cams a,b,c splits the clip into equal parts.
A small caption with the task name and live touch readings is drawn in the corner.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import home_scene as hs

HERE = Path(__file__).resolve().parent
VID = HERE.parent / "videos"


def caption(img, lines):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    h = 30 * len(lines) + 14
    dr.rectangle([16, 16, 560, 16 + h], fill=(0, 0, 0, 120))
    for i, t in enumerate(lines):
        dr.text((28, 24 + 30 * i), t, fill=(255, 255, 255, 255), font=font)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--cams", default="task_front")
    ap.add_argument("--stills", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--title", default="")
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    run = Path(a.run)
    meta = json.loads(run.read_text())
    Q = np.load(run.with_suffix(".qpos.npy"))
    m, d = hs.build(meta["task"])
    rd = mujoco.Renderer(m, 720, 1280)
    opt = mujoco.MjvOption()
    cams = a.cams.split(",")
    touch = [m.sensor_adr[m.sensor(f"r_{f}_touch").id] for f in ("thumb", "index_finger", "middle_finger",
                                                                   "ring_finger", "pinky")]
    touchL = [m.sensor_adr[m.sensor(f"l_{f}_touch").id] for f in ("thumb", "index_finger", "middle_finger",
                                                                    "ring_finger", "pinky")]

    def frame(i, cam):
        d.qpos[:] = Q[i]
        mujoco.mj_forward(m, d)
        rd.update_scene(d, cam, opt)
        img = rd.render()
        tR = d.sensordata[touch]
        tL = d.sensordata[touchL]
        lines = [a.title or meta["task"], f"t = {i / 30:4.1f} s",
                 "touch R [N]: " + " ".join(f"{v:4.1f}" for v in tR),
                 "touch L [N]: " + " ".join(f"{v:4.1f}" for v in tL)]
        return caption(img, lines)

    name = a.out or run.stem
    if a.stills:
        for s in a.stills.split(","):
            i = min(int(float(s) * 30), len(Q) - 1)
            for cam in cams:
                Image.fromarray(frame(i, cam)).save(VID / f"{name}_{cam}_{s}s.png")
        print("stills saved")
        return
    step = max(1, int(round(a.speed)))
    idx = list(range(0, len(Q), step))
    w = imageio.get_writer(VID / f"{name}.mp4", fps=30, quality=8, macro_block_size=8)
    for k, i in enumerate(idx):
        cam = cams[min(k * len(cams) // len(idx), len(cams) - 1)]
        w.append_data(frame(i, cam))
    w.close()
    print("saved", VID / f"{name}.mp4", len(idx), "frames")


if __name__ == "__main__":
    main()
