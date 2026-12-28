"""Film of the "pick the named object" policy: the command as text, the run in real time, the honest result, and the results card.

  obj_film.py --who shared --it 3        first held-out test start of each object, then one start with two different commands
The starts are fixed by rule (the first test seed of each object; the first test start for the pair), not chosen by outcome.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from PIL import Image, ImageDraw

import obj_task as ot
import obj_learn as ol

import film_floor as ff
from film_floor import FPS, H, W, Stage, cam_at, close, font, join, keys, tag, writer

FILM = ol.OUT / os.environ.get("OBJ_FILM", "film")
ff.FILM = FILM
SEG = [(93000, "mug"), (93001, "bottle"), (93002, "box"), (93003, "can")]


def segments():
    lay = ot.layout(93004)
    a, b = lay["objects"][0]["kind"], lay["objects"][1]["kind"]
    return SEG + [(93004, a), (93004, b)]


def record(a):
    seed, kind, pol = a
    f = FILM / f"rec_{seed}_{kind}.npz"
    if not f.exists():
        r, ep = ot.run("policy", seed, P=ol.load(pol), kind=kind, video=True, phys=1.0)
        np.savez_compressed(f, q=np.array(ep.frames, np.float32), touch=np.array(ep.touch_log, np.float32), meta=json.dumps(r, default=lambda o: o.item()))
    return str(f)


def chunk(a):
    seed, kind, idx, part, still = a
    lay = ot.layout(seed, kind)
    ot.set_layout(lay)
    st = Stage(True)
    z = np.load(FILM / f"rec_{seed}_{kind}.npz")
    q, touch, r = z["q"], z["touch"], json.loads(str(z["meta"]))
    on = np.flatnonzero(touch[:, :5].max(1) > 0.5)
    K = keys(on[0] / FPS + 0.5 if len(on) else 5.0)
    text = ot.command(lay["kind"], lay["mat"], seed)
    f1, f2, f3 = font(36, True), font(22), font(24, True)
    pipe = None if still else writer(part)
    for i in idx:
        st.set(q[min(i, len(q) - 1)])
        st.big.update_scene(st.d, cam_at(K, i / FPS), st.all)
        im = Image.fromarray(st.big.render())
        im.paste(st.closeup(), (W - 480, 24))
        dr = ImageDraw.Draw(im, "RGBA")
        dr.rectangle([W - 480, 24, W - 24, 294], outline=(255, 255, 255, 230), width=2)
        shown = text[:max(1, int(len(text) * min(1.0, (i / FPS + 0.1) / 1.5)))]
        tag(dr, (24, 20), "> " + shown, f1, (0, 0, 0, 175), 12)
        tag(dr, (24, 88), "One learned policy for all four objects. The command is matched by a fixed grammar. Left and right as the robot sees them. Real speed.", f2, (0, 0, 0, 140))
        if i >= len(q) - 1:
            word = "done" if r["success"] else ("robot fell" if r["fell"] else ("placed, but off the mat" if r["success_place"] else "not placed"))
            tag(dr, (24, 136), word, f3, ff.GREEN if r["success"] else ff.RED)
        if still:
            im.convert("RGB").resize((960, 540)).save(f"{part}_{i / FPS:04.1f}.jpg", quality=88)
        else:
            pipe.stdin.write(im.tobytes())
    close(pipe)
    return part


def card(tab, out):
    im = Image.new("RGB", (W, H), (20, 25, 31))
    dr = ImageDraw.Draw(im)
    dr.text((80, 56), "Success on 100 new starts per object", font=font(48, True), fill=(245, 245, 245))
    dr.text((80, 124), "Right object on the named mat, standing, nothing else knocked over. Random mass and friction. Small text: 95 % interval.",
            font=font(21), fill=(165, 172, 180))
    X = [620, 860, 1100, 1340, 1580]
    for x, k in zip(X, [*ol.KINDS, "all"]):
        dr.text((x, 200), k, font=font(28, True), fill=(200, 208, 216))
    names = [("teacher", "Scripted controller", "whole-body IK, exact pose"), ("ppo", "One policy, after PPO", "practised on its own on a GPU"),
             ("tryold0", "Before PPO", "learned from the script only"), ("single", "One policy per object", "learned from the script only"),
             ("mugppo", "Mug policy, unchanged", "never saw the other objects")]
    if not any(k.startswith("ppo") for k in tab):
        names[1:3] = [("shared", "One policy for all", "learned from all episodes")]
    y = 260
    for key, a, b in names:
        t = next((tab[k] for k in sorted(tab, reverse=True) if k.startswith(key)), None)      # latest round of an arm
        if not t:
            continue
        dr.line([80, y, 1840, y], fill=(60, 66, 74))
        dr.text((80, y + 24), a, font=font(28, True), fill=(245, 245, 245))
        dr.text((80, y + 64), b, font=font(20), fill=(165, 172, 180))
        for x, k in zip(X, [*ol.KINDS, "all"]):
            v = t[k]
            dr.text((x, y + 20), f"{100 * v['ok'] / max(v['n'], 1):.0f} %", font=font(38, True), fill=(245, 245, 245))
            dr.text((x, y + 72), f"{100 * v['ci95'][0]:.0f}-{100 * v['ci95'][1]:.0f} %", font=font(20), fill=(165, 172, 180))
        y += 122
    dr.text((80, y + 40), "Simulation only. The object's pose comes from the simulator with camera-like error, not from the camera network.", font=font(21), fill=(165, 172, 180))
    dr.text((80, y + 74), "The scripted controller taught the policies. Commands follow a small fixed grammar, no general language understanding.", font=font(21), fill=(165, 172, 180))
    im.save(FILM / "card.png")
    p = writer(out)
    for _ in range(6 * FPS):
        p.stdin.write(im.tobytes())
    close(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--who", default="shared")
    ap.add_argument("--it", type=int, default=-1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stills", type=int, default=0)
    ap.add_argument("--teacher", type=int, default=0)
    a = ap.parse_args()
    FILM.mkdir(parents=True, exist_ok=True)
    it = a.it if a.it >= 0 else json.loads((ol.OUT / "chosen.json").read_text())[a.who]
    S = segments()
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1, mp_context=get_context("spawn")) as ex:
        list(ex.map(record, [(s, k, str(ol.pol_path(a.who, it, k))) for s, k in S]))
        J = []
        for j, (s, k) in enumerate(S):
            n = len(np.load(FILM / f"rec_{s}_{k}.npz")["q"])
            J.append((s, k, [int(n * u) for u in (0.12, 0.28, 0.5, 0.72, 0.99)], str(FILM / f"still_{j}_{k}"), True))
            if not a.stills:
                N = n + int(1.5 * FPS)
                for c, i in enumerate(range(0, N, 150)):
                    J.append((s, k, list(range(i, min(i + 150, N))), str(FILM / f"part_{j}_{c:02d}.mp4"), False))
        J = [x for x in J if x[4] or not ff.Path(x[3]).exists() or ff.Path(x[3]).stat().st_size < 1000]
        list(ex.map(chunk, J))
    if not a.stills:
        f = ol.OUT / ("final_test.json" if a.who == "ppo" else "table_test.json")
        parts = sorted(str(p) for p in FILM.glob("part_*.mp4"))
        if f.exists():
            tab = json.loads(f.read_text())
            card(tab.get("policies", tab), FILM / "zcard.mp4")
            parts.append(str(FILM / "zcard.mp4"))
        join(parts, FILM / f"p1z_named_object{'_ppo' if a.who == 'ppo' else ''}.mp4")


if __name__ == "__main__":
    main()
