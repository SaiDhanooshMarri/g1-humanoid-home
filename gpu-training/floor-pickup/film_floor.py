"""1080p films of the floor pick-up.

  film_floor.py pick   --name test             choose the film seeds from the finished test (rule below)
  film_floor.py record --what push:90012,...   simulate those episodes again with logging, one file per method
  film_floor.py lanes                          four robots in one room, one block per disturbance, then the results card
  film_floor.py solo   --method ppo --cond push

Each robot was simulated alone in its own copy of the scene. The film draws the recorded runs side by side in one room.
Film seeds: the first test seed on which every method has its most common result for that disturbance, so that the film
shows typical runs and not the best ones.
Concepts used: camera key-framing with smooth-step interpolation; replay of logged joint positions.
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
from compare_floor import OUT, episode
from render_floor import cam_at, keys

FILM = OUT / "film"
W, H, FPS = 1920, 1080, 30
NAMES = dict(scripted="Scripted controller", dagger="Imitation (DAgger reach)", clone="Imitation, whole body", ppo="PPO, whole body",
             planner="Rule-based planner + scripted skills", planner_ppo="Rule-based planner + PPO")
CONDS = dict(none="No disturbance", push="Two pushes of up to 120 N on the torso", moved="Mug moved 4 cm while the hand comes near",
             slip="Mug slips in the hand")
LANES = os.environ.get("LANES", "scripted,dagger,ppo,planner_ppo").split(",")
LANE_X = [-2.75, -0.95, 0.85, 2.65]


def font(size, bold=False):
    import matplotlib
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


GREEN, RED, AMBER = (60, 170, 95, 235), (200, 65, 60, 235), (225, 150, 40, 235)


def rows(name):
    return [json.loads(x) for x in (OUT / f"{name}.jsonl").read_text().splitlines()]


def pick(name):
    R = rows(name)
    out = {}
    for c in ("push", "moved", "slip"):
        X = {(r["method"], r["seed"]): bool(r["success"]) for r in R if r["cond"] == c}
        seeds = sorted({s for _, s in X})
        usual = {m: np.mean([X[m, s] for s in seeds if (m, s) in X]) >= 0.5 for m in LANES}
        out[c] = max(seeds, key=lambda s: (sum(X.get((m, s)) == usual[m] for m in LANES), -s))
    FILM.mkdir(parents=True, exist_ok=True)
    (FILM / "seeds.json").write_text(json.dumps(out))
    print("film seeds", out)
    return out


def record(a):
    m, c, s = a
    f = FILM / f"{c}_{m}_{s}.npz"
    if not f.exists():
        r, ep = episode(m, c, s, video=True)
        ev = {k: ep.ev.get(k) for k in ("move", "slip") if ep.ev.get(k) is not None}
        if c == "push":
            ev["push"] = [float(p[0] + ep.t0) for p in ep.push]
        meta = dict(method=m, cond=c, seed=s, success=bool(r["success"]), fell=bool(r["fell"]), placed=bool(r["placed"]), standing=bool(r["standing"]), ev=ev,
                    plan=r.get("plan", []), time=r["sim_time"])
        np.savez_compressed(f, q=np.array(ep.frames, np.float32), touch=np.array(ep.touch_log, np.float32),
                            meta=json.dumps(meta, default=lambda o: o.item()))
    return str(f)


def load(m, c, s):
    z = np.load(FILM / f"{c}_{m}_{s}.npz")
    return dict(q=z["q"], touch=z["touch"], **json.loads(str(z["meta"])))


class Stage:
    """The room with the furniture in the middle taken out, and one copy of robot, sideboard and mug per lane."""

    def __init__(self, solo):
        self.m, self.d = hs.build("floor")
        m = self.m
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        m.vis.quality.shadowsize = 4096
        m.vis.headlight.ambient[:] = 0.34
        m.vis.headlight.diffuse[:] = 0.45
        mujoco.mj_forward(m, self.d)
        for g in range(m.ngeom):
            n = m.geom(g).name
            if m.geom_group[g] > 2:
                continue
            lane = m.geom_bodyid[g] != 0 and m.body_rootid[m.geom_bodyid[g]] in (m.body("pelvis").id, m.body("mug").id)
            if lane or n.startswith(("sideboard", "sb_")):
                m.geom_group[g] = 1
            elif solo:
                m.geom_group[g] = 0
            else:       # keep the shell and what stands along the north wall; clear the floor for the robots
                keep = n.startswith(("floor", "wall_n", "wall_e", "wall_w", "baseboard_n", "baseboard_e", "baseboard_w", "window", "bed_",
                                     "nightstand", "table_lamp")) and not n.startswith(("floor_lamp", "bedroom_rug")) or (self.d.geom_xpos[g][1] > 2.6 and "leaves" not in n and "pot" not in n)
                m.geom_group[g] = 0 if keep else 3
        self.big = mujoco.Renderer(m, H, W, max_geom=20000)
        self.small = mujoco.Renderer(m, 270, 456)
        for r in (self.big, self.small):
            r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self.room, self.lane, self.all = (mujoco.MjvOption() for _ in range(3))
        self.room.geomgroup[:] = 0
        self.room.geomgroup[0] = 1
        self.lane.geomgroup[:] = 0
        self.lane.geomgroup[1] = 1
        self.pert = mujoco.MjvPerturb()

    def set(self, q):
        self.d.qpos[:] = q
        mujoco.mj_forward(self.m, self.d)

    def closeup(self):
        c = mujoco.MjvCamera()
        c.lookat[:] = self.d.body("mug").xpos + [0, 0, 0.03]
        low = float(np.clip((0.45 - self.d.body("mug").xpos[2]) / 0.25, 0, 1))       # from the other side while the sideboard is in the way
        c.distance, c.azimuth, c.elevation = 0.55 + 0.1 * low, 118 - 62 * low, -16
        self.small.update_scene(self.d, c, self.all)
        return Image.fromarray(self.small.render())

    def lanes(self, Q, cam):
        self.set(Q[0])
        self.big.update_scene(self.d, cam, self.room)
        S, small = self.big.scene, []
        for q, x in zip(Q, LANE_X):
            self.set(q)
            n0 = S.ngeom
            mujoco.mjv_addGeoms(self.m, self.d, self.lane, self.pert, int(mujoco.mjtCatBit.mjCAT_ALL), S)
            for i in range(n0, S.ngeom):
                S.geoms[i].pos[0] += x
                S.geoms[i].pos[1] -= 0.9
            small.append(self.closeup())
        return Image.fromarray(self.big.render()), small


def tag(dr, xy, s, f, fill, pad=8):
    w = dr.textlength(s, f)
    dr.rounded_rectangle([xy[0], xy[1], xy[0] + w + 2 * pad, xy[1] + f.size + 2 * pad - 2], 6, fill=fill)
    dr.text((xy[0] + pad, xy[1] + pad - 3), s, font=f, fill=(255, 255, 255, 255))


def happening(L, t):
    """What is going on in this lane right now: (text, colour) or None."""
    T = len(L["q"]) / FPS
    if t >= T - 0.05:
        if L["success"]:
            return "mug placed", GREEN
        return ("robot fell" if L["fell"] else "robot tipped over" if not L["standing"] else "mug not placed"), RED
    for k, txt, dur in (("push", "push", 0.7), ("move", "mug moved", 1.2), ("slip", "mug slips", 1.2)):
        for t0 in np.atleast_1d(L["ev"].get(k, [])):
            if t0 <= t < t0 + dur:
                return txt, AMBER
    for t0, a, why in reversed(L["plan"]):
        if a not in ("squat", "stand", "place", "rest", "grasp") and t0 <= t < t0 + 3:
            return f"planner: {a}", (70, 110, 190, 235)
    return None


def lane_chunk(a):
    c, s, idx, part = a
    st, L = Stage(False), [load(m, c, s) for m in LANES]
    f1, f2, f3 = font(32, True), font(21, True), font(19)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0.25, -0.75, 0.32), 5.0, 90, -14
    st.m.vis.global_.fovy = 45
    pipe = writer(part) if part else None
    for i in idx:
        im, small = st.lanes([l["q"][min(i, len(l["q"]) - 1)] for l in L], cam)
        dr = ImageDraw.Draw(im, "RGBA")
        tag(dr, (24, 20), f"Same start, same disturbance: {CONDS[c]}", f1, (0, 0, 0, 165), 12)
        tag(dr, (24, 82), "Unitree G1 picks a mug off the floor. Each robot was simulated alone; runs shown together. Real speed.", f3, (0, 0, 0, 140))
        for k, (l, sm) in enumerate(zip(L, small)):
            x = 18 + k * 476
            im.paste(sm, (x, H - 288))
            dr.rectangle([x, H - 288, x + 456, H - 18], outline=(255, 255, 255, 230), width=2)
            tag(dr, (x, H - 330), NAMES[l["method"]], f2, (0, 0, 0, 175))
            h = happening(l, i / FPS)
            if h:
                tag(dr, (x + 8, H - 280), h[0], f2, h[1])
            dr.text((x + 446, H - 44), f"{min(i / FPS, len(l['q']) / FPS):.1f} s", font=f3, anchor="ra", fill=(255, 255, 255, 255),
                    stroke_width=2, stroke_fill=(0, 0, 0, 200))
        if pipe:
            pipe.stdin.write(im.tobytes())
        else:
            im.save(FILM / f"still_{c}_{i / FPS:04.1f}.png")
    close(pipe)
    return part


def solo_chunk(a):
    m, c, s, idx, part = a
    st, L = Stage(True), load(m, c, s)
    on = np.flatnonzero(L["touch"][:, :5].max(1) > 0.5)
    K = keys(on[0] / FPS + 0.5 if len(on) else 5.0)
    f1, f2, f3 = font(34, True), font(22), font(20, True)
    pipe = writer(part) if part else None
    for i in idx:
        st.set(L["q"][i])
        st.big.update_scene(st.d, cam_at(K, i / FPS), st.all)
        im = Image.fromarray(st.big.render())
        im.paste(st.closeup(), (W - 480, 24))
        dr = ImageDraw.Draw(im, "RGBA")
        dr.rectangle([W - 480, 24, W - 24, 294], outline=(255, 255, 255, 230), width=2)
        tag(dr, (24, 20), NAMES[m] + (": learned, no script in the action" if m in ("ppo", "clone") else ""), f1, (0, 0, 0, 165), 12)
        tag(dr, (24, 84), f"Head camera finds the mug. {CONDS[c]}. Seed {s}. Real speed.", f2, (0, 0, 0, 140))
        h = happening(L, i / FPS)
        if h:
            tag(dr, (W - 472, 32), h[0], f3, h[1])
        if pipe:
            pipe.stdin.write(im.tobytes())
        else:
            im.save(FILM / f"still_solo_{m}_{c}_{i / FPS:04.1f}.png")
    close(pipe)
    return part


def card(name):
    """Results table: success with 95 % interval, falls and time, for every method and disturbance."""
    T = {(t["cond"], t["method"]): t for t in json.loads((OUT / f"{name}_table.json").read_text())}
    M, C = [m for m in NAMES if any(k[1] == m for k in T)], [c for c in CONDS if any(k[0] == c for k in T)]
    im = Image.new("RGB", (W, H), (22, 26, 32))
    dr = ImageDraw.Draw(im)
    f0, f1, f2, f3 = font(46, True), font(27, True), font(38, True), font(21)
    n = max(t["n"] for t in T.values())
    dr.text((80, 56), f"Success on {n} new starts per method and disturbance", font=f0, fill="white")
    dr.text((80, 122), "Same starts, head camera, random mug weight and friction, and success rule for all. Small text: 95 % interval, falls, median time.",
            font=f3, fill=(170, 180, 190))
    x0, cw, y0, rh = 620, 305, 190, 118
    for j, c in enumerate(C):
        dr.text((x0 + j * cw, y0), dict(none="No disturbance", push="Pushes", moved="Mug moved", slip="Mug slips")[c], font=f1, fill=(200, 210, 220))
    for i, m in enumerate(M):
        y = y0 + 56 + i * rh
        dr.line([80, y - 6, W - 80, y - 6], fill=(60, 68, 78))
        words = NAMES[m].split(" + ")
        dr.text((80, y + 14), words[0] + (" +" if len(words) > 1 else ""), font=f1, fill="white")
        if len(words) > 1:
            dr.text((80, y + 48), words[1], font=f1, fill="white")
        for j, c in enumerate(C):
            t = T.get((c, m))
            if t:
                best = t["ok"] / t["n"] == max(T[c, q]["ok"] / T[c, q]["n"] for q in M if (c, q) in T)
                dr.text((x0 + j * cw, y + 8), f"{100 * t['ok'] / t['n']:.0f} %", font=f2, fill=(120, 215, 150) if best else "white")
                lo, hi = t["ci95"]
                k = 100 if hi <= 1 else 1
                dr.text((x0 + j * cw, y + 58), f"{k * lo:.0f}-{k * hi:.0f} %, {t['fell']} falls, " + (f"{t['time_s']:.0f} s" if t["time_s"] else "-"),
                        font=f3, fill=(170, 180, 190))
    y = y0 + 70 + len(M) * rh
    for q in ("Simulation only. The scripted controller, the DAgger version and the scripted-skill planner use whole-body IK and exact joint state.",
              "The planner is a set of written rules, not a language model. It may try again after a lost mug; the script and PPO alone may not once standing."):
        dr.text((80, y), q, font=f3, fill=(170, 180, 190))
        y += 32
    im.save(FILM / "card.png")
    return im


def writer(p):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(p)], stdin=subprocess.PIPE)


def close(pipe):
    if pipe:
        pipe.stdin.close()
        assert pipe.wait() == 0


def join(parts, out):
    lst = FILM / "parts.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart",
                    str(out)], check=True)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pick", "record", "lanes", "solo", "card"])
    ap.add_argument("--name", default="test")
    ap.add_argument("--what", default="", help="cond:seed,... (default: the picked seeds)")
    ap.add_argument("--method", default="ppo")
    ap.add_argument("--cond", default="push")
    ap.add_argument("--stills", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    FILM.mkdir(parents=True, exist_ok=True)
    if a.stage == "pick":
        return pick(a.name)
    if a.stage == "card":
        return card(a.name)
    seeds = {k: int(v) for k, v in (x.split(":") for x in a.what.split(","))} if a.what else json.loads((FILM / "seeds.json").read_text())
    with ProcessPoolExecutor(a.workers) as ex:
        if a.stage == "record":
            print("\n".join(ex.map(record, [(m, c, s) for c, s in seeds.items() for m in LANES])))
            return
        J = []
        if a.stage == "solo":
            n = len(load(a.method, a.cond, seeds[a.cond])["q"])
            base = [(a.method, a.cond, seeds[a.cond])]
            lens, fn = [n], solo_chunk
        else:
            base = list(seeds.items())
            lens = [min(45 * FPS, max(len(load(m, c, s)["q"]) for m in LANES)) + FPS for c, s in base]
            fn = lane_chunk
        if a.stills:
            for b, n in zip(base, lens):
                fn((*b, [min(n - 1, int(float(x) * FPS)) for x in a.stills.split(",")], None))
            return
        for k, (b, n) in enumerate(zip(base, lens)):
            for j, p in enumerate(np.array_split(np.arange(n), a.workers * 3)):
                J.append((*b, [int(i) for i in p], str(FILM / f"part_{a.stage}_{k}_{j:03d}.mp4")))
        parts = list(ex.map(fn, J))
    if a.stage == "lanes":
        im, p = card(a.name), str(FILM / "part_card.mp4")
        w = writer(p)
        for _ in range(9 * FPS):
            w.stdin.write(im.tobytes())
        close(w)
        parts.append(p)
        join(parts, FILM / "p1y_floor_compare.mp4")
    else:
        join(parts, FILM / f"p1y_floor_{a.method}_{a.cond}.mp4")
    for p in parts:
        Path(p).unlink()


if __name__ == "__main__":
    main()
