"""Films from saved recordings (no simulation): the same push for the policy without and with recovery steps, and the four-lane comparison.

  film_step.py step --seed 91009      film_step.py stills --seed 91009
Every chunk runs in a fresh process: forking after the renderer has started can hang.
"""

import argparse
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import film_floor as ff

ff.NAMES["ppo"] = "PPO, trained without recovery steps"
ff.NAMES["step"] = "PPO, trained to take a recovery step"
_tag = ff.tag


def tag(dr, xy, s, f, fill, pad=8):
    s = s.replace(": learned, no script in the action", "")
    if s.startswith("Head camera finds"):
        s = "Same start, same two pushes of up to 120 N. Head camera finds the mug. Simulation, real speed."
    return _tag(dr, xy, s, f, fill, pad)


ff.tag = tag


def job(a):
    return ff.solo_chunk(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["step", "stills"])
    ap.add_argument("--seed", type=int, default=91009)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--times", default="")
    a = ap.parse_args()
    J = []
    for k, m in enumerate(("ppo", "step")):
        n = len(ff.load(m, "push", a.seed)["q"])
        if a.stage == "stills":
            ff.solo_chunk((m, "push", a.seed, [min(n - 1, int(float(t) * ff.FPS)) for t in a.times.split(",")], None))
            continue
        for j, p in enumerate(np.array_split(np.arange(n), 6)):
            J.append((m, "push", a.seed, [int(i) for i in p], str(ff.FILM / f"part_step_{k}_{j:03d}.mp4")))
    if J:
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
            ff.join(list(ex.map(job, J)), ff.FILM / "p1y_floor_step_push.mp4")
