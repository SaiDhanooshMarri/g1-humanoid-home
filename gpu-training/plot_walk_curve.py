"""Plot the G1 walking training curve from runs/<run>/log.csv (reward and episode length vs. steps).

When a session was lost and training resumed from an earlier checkpoint, the log contains the
abandoned steps too; only the line that leads to the final checkpoint is plotted.

  python plot_walk_curve.py --run g1_walk --out ../github/g1-humanoid-home/media/walk_training_curve.png
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent


def final_lineage(rows):
    kept = []
    for r in rows:
        while kept and kept[-1][0] >= r[0]:     # steps went back: drop the abandoned branch
            kept.pop()
        kept.append(r)
    return kept


def chunk_ends(rows, laptop_until=12e6, laptop_chunk=6e6, chunk=10e6):
    """Last logged point of every training chunk. Each chunk restarts all simulated robots, so the
    episode statistics dip at the start of a chunk; the end of a chunk is the fair measurement."""
    ends = {}
    for r in rows:
        s = r[0]
        k = ("L", int(s // laptop_chunk)) if s <= laptop_until else ("C", int((s - laptop_until - 1) // chunk))
        ends[k] = r
    return sorted(ends.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="g1_walk")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    with open(HERE / "runs" / a.run / "log.csv") as f:
        for r in csv.DictReader(f):
            rew, ln = float(r["eval_reward"]), float(r["episode_length"])
            if math.isnan(rew) or math.isnan(ln):
                continue
            rows.append((int(float(r["total_steps"])), rew, ln))
    rows = final_lineage(rows)
    steps = [s / 1e6 for s, _, _ in rows]
    ends = chunk_ends(rows)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for axis, idx, title, ylabel in ((ax[0], 1, "Episode reward", "reward"),
                                     (ax[1], 2, "Episode length (steps before a fall or timeout)", "steps")):
        v = [r[idx] for r in rows]
        axis.plot(steps, v, color="#c5d3ea", lw=0.7, label="every update (dips = chunk restarts)")
        axis.plot([e[0] / 1e6 for e in ends], [e[idx] for e in ends], color="#1f4e8c", lw=2.0, marker="o", ms=3.5,
                  label="end of each training chunk")
        axis.axvline(12, color="#999999", ls="--", lw=1)
        axis.text(12.5, axis.get_ylim()[0] + 0.05 * (axis.get_ylim()[1] - axis.get_ylim()[0]),
                  "laptop GPU | cloud GPU", color="#666666", fontsize=8)
        axis.set_title(title)
        axis.set_xlabel("environment steps (millions)")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3)
    ax[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Unitree G1 joystick walking, Brax PPO (MuJoCo Playground), 150 M steps", fontsize=12)
    fig.tight_layout()
    out = Path(a.out) if a.out else HERE / "videos" / f"{a.run}_training_curve.png"
    fig.savefig(out, dpi=130)
    print("saved", out, "| points", len(rows), "| final reward %.2f, length %.0f" % (rows[-1][1], rows[-1][2]))


if __name__ == "__main__":
    main()
