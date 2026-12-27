"""Recovery steps for the G1 floor pick-up: what the GPU training scene and the full scene share.

The trained pick-up policy stays. A second, "recovery" network is added to its output, blended in by a gate h (0..1) that opens
when the capture point nears the edge of the feet and closes again within about a second. No step is scripted: which foot moves,
where and when comes from the network alone. The balance input is measured from the feet as they stand now.

Concepts used: capture point / extrapolated centre of mass (Pratt et al.; Hof); residual policy learning.
"""
import numpy as np

FOOT = (0.085, 0.035)          # half length and width of the sole (m); its centre lies 0.035 m ahead of the ankle body
AHEAD, H_KEEP = 0.035, 0.985
N_BASE, N_EXTRA = 131, 16
R_SCALE = np.r_[np.tile([0.10, 0.10, 0.06, 0.20, 0.10, 0.08], 2), np.full(3, 0.05), np.full(14, 0.05), np.full(6, 0.04), 0.5].astype(np.float32)


# The recovery network speaks in leg flexion: its knee output also moves hip and ankle of that leg by half as much the other way, so that
# exploration noise lifts and lowers a foot instead of only shaking single joints. Columns = network output, rows = joints.
MIX = np.eye(36, dtype=np.float32)
for _k in (0, 6):
    MIX[_k, _k + 3] = MIX[_k + 4, _k + 3] = -0.5
UNMIX = np.linalg.inv(MIX).astype(np.float32)


def support(xp, com, v, feet, z):
    """feet: 2 x 2 sole centres. Returns how far the capture point is outside the feet (m, negative inside) and the vector to it."""
    cp = com + v * xp.sqrt(xp.maximum(z, 0.2) / 9.81)
    b = xp.asarray(FOOT)
    lo, hi = feet.min(0) - b, feet.max(0) + b
    return xp.maximum(cp - hi, lo - cp).max(), cp - xp.clip(cp, lo, hi), cp


def gate(xp, h, out):
    return xp.maximum(1 / (1 + xp.exp(-(out + 0.005) / 0.006)), h * H_KEEP)


def extra(xp, h, out, cp, v, feet, height, pel):
    c = feet.mean(0)
    return xp.concatenate([xp.stack([h, xp.clip(out * 10, -2, 4)]), xp.clip((cp - c) * 8, -4, 4), xp.clip(v * 2, -4, 4),
                           ((feet - pel[:2]) * 4).reshape(-1), xp.clip(height * 20, 0, 3), (height < 0.004).astype(xp.float32),
                           xp.stack([(feet[0, 1] - feet[1, 1]) * 4, (pel[2] - 0.6) * 4])])


def mlp(P, x):
    """numpy version of the whole policy: pick-up network, network added by PPO, gated recovery network."""
    elu = lambda h: np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
    n0 = np.clip((x[:N_BASE] - P["mu"]) / P["sd"], -8, 8)
    h, n = n0, int(P["layers"])
    for i in range(n):
        h = h @ P[f"w{i}"] + P[f"b{i}"]
        h = elu(h) if i < n - 1 else h
    a = h * P["a_sd"] + P["a_mu"]
    if "r_scale" in P:
        h = n0 / 2
        for i in range(3):
            h = h @ P[f"r{i}"] + P[f"c{i}"]
            h = elu(h) if i < 2 else h
        a = a + h * P["r_scale"]
    if "q0" in P:
        h = np.r_[n0 / 2, x[N_BASE:]]
        for i in range(3):
            h = h @ P[f"q{i}"] + P[f"d{i}"]
            h = elu(h) if i < 2 else h
        a = a + x[N_BASE] * (P["q_mix"] @ (h * P["q_scale"]))
    return a
