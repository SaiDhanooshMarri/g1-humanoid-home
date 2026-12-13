"""Procedural textures for the realistic room (no downloads).

Generates tileable PNGs into ``assets/textures/`` using numpy + Pillow:
wood-plank floor, plaster wall, sofa fabric, rug, light wood, dark wood,
kitchen tiles, ceramic, and a soft sky gradient for the skybox.

Run directly to (re)generate:
    python textures.py
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

TEX_DIR = Path(__file__).resolve().parent / "assets" / "textures"

NAMES = ("floor_wood", "wall_plaster", "fabric", "rug", "wood_light",
         "wood_dark", "tiles", "ceramic", "sky", "counter_stone")


def _tileable_noise(size, scale, rng, octaves=4):
    """Sum of periodic value-noise octaves -> tileable noise in [0, 1]."""
    out = np.zeros((size, size), dtype=np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        cells = max(2, int(scale * (2 ** o)))
        grid = rng.random((cells, cells)).astype(np.float32)
        # Bilinear upsample with wraparound -> seamless.
        coords = np.arange(size) * cells / size
        i0 = np.floor(coords).astype(int)
        f = coords - i0
        f = f * f * (3 - 2 * f)
        i1 = (i0 + 1) % cells
        g00 = grid[np.ix_(i0, i0)]
        g01 = grid[np.ix_(i0, i1)]
        g10 = grid[np.ix_(i1, i0)]
        g11 = grid[np.ix_(i1, i1)]
        fy = f[:, None]
        fx = f[None, :]
        layer = (g00 * (1 - fx) + g01 * fx) * (1 - fy) + (g10 * (1 - fx) + g11 * fx) * fy
        out += amp * layer
        total += amp
        amp *= 0.5
    return out / total


def _to_img(rgb):
    return Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8))


def _colorize(t, c0, c1):
    c0 = np.array(c0, np.float32)
    c1 = np.array(c1, np.float32)
    return c0 + (c1 - c0) * t[..., None]


def _wood_grain(size, rng, base0, base1, rings=40.0):
    """Long, fine grain along x (texture u), tileable.

    Mixes thin sinusoidal growth rings (gently warped by low-frequency noise)
    with straight fibre streaks, so it reads as planed wood rather than waves.
    """
    n = _tileable_noise(size, 2, rng, 3)
    y = np.linspace(0, 1, size, endpoint=False)[:, None]
    x = np.linspace(0, 1, size, endpoint=False)[None, :]
    grain = np.sin(2 * np.pi * (rings * y + 0.6 * n + 0.08 * np.sin(2 * np.pi * x)))
    grain = (0.5 + 0.5 * grain) ** 3                 # thin dark lines
    fibres = _tileable_noise(size, 96, rng, 3)[:, :1]  # one column -> straight streaks
    fibres = np.broadcast_to(fibres, (size, size))
    fine = _tileable_noise(size, 128, rng, 2)
    t = np.clip(0.55 + 0.25 * (fibres - 0.5) * 2 - 0.25 * grain + 0.25 * (n - 0.5)
                + 0.08 * (fine - 0.5), 0, 1)
    return _colorize(t, base0, base1)


def floor_wood(size, rng):
    planks = 6                      # planks across the tile (v direction)
    img = np.zeros((size, size, 3), np.float32)
    ph = size // planks
    for p in range(planks):
        tone = rng.uniform(-0.06, 0.06)
        g = _wood_grain(size, rng, (0.36 + tone, 0.22 + tone, 0.12), (0.62 + tone, 0.42 + tone, 0.24))
        # Stagger plank end joints along u.
        shift = int(rng.integers(0, size))
        g = np.roll(g, shift, axis=1)
        end = size if p == planks - 1 else (p + 1) * ph  # last plank fills the remainder
        img[p * ph:end] = g[p * ph:end]
        img[p * ph:p * ph + 2] *= 0.72                     # seam between planks
        img[p * ph:end, shift % size:(shift % size) + 2] *= 0.75  # end joint
    return img


def wall_plaster(size, rng):
    n = _tileable_noise(size, 8, rng, 5)
    return _colorize(n, (0.86, 0.83, 0.77), (0.95, 0.93, 0.88))


def fabric(size, rng):
    y, x = np.mgrid[0:size, 0:size]
    weave = 0.5 + 0.25 * np.sin(2 * np.pi * x / 4) * np.sin(2 * np.pi * y / 4)
    n = _tileable_noise(size, 16, rng, 3)
    t = np.clip(0.6 * weave + 0.4 * n, 0, 1)
    return _colorize(t, (0.18, 0.28, 0.36), (0.32, 0.44, 0.54))


def rug(size, rng):
    y, x = (np.mgrid[0:size, 0:size] / size).astype(np.float32)
    d = np.maximum(np.abs(x - 0.5), np.abs(y - 0.5))      # square rings
    base = np.full((size, size, 3), (0.55, 0.18, 0.16), np.float32)
    band = (np.sin(2 * np.pi * d * 10) > 0.6)
    base[band] = (0.88, 0.78, 0.55)
    border = d > 0.44
    base[border] = (0.20, 0.14, 0.24)
    diamond = (np.abs(x - 0.5) + np.abs(y - 0.5)) < 0.16
    base[diamond] = (0.15, 0.30, 0.42)
    n = _tileable_noise(size, 48, rng, 2)[..., None]
    return base * (0.85 + 0.3 * n)


def wood_light(size, rng):
    return _wood_grain(size, rng, (0.58, 0.43, 0.27), (0.84, 0.70, 0.50), rings=24)


def wood_dark(size, rng):
    return _wood_grain(size, rng, (0.14, 0.08, 0.05), (0.36, 0.23, 0.14), rings=30)


def tiles(size, rng):
    n_t = 4
    img = np.zeros((size, size, 3), np.float32)
    ts = size // n_t
    for i in range(n_t):
        for j in range(n_t):
            tone = rng.uniform(0.88, 0.97)
            img[i * ts:(i + 1) * ts, j * ts:(j + 1) * ts] = (tone, tone, tone * 0.98)
    y, x = np.mgrid[0:size, 0:size]
    grout = ((x % ts) < 4) | ((y % ts) < 4)
    img[grout] = (0.55, 0.55, 0.52)
    return img


def ceramic(size, rng):
    n = _tileable_noise(size, 6, rng, 3)
    return _colorize(n, (0.90, 0.90, 0.88), (0.98, 0.98, 0.97))


def counter_stone(size, rng):
    n = _tileable_noise(size, 12, rng, 6)
    speck = (rng.random((size, size)) > 0.985).astype(np.float32)
    t = np.clip(n - 0.4 * speck, 0, 1)
    return _colorize(t, (0.22, 0.22, 0.24), (0.48, 0.47, 0.46))


def sky(size, rng):
    """Vertical gradient (used as a 'gradient'-style skybox image)."""
    t = np.linspace(0, 1, size, dtype=np.float32)[:, None, None]
    top = np.array((0.45, 0.65, 0.92), np.float32)
    bot = np.array((0.92, 0.94, 0.96), np.float32)
    img = top * (1 - t) + bot * t
    return np.broadcast_to(img, (size, size, 3)).copy()


GENERATORS = {
    "floor_wood": (floor_wood, 1024),
    "wall_plaster": (wall_plaster, 512),
    "fabric": (fabric, 512),
    "rug": (rug, 1024),
    "wood_light": (wood_light, 512),
    "wood_dark": (wood_dark, 512),
    "tiles": (tiles, 512),
    "ceramic": (ceramic, 256),
    "sky": (sky, 256),
    "counter_stone": (counter_stone, 512),
}


def generate_all(force=False):
    """Write every texture PNG; returns {name: path}. Skips existing unless force."""
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for i, (name, (fn, size)) in enumerate(GENERATORS.items()):
        path = TEX_DIR / f"{name}.png"
        if force or not path.exists():
            rng = np.random.default_rng(1000 + i)
            img = _to_img(fn(size, rng))
            if name in ("fabric", "wall_plaster"):
                img = img.filter(ImageFilter.GaussianBlur(0.6))
            img.save(path)
        paths[name] = path
    return paths


if __name__ == "__main__":
    for name, path in generate_all(force=True).items():
        print(f"{name:14s} -> {path}")
