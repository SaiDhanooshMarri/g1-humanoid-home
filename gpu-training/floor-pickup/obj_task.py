"""Pick the object named in a short command off the floor and set it down on the named mat (G1 + Wuji hand).

Four objects made of plain shapes stand on the floor: mug, bottle, box, can. Two of them are within reach of the right hand,
15 cm apart, and either can be the one that is asked for; the other two stand further left. Three mats lie on the sideboard.
Command -> (object, mat) is a small fixed grammar (`parse`), not general language understanding. The named object is
looked up in the list of seen objects; the policy gets its pose, kind and size, the mat, and where the neighbour stands.
The object's pose comes from the simulator with camera-like error; the head-camera network only knows the mug so far.

Teacher (demonstrations and baseline only): the scripted controller of task_floor.py. Policy: one network at 100 Hz, as in whole_body.py.

Concepts used: goal-conditioned imitation (DAgger, Ross, Gordon, Bagnell); others as listed in whole_body.py.
"""

from __future__ import annotations

import re

import mujoco
import numpy as np

import expert
import g1_wuji
import home_scene as hs
import perception
import task_floor
import whole_body as wb

KINDS = ["mug", "bottle", "box", "can"]
PLACES = {"left": -0.07, "middle": -0.22, "right": -0.37}
PLACE_X = 0.53
SIZE = dict(mug=(0.040, 0.050), bottle=(0.033, 0.080), box=(0.034, 0.047), can=(0.033, 0.058))      # radius or half width, half height (m)
MASS = dict(mug=0.27, bottle=0.40, box=0.22, can=0.35)
RGBA = dict(mug=(0.20, 0.50, 0.38, 1), bottle=(0.16, 0.36, 0.66, 1), box=(0.72, 0.52, 0.30, 1), can=(0.75, 0.16, 0.14, 1))
MAT_RGBA = dict(left=(0.80, 0.62, 0.20, 1), middle=(0.85, 0.84, 0.80, 1), right=(0.30, 0.45, 0.62, 1))
N_EXTRA = 10
N_OBS = wb.N_OBS + N_EXTRA

NOUNS = {"mug": "mug", "cup": "mug", "bottle": "bottle", "box": "box", "carton": "box", "can": "can", "tin": "can"}
COLOURS = {"green": "mug", "blue": "bottle", "brown": "box", "red": "can"}
CMD = re.compile(r"^(?:please )?(?:pick up|pick|grab|take|get|fetch|lift) (?:up )?(?:the |a )?(?:(green|blue|brown|red) )?(\w+)"
                 r"(?:,? (?:and |then |and then )?(?:put|place|set) (?:it )?(?:down )?(?:on|onto|at) (?:the )?(left|middle|right)(?: mat| side)?)?(?: please)?$")


def parse(text):
    """Returns (object, mat, message). object is None if the command is outside the grammar."""
    s = re.sub(r"\s+", " ", re.sub(r"[.!?]+$", "", text.strip().lower()))
    if re.search(r"\b(throw|toss|drop|kick|hit)\b", s):
        return None, None, "not done: objects are only picked up and set down gently"
    m = CMD.match(s)
    if not m:
        return None, None, "not understood: say for example 'pick up the bottle and put it on the left mat'"
    colour, noun, mat = m.groups()
    if noun not in NOUNS:
        return None, None, f"unknown object '{noun}': mug, bottle, box or can"
    if colour and COLOURS[colour] != NOUNS[noun]:
        return None, None, f"there is no {colour} {noun}"
    return NOUNS[noun], mat or "middle", "ok"


def command(kind, mat, seed=0):
    return ["pick up the {} and put it on the {} mat", "grab the {} and place it on the {} mat", "take the {} and set it down on the {} mat"][seed % 3].format(kind, mat)


def layout(seed, kind=None, mat=None):
    """Everything about the start that depends on the seed. kind defaults to seed % 4, so that seed ranges are balanced."""
    g = np.random.default_rng([seed, 2024])
    kind_ = KINDS[seed % 4]
    rest = [k for k in KINDS if k != kind_]
    g.shuffle(rest)
    mat_ = list(PLACES)[g.integers(3)]
    near, far = (-0.175, -0.325) if g.random() < 0.5 else (-0.325, -0.175)
    spots = [(g.uniform(0.25, 0.34), near + g.uniform(-0.015, 0.015)), (g.uniform(0.25, 0.34), far + g.uniform(-0.015, 0.015)),
             (g.uniform(0.33, 0.38), g.uniform(0.09, 0.12)), (g.uniform(0.33, 0.38), g.uniform(0.27, 0.32))]
    out = []
    for k, xy in zip([kind_, *rest], spots):
        r, h = SIZE[k]
        yaw = np.radians(g.uniform(-20, 20)) if k == "box" else g.uniform(-np.pi, np.pi)
        out.append(dict(kind=k, xy=xy, r=r * g.uniform(0.94, 1.06), h=h * g.uniform(0.95, 1.05), yaw=yaw))
    if kind and kind != kind_:                     # the same start with another object asked for: must be one within reach
        i = [o["kind"] for o in out].index(kind)
        if i > 1:
            raise ValueError(f"{kind} is out of reach in this start")
        out[0], out[1] = out[1], out[0]
    return dict(seed=seed, objects=out, mat=mat or mat_, kind=out[0]["kind"])


L = None                                           # layout of the scene that is built next
_props = hs._add_floor_props


def _add_object(b, name, o):
    k, r, h = o["kind"], o["r"], o["h"]
    body = b.world.add_body(name=name, pos=[*o["xy"], h + 0.001], quat=[np.cos(o["yaw"] / 2), 0, 0, np.sin(o["yaw"] / 2)])
    body.add_freejoint(name=f"{name}_free")
    kw = dict(contype=1, conaffinity=g1_wuji.WORLD_CA, condim=4, friction=[1.0, 0.02, 0.002], rgba=list(RGBA[k]))
    vis = dict(contype=0, conaffinity=0, density=0)
    C, B = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    if k == "mug":
        rho = MASS[k] / (np.pi * r * r * 2 * h)
        body.add_geom(name=f"{name}_col", type=C, size=[r, h, 0], density=rho, **kw)
        body.add_geom(name=f"{name}_handle", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.008, 0.024, 0], pos=[0, r + 0.012, 0], density=rho, **kw)
        body.add_geom(type=C, size=[r - 0.004, 0.001, 0], pos=[0, 0, h], rgba=[0.25, 0.15, 0.08, 1], **vis)
    elif k == "bottle":                            # body, short neck, cap
        c = 0.012
        rho = MASS[k] / (np.pi * r * r * 2 * (h - c))
        body.add_geom(name=f"{name}_col", type=C, size=[r, h - c, 0], pos=[0, 0, -c], density=rho, **kw)
        body.add_geom(name=f"{name}_cap", type=C, size=[0.016, c, 0], pos=[0, 0, h - c], density=200, **{**kw, "rgba": [0.92, 0.92, 0.9, 1]})
        body.add_geom(type=C, size=[r + 0.0005, 0.6 * (h - c), 0], pos=[0, 0, -c], rgba=[0.90, 0.92, 0.94, 1], **vis)
    elif k == "box":
        body.add_geom(name=f"{name}_col", type=B, size=[r, r, h], density=MASS[k] / (8 * r * r * h), **kw)
        body.add_geom(type=B, size=[r + 0.0004, 0.010, h + 0.0004], rgba=[0.86, 0.74, 0.52, 1], **vis)
    else:
        body.add_geom(name=f"{name}_col", type=C, size=[r, h, 0], density=MASS[k] / (np.pi * r * r * 2 * h), **kw)
        for z in (-h, h):
            body.add_geom(type=C, size=[r - 0.002, 0.0006, 0], pos=[0, 0, z], rgba=[0.75, 0.76, 0.78, 1], **vis)
        body.add_geom(type=C, size=[r + 0.0004, 0.18 * h, 0], rgba=[0.93, 0.90, 0.84, 1], **vis)


def _add_props(b):
    _props(b)
    if L is None:
        return
    b.spec.delete(b.spec.body("mug"))
    b.spec.delete(b.spec.geom("sb_coaster"))
    for n, y in PLACES.items():
        b.world.add_geom(name=f"mat_{n}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.052, 0.052, 0.002], pos=[PLACE_X, y, task_floor.SB_TOP + 0.0005],
                         rgba=list(MAT_RGBA[n]), contype=0, conaffinity=0)
    for i, o in enumerate(L["objects"]):           # the object asked for keeps the body name the controllers use
        _add_object(b, "mug" if i == 0 else f"other{i}", o)


hs._add_floor_props = _add_props


def set_layout(lay):
    """Size, start and goal of the named object, where the controllers read them."""
    global L
    L = lay
    o = lay["objects"][0]
    goal = np.array([PLACE_X, PLACES[lay["mat"]]])
    hs.MUG_R, hs.MUG_HH = o["r"], o["h"]
    task_floor.COASTER = goal
    wb.COASTER3 = np.array([*goal, task_floor.SB_TOP + o["h"]])
    perception.MUG_START = np.array([*hs.MUG_FLOOR_XY, o["h"]])


def box_yaw(yaw0, R, span=0.0):
    """Grasp yaw square to the faces of the box; round objects can be taken from any side."""
    if L is None or L["kind"] != "box":
        return float(yaw0)
    a = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return float((a + 45) % 90 - 45 + np.clip(yaw0, -4, 4))


task_floor.handle_free_yaw = box_yaw
_Base = wb.WBEpisode


class ObjEpisode(_Base):
    WANT: dict = {}

    def __init__(self, task, seed=0, log_video=True, obj_jitter=0.0, **k):
        self.lay = layout(seed, **self.WANT)
        set_layout(self.lay)
        super().__init__(task, seed=seed, log_video=log_video, obj_jitter=0.0, **k)
        g = np.random.default_rng([seed, 9])
        o = self.lay["objects"][0]
        self.others = [self.m.body(f"other{i}").id for i in (1, 2, 3)]
        self.others0 = self.d.xpos[self.others].copy()
        self.yaw_err = np.radians(g.normal(0, 2.0))
        self.nb_err = g.normal(0, 0.005, 2)
        kind = KINDS.index(o["kind"])
        self.fix = np.r_[np.eye(4)[kind], (o["r"] - 0.035) * 150, (o["h"] - 0.058) * 40]
        self.yaw = 0.0

    def observe(self):
        x = super().observe()
        if self.lay["kind"] == "box" and self.sense.held is None:
            R = self.d.xmat[self.ev_mug].reshape(3, 3)
            self.yaw = np.arctan2(R[1, 0], R[0, 0]) + self.yaw_err
        s = np.array([np.sin(4 * self.yaw), np.cos(4 * self.yaw)]) * (self.lay["kind"] == "box")
        nb = (self.d.xpos[self.others[0], :2] + self.nb_err - self.d.xpos[self.r.pelvis, :2]) * 3
        return np.r_[x, self.fix, s, nb].astype(np.float32)


_score = wb.score


def score(ep, completed):
    """Success rule of whole_body.score, and: on the mat that was named (within 5 cm of its centre), with no other object
    pushed more than 5 cm or knocked over."""
    res = _score(ep, completed)
    d = ep.d
    mv = np.linalg.norm(d.xpos[ep.others] - ep.others0, axis=1)
    up = d.xmat[ep.others].reshape(-1, 3, 3)[:, 2, 2]
    res["on_mat"] = bool(res["placed"] and res["dist_to_coaster"] < 0.05)
    res["others_ok"] = bool((mv < 0.05).all() and (up > 0.95).all())
    res["others_mm"] = round(1000 * float(mv.max()), 1)
    res["success_place"] = res["success"]
    res["success"] = bool(res["success"] and res["on_mat"] and res["others_ok"])
    res.update(kind=ep.lay["kind"], mat=ep.lay["mat"])
    return res


wb.WBEpisode, wb.score = ObjEpisode, score
_mlp = wb.mlp
wb.mlp = lambda P, x: _mlp(P, x[:len(P["mu"])])      # the older mug policy does not know the extra inputs


def run(who, seed, P=None, kind=None, mat=None, video=False, **cfg):
    """who: "teacher" or "policy". Returns (result, episode)."""
    ObjEpisode.WANT = {k: v for k, v in dict(kind=kind, mat=mat).items() if v}
    if who == "policy":
        return wb.run_policy(P, seed, 0.0, "noisy", video=video, **cfg)
    return wb.run_teacher(seed, 0.0, "exact", video=video, mode="noisy", **cfg)


if __name__ == "__main__":
    for t in ("pick up the bottle", "Grab the red can and put it on the left mat.", "take the box and set it down on the right mat",
              "throw the can", "pick up the blue can", "pick up the lamp", "dance"):
        print(t, "->", parse(t))
    for s in range(300):
        l = layout(s)
        assert parse(command(l["kind"], l["mat"], s))[:2] == (l["kind"], l["mat"])
