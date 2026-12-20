"""Evaluate the trained G1 reach policy on fresh random mug positions and save a video.

Runs 256 episodes in parallel on the GPU (deterministic policy), reports success rate, time to
success, mug displacement and palm contact, then renders the first few episodes from the side camera.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import imageio
import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.training import networks as brax_networks
from brax.training.agents.ppo import checkpoint as ppo_ckpt

from g1_reach_env import G1ReachMug

N, SHOW = 256, 6
brax_networks.KERNEL_INITIALIZER.setdefault(None, None)
RUN = os.environ.get("REACH_RUN", "g1_reach"); TASK = os.environ.get("REACH_TASK", "touch")
run = HERE.parent / "runs" / RUN
ck = sorted((p for p in (run / "checkpoints").iterdir() if p.name.isdigit()), key=lambda p: int(p.name))[-1]
env = G1ReachMug(config_overrides={"task": TASK})
# the saved network config records the array observation as a dict, so rebuild the network here
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from g1_reach_env import ppo_params
net = ppo_networks.make_ppo_networks(79, 14, preprocess_observations_fn=running_statistics.normalize, **ppo_params()[1])
policy = ppo_networks.make_inference_fn(net)(ppo_ckpt.load(ck), deterministic=True)
T = env._config.episode_length


@jax.jit
def rollout(key):
    s = jax.vmap(env.reset)(jax.random.split(key, N))

    def body(s, k):
        a, _ = jax.vmap(policy)(s.obs, jax.random.split(k, N))
        s = jax.vmap(env.step)(s, a)
        g = jax.vmap(env._geometry)(s.data, s.info)
        rec = dict(qpos=s.data.qpos[:SHOW], succ=s.info["succeeded"], moved=g["moved"], tilt=g["tilt"],
                   palm=(g["palm_s"] < 0.005).astype(float), done=s.done,
                   touch=(g["tip_s"] < env._config.touch_tol).astype(float))
        return s, rec

    return jax.lax.scan(body, s, jax.random.split(jax.random.PRNGKey(7), T))[1]


r = jax.device_get(rollout(jax.random.PRNGKey(123)))
succ = r["succ"]                                  # (T, N) latched
done_any = r["done"].max(0) > 0
ok = (succ[-1] > 0) & ~done_any
first = np.where(ok, np.argmax(succ > 0, axis=0), -1)
rep = dict(
    checkpoint_steps=int(ck.name), episodes=N,
    success_rate=float(ok.mean()),
    median_time_to_success_s=float(np.median(first[ok]) * env.dt) if ok.any() else None,
    mug_knocked_over_rate=float(done_any.mean()),
    mean_final_mug_shift_cm=float(r["moved"][-1].mean() * 100),
    palm_on_mug_frac=float(r["palm"].mean()),
    thumb_touch_frac=float(r["touch"][:, :, 0].mean()),
    finger_touch_frac=float(np.maximum(r["touch"][:, :, 1], r["touch"][:, :, 2]).mean()),
)
print(json.dumps(rep, indent=1))
(run / "eval.json").write_text(json.dumps(rep, indent=1))

m = env.mj_model
d = mujoco.MjData(m)
rend = mujoco.Renderer(m, height=480, width=720)
opt = mujoco.MjvOption()
frames = []
for e in range(SHOW):
    for t in range(0, T, 2):
        d.qpos[:] = r["qpos"][t, e]
        mujoco.mj_forward(m, d)
        rend.update_scene(d, camera="side", scene_option=opt)
        frames.append(rend.render())
out = HERE.parent / "videos" / f"{'g1_reach_mug' if TASK == 'touch' else 'g1_lift_mug'}_{int(ck.name) // 1_000_000}M.mp4"
out.parent.mkdir(exist_ok=True)
imageio.mimsave(out, frames, fps=25)
print("video", out)
