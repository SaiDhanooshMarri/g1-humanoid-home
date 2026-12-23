"""Step 1 test: ONE G1 robot, no training. Loads the walking task, compiles it for the GPU,
steps it for 4 s with small random actions and saves a short video. Reports timings."""

import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")     # take GPU memory only as needed

import imageio
import jax
import jax.numpy as jnp
from mujoco_playground import registry

ENV = "G1JoystickFlatTerrain"
t0 = time.time()
cfg = registry.get_default_config(ENV)
if "impl" in cfg:
    cfg.impl = "jax"
env = registry.load(ENV, config=cfg)
print(f"loaded {ENV} in {time.time() - t0:.1f}s | actions {env.action_size} | GPU {jax.devices()}", flush=True)

reset = jax.jit(env.reset)
step = jax.jit(env.step)
t0 = time.time()
state = reset(jax.random.PRNGKey(0))
state = step(state, jnp.zeros(env.action_size))
jax.block_until_ready(state.obs)
print(f"compile (build) phase: {time.time() - t0:.1f}s", flush=True)

key = jax.random.PRNGKey(1)
traj = []
t0 = time.time()
for i in range(200):                       # 200 control steps = 4 s
    key, k = jax.random.split(key)
    state = step(state, 0.2 * jax.random.normal(k, (env.action_size,)))
    traj.append(state)
jax.block_until_ready(state.obs)
print(f"200 steps of 1 robot: {time.time() - t0:.2f}s | fell: {bool(state.done)}", flush=True)

frames = env.render(traj[::2], height=360, width=640)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos", "test_one_robot.mp4")
os.makedirs(os.path.dirname(out), exist_ok=True)
os.makedirs(os.path.dirname(out), exist_ok=True)
imageio.mimsave(out, frames, fps=25)
print("saved video", out)
