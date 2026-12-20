"""Watch what the G1 has learned: load the latest checkpoint of a run, drive the robot with
joystick commands (walk forward, turn, walk sideways, stop) and save an MP4 + a short report.

  /opt/rl02/bin/python /mnt/d/learn/humanoid-gpu/render_policy.py --run g1_walk
Output: D:\\learn\\humanoid-gpu\\videos\\<run>_<steps>.mp4
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import imageio
import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
# (seconds, [forward m/s, sideways m/s, turn rad/s], label)
SCRIPT = [(2.0, [0.0, 0.0, 0.0], "stand"), (4.0, [0.6, 0.0, 0.0], "walk forward"),
          (3.0, [0.4, 0.0, 0.6], "walk + turn left"), (3.0, [0.0, 0.3, 0.0], "step sideways"),
          (2.0, [0.0, 0.0, 0.0], "stop")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="g1_walk")
    ap.add_argument("--env", default="G1JoystickFlatTerrain")
    a = ap.parse_args()
    from brax.training.agents.ppo import checkpoint as ppo_ckpt
    from mujoco_playground import registry
    from brax.training import networks as brax_networks
    brax_networks.KERNEL_INITIALIZER.setdefault(None, None)   # saved configs store 'default' as None

    ck_root = HERE / "runs" / a.run / "checkpoints"
    ck = sorted((p for p in ck_root.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))[-1]
    steps_done = int(ck.name)
    cfg = registry.get_default_config(a.env)
    if "impl" in cfg:
        cfg.impl = "jax"
    env = registry.load(a.env, config=cfg)
    policy = jax.jit(ppo_ckpt.load_policy(ck, deterministic=True))
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    state = reset(jax.random.PRNGKey(0))
    dt = float(env.dt)
    traj, labels, falls, dist = [], [], 0, 0.0
    key = jax.random.PRNGKey(1)
    x0 = np.array(state.data.qpos[:2])
    for seconds, cmd, label in SCRIPT:
        for _ in range(int(seconds / dt)):
            if "command" in state.info:      # joystick envs; getup/handstand have no command
                state.info["command"] = jnp.array(cmd)
            key, k = jax.random.split(key)
            act, _ = policy(state.obs, k)
            state = step(state, act)
            traj.append(state)
            labels.append(label)
            if bool(state.done):
                falls += 1
                state = reset(jax.random.PRNGKey(falls + 10))
    alive_s = len(traj) * dt
    cams = [c for c in ("track", "tracking", None)]
    frames = None
    for cam in cams:
        try:
            frames = env.render(traj[::2], height=480, width=720, camera=cam) if cam else env.render(traj[::2], height=480, width=720)
            break
        except Exception:
            continue
    out = HERE / "videos" / f"{a.run}_{steps_done // 1_000_000}M_steps.mp4"
    out.parent.mkdir(exist_ok=True)
    imageio.mimsave(out, frames, fps=int(round(1 / (2 * dt))))
    rep = dict(run=a.run, checkpoint_steps=steps_done, seconds=alive_s, falls=falls)
    (HERE / "videos" / f"{a.run}_{steps_done // 1_000_000}M_steps.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep), "saved", out)


if __name__ == "__main__":
    main()
