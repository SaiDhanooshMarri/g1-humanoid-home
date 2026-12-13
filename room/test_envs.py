"""Smoke test for the Stage 3 G1 environments.

Instantiates both envs, resets them, and steps random actions. Checks that the
observation/action shapes match the spaces and that nothing produces NaNs.
"""

import numpy as np

from envs import G1StandUpEnv, G1WalkEnv


def run(env_cls, seed=0, steps=150):
    env = env_cls()
    rng = np.random.default_rng(seed)

    obs, _ = env.reset(seed=seed)
    assert obs.shape == env.observation_space.shape, (obs.shape, env.observation_space.shape)
    assert env.action_space.shape == (43,)
    assert np.all(np.isfinite(obs))

    total = 0.0
    terms = 0
    for _ in range(steps):
        action = rng.uniform(-0.2, 0.2, env.action_space.shape).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        assert np.all(np.isfinite(obs)), info
        assert np.isfinite(reward), info
        total += reward
        terms += int(terminated)
        if terminated or truncated:
            obs, _ = env.reset()
    env.close()
    print(f"{env_cls.__name__:16s} obs={obs.shape} act={env.action_space.shape} "
          f"steps={steps} mean_reward={total / steps:+.3f} terms={terms} OK")


if __name__ == "__main__":
    run(G1StandUpEnv)
    run(G1WalkEnv)
    print("All environment smoke tests passed.")
