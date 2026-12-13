"""Project 1, task 1: train the G1 to stay standing while it gets shoved (PPO).

Runs N parallel MuJoCo simulations on the CPU (SubprocVecEnv). Checkpoints, the
best model and TensorBoard logs go to runs/balance/.

  python train_balance.py                      # default: 30M steps, 10 envs
  python train_balance.py --steps 2e6          # quick test
  tensorboard --logdir runs                    # watch the learning curves
  python eval_balance.py                       # test the trained policy + record a video
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize  # noqa: E402

from envs.g1_env import G1BalanceEnv  # noqa: E402

OUT = HERE / "runs" / "balance"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=float, default=30e6)
    ap.add_argument("--envs", type=int, default=10)
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    venv = make_vec_env(G1BalanceEnv, n_envs=args.envs, seed=0, vec_env_cls=SubprocVecEnv)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
    eval_env = make_vec_env(G1BalanceEnv, n_envs=1, seed=123)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)

    if args.resume:
        model = PPO.load(args.resume, env=venv, device="cpu")
    else:
        model = PPO(
            "MlpPolicy", venv, device="cpu", verbose=1, seed=0,
            n_steps=2048, batch_size=10240, n_epochs=5, learning_rate=3e-4,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
                               activation_fn=torch.nn.ELU, log_std_init=-1.0),
            tensorboard_log=str(OUT / "tb"),
        )

    class SyncNorm(EvalCallback):
        def _on_step(self):
            self.eval_env.obs_rms = venv.obs_rms   # evaluate with the training normalisation
            ok = super()._on_step()
            if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
                (OUT / "best").mkdir(parents=True, exist_ok=True)
                venv.save(str(OUT / "best" / "vecnormalize.pkl"))
            return ok

    callbacks = [
        CheckpointCallback(save_freq=max(1, 1_000_000 // args.envs), save_path=str(OUT / "ckpt"),
                           name_prefix="ppo_balance", save_vecnormalize=True),
        SyncNorm(eval_env, best_model_save_path=str(OUT / "best"), log_path=str(OUT / "eval"),
                 eval_freq=max(1, 500_000 // args.envs), n_eval_episodes=5, deterministic=True),
    ]
    model.learn(total_timesteps=int(args.steps), callback=callbacks, progress_bar=False)
    model.save(OUT / "final_model")
    venv.save(str(OUT / "vecnormalize.pkl"))
    print("saved", OUT / "final_model.zip")


if __name__ == "__main__":
    main()
