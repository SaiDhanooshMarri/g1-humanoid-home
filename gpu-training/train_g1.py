"""Resumable, heat-aware GPU training for the Unitree G1 (MuJoCo Playground 0.2.0 + MJX/JAX, runs in WSL).

Training is split into CHUNKS. After every chunk the policy is checkpointed and the
progress is written to <run>/state.json. So you can:
  * stop it any time (Ctrl+C, close the window, crash, reboot)   -> run the same command again, it resumes
  * pause it cleanly: create the file <run>/PAUSE                 -> stops after the current chunk
  * protect the laptop: before each chunk the GPU temperature is checked; above --hot (default 80 C)
    it waits until it has cooled below --cool (default 68 C)

Run inside WSL (or from Windows with the helper train_g1.ps1):
  /opt/rl02/bin/python /mnt/d/learn/humanoid-gpu/train_g1.py --env G1JoystickFlatTerrain --total 60e6
  /opt/rl02/bin/python /mnt/d/learn/humanoid-gpu/train_g1.py --env G1JoystickRoughTerrain --total 100e6

Runs live in D:\\learn\\humanoid-gpu\\runs\\<env>\\ (checkpoints, state.json, log.csv).
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")
# lower peak RAM while building: compile one piece at a time instead of all CPU cores at once
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_force_compilation_parallelism=1")
os.environ.setdefault("MUJOCO_GL", "egl")

HERE = Path(__file__).resolve().parent


def gpu_temp():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return float(out.splitlines()[0])
    except Exception:
        return None


def wait_until_cool(hot, cool, log):
    t = gpu_temp()
    if t is None or t < hot:
        return
    log(f"GPU at {t:.0f} C (>= {hot}) - cooling down until < {cool} C ...")
    while True:
        time.sleep(30)
        t = gpu_temp()
        if t is None or t < cool:
            log(f"GPU cooled to {t} C - continuing")
            return


def latest_checkpoint(ckpt_root: Path):
    if not ckpt_root.exists():
        return None
    steps = sorted((p for p in ckpt_root.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    return steps[-1] if steps else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="G1JoystickFlatTerrain")
    ap.add_argument("--total", type=float, default=60e6, help="total environment steps for the whole run")
    ap.add_argument("--chunk", type=float, default=10e6, help="steps per chunk (checkpoint after each)")
    ap.add_argument("--envs", type=int, default=4096, help="parallel robots on the GPU (8192 = default, hotter)")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop after this many minutes (0 = no limit)")
    ap.add_argument("--hot", type=float, default=80.0)
    ap.add_argument("--cool", type=float, default=68.0)
    ap.add_argument("--eval", action="store_true", help="also run test episodes during training (more RAM to build)")
    ap.add_argument("--impl", default="jax", choices=["jax", "warp"])
    ap.add_argument("--run", default=None, help="run folder name (default = env name)")
    args = ap.parse_args()

    import jax
    # build cache: the compiled GPU program is saved to disk, so resumed sessions skip the build phase
    jax.config.update("jax_compilation_cache_dir", str(HERE / "jax_cache"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 5)
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground import registry, wrapper
    from mujoco_playground.config import locomotion_params

    run = HERE / "runs" / (args.run or args.env)
    ckpts = run / "checkpoints"
    run.mkdir(parents=True, exist_ok=True)
    state_file = run / "state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {"env": args.env, "steps_done": 0, "chunks": []}
    logf = open(run / "train.log", "a", buffering=1)

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    log(f"=== {args.env}: {state['steps_done'] / 1e6:.1f}M / {args.total / 1e6:.0f}M steps done; GPU {jax.devices()} ===")
    if args.env in ("G1ReachMug", "G1LiftMug"):  # our own envs (TASKS_ROOM #3 and a lift follow-up)
        import sys
        sys.path.insert(0, str(HERE / "reach"))
        from g1_reach_env import G1ReachMug, ppo_params
        ov = {"task": "lift"} if args.env == "G1LiftMug" else None
        env, eval_env, randomizer = G1ReachMug(config_overrides=ov), G1ReachMug(config_overrides=ov), None
        params, net_cfg = ppo_params(args.envs)
    else:
        env_cfg = registry.get_default_config(args.env)
        if "impl" in env_cfg:
            env_cfg.impl = args.impl             # "jax" = classic MJX backend (stable); "warp" = MuJoCo Warp
        env = registry.load(args.env, config=env_cfg)
        eval_env = registry.load(args.env, config=env_cfg)
        randomizer = registry.get_domain_randomizer(args.env)
        params = locomotion_params.brax_ppo_config(args.env).to_dict()
        net_cfg = dict(params.pop("network_factory"))
    params.update(num_envs=args.envs, num_evals=4, num_eval_envs=256)
    if not args.eval:   # skip the separate test-run program: saves one big build (RAM + minutes)
        params.update(run_evals=False, log_training_metrics=True)
    params.pop("num_timesteps", None)
    network_factory = functools.partial(ppo_networks.make_ppo_networks, **net_cfg)

    csv_path = run / "log.csv"
    new_csv = not csv_path.exists()
    csvf = open(csv_path, "a", newline="", buffering=1)
    writer = csv.writer(csvf)
    if new_csv:
        writer.writerow(["total_steps", "eval_reward", "eval_reward_std", "episode_length", "wall_time"])

    t_start = time.time()
    while state["steps_done"] < args.total:
        if (run / "PAUSE").exists():
            log("PAUSE file found - stopping cleanly. Delete it and run again to continue.")
            break
        if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
            log(f"--max-minutes {args.max_minutes} reached - stopping. Run again to continue.")
            break
        wait_until_cool(args.hot, args.cool, log)
        chunk = min(args.chunk, args.total - state["steps_done"])
        restore = latest_checkpoint(ckpts)
        base = state["steps_done"]
        log(f"chunk: {base / 1e6:.1f}M -> {(base + chunk) / 1e6:.1f}M steps"
            + (f" (resuming from {restore.name})" if restore else " (fresh start)") + f", GPU {gpu_temp()} C")

        def progress(step, metrics, base=base):
            def first(*keys):
                for k in keys:
                    if k in metrics:
                        return float(metrics[k])
                return float("nan")
            r = first("eval/episode_reward", "episode/sum_reward")
            rs = first("eval/episode_reward_std", "episode/sum_reward_std")
            ln = first("eval/avg_episode_length", "episode/length")
            writer.writerow([base + step, r, rs, ln, time.strftime("%Y-%m-%d %H:%M:%S")])
            extra = "".join(f"  {k.split('/')[-1]} {float(v):.3f}" for k, v in metrics.items()
                            if k.split("/")[-1] in ("success_rate", "n_touch", "thumb_touch", "finger_dist", "hold", "mug_moved"))
            log(f"  step {(base + step) / 1e6:6.1f}M  eval reward {r:8.2f} +- {rs:6.2f}  ep len {ln:6.0f}  GPU {gpu_temp()} C{extra}")

        chunk_dir = ckpts / "tmp"
        t0 = time.time()
        make_inference_fn, policy_params, _ = ppo.train(
            environment=env, eval_env=eval_env, wrap_env_fn=wrapper.wrap_for_brax_training,
            randomization_fn=randomizer, network_factory=network_factory, progress_fn=progress,
            num_timesteps=int(chunk), seed=len(state["chunks"]),
            save_checkpoint_path=str(chunk_dir.resolve()),
            restore_checkpoint_path=str(restore.resolve()) if restore else None,
            **params,
        )
        # keep only the last checkpoint of this chunk, renamed to the cumulative step count
        last = latest_checkpoint(chunk_dir)
        state["steps_done"] = int(base) + int(chunk)
        if last is not None:
            dest = ckpts / f"{state['steps_done']:012d}"
            if dest.exists():
                import shutil
                shutil.rmtree(dest)
            last.rename(dest)
        import shutil
        shutil.rmtree(chunk_dir, ignore_errors=True)
        state["chunks"].append(dict(end=state["steps_done"], minutes=round((time.time() - t0) / 60, 1),
                                    finished=time.strftime("%Y-%m-%d %H:%M:%S")))
        state_file.write_text(json.dumps(state, indent=2))
        log(f"chunk done in {(time.time() - t0) / 60:.1f} min -> checkpoint {state['steps_done']:012d}")

    if state["steps_done"] >= args.total:
        log("training complete")


if __name__ == "__main__":
    main()
