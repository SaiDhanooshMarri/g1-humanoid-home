#!/usr/bin/env bash
# One-time setup inside the "robotlearn" WSL Ubuntu: Python venv with GPU JAX + MuJoCo Playground.
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3-venv python3-pip git libgl1 libegl1 libosmesa6 ffmpeg > /dev/null
[ -d /opt/rl ] || python3 -m venv /opt/rl
/opt/rl/bin/pip install -q --upgrade pip
/opt/rl/bin/pip install -q "jax[cuda12]" playground imageio imageio-ffmpeg tensorboardX
/opt/rl/bin/python - <<'EOF'
import jax, mujoco, mujoco_playground
print("JAX", jax.__version__, jax.devices(), "| mujoco", mujoco.__version__)
EOF
