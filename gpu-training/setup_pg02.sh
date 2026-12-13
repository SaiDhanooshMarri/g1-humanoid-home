#!/usr/bin/env bash
# Playground 0.2.0 with a consistent (late-2025) dependency set.
set -e
rm -rf /opt/rl02 && python3 -m venv /opt/rl02
/opt/rl02/bin/pip install -q --upgrade pip
/opt/rl02/bin/pip install -q "playground==0.2.0" "jax[cuda12]>=0.8,<0.10" "brax==0.14.2" \
    "mujoco>=3.6,<3.7" "mujoco-mjx>=3.6,<3.7" imageio imageio-ffmpeg 2>&1 | grep -v "^\s*$" | tail -3
/opt/rl02/bin/pip show jax brax mujoco mujoco-mjx playground 2>/dev/null | grep -E "^(Name|Version)" | paste - -
/opt/rl02/bin/python -c "import jax; from mujoco_playground import registry; print(jax.devices(), 'G1JoystickFlatTerrain' in registry.ALL_ENVS)"
