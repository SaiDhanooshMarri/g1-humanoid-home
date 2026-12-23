#!/usr/bin/env bash
# One ~35-minute G1 walking session. Run again any time to continue from the last checkpoint.
# Pause early: create runs/g1_walk/PAUSE. Set PYTHON=... to use another environment.
cd "$(dirname "$0")"
"${PYTHON:-/opt/rl02/bin/python}" train_g1.py --env G1JoystickFlatTerrain \
    --total 150e6 --chunk 6e6 --envs 2048 --max-minutes 35 --run g1_walk
