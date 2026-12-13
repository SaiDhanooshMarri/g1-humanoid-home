#!/usr/bin/env bash
# One ~35-minute G1 walking session. Run again any time to continue from the last checkpoint.
# Pause early: create D:\learn\humanoid-gpu\runs\g1_walk\PAUSE
/opt/rl02/bin/python /mnt/d/learn/humanoid-gpu/train_g1.py --env G1JoystickFlatTerrain \
    --total 150e6 --chunk 6e6 --envs 2048 --max-minutes 35 --run g1_walk
