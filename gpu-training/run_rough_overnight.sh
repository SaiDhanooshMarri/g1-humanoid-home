#!/usr/bin/env bash
# Overnight rough-terrain fine-tune of the 150M flat-ground walking policy (G1JoystickRoughTerrain).
# Resumable; pause with D:\learn\humanoid-gpu\runs\g1_rough\PAUSE. GPU heat guard: waits above 80 C.
/opt/rl02/bin/python /mnt/d/learn/humanoid-gpu/train_g1.py --env G1JoystickRoughTerrain \
    --total 250e6 --chunk 6e6 --envs 2048 --run g1_rough
