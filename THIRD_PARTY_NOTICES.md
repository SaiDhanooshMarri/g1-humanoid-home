# Third-party notices

No third-party source code or robot description files are included in this repository. The robot model
is downloaded separately from MuJoCo Menagerie. Images and videos in `media/` are original renders
that show the models below.

| Component | Copyright | Licence | Source |
|---|---|---|---|
| Unitree G1 (with hands) model | Unitree Robotics (HangZhou YuShu Technology Co., Ltd.) | BSD-3-Clause | https://github.com/google-deepmind/mujoco_menagerie |
| Wuji Hand 2 model | Wuji Technology | MIT | https://github.com/wuji-technology/wuji-description |
| MuJoCo, MJX | Google DeepMind | Apache-2.0 | https://github.com/google-deepmind/mujoco |
| MuJoCo Warp (MJX backend used in training) | Google DeepMind, NVIDIA | Apache-2.0 | https://github.com/google-deepmind/mujoco_warp |
| NVIDIA Warp (runs MuJoCo Warp) | NVIDIA Corporation & Affiliates | Apache-2.0 | https://github.com/NVIDIA/warp |
| Optax | Google DeepMind | Apache-2.0 | https://github.com/google-deepmind/optax |
| MuJoCo Playground | Google DeepMind | Apache-2.0 | https://github.com/google-deepmind/mujoco_playground |
| Brax | Google | Apache-2.0 | https://github.com/google/brax |
| JAX | Google | Apache-2.0 | https://github.com/jax-ml/jax |
| Stable-Baselines3 | Antonin Raffin et al. | MIT | https://github.com/DLR-RM/stable-baselines3 |
| Gymnasium | Farama Foundation | MIT | https://github.com/Farama-Foundation/Gymnasium |
| PyTorch | Meta Platforms, Inc. and contributors | BSD-3-Clause | https://github.com/pytorch/pytorch |
| ML Collections | Google | Apache-2.0 | https://github.com/google/ml_collections |
| NumPy | NumPy Developers | BSD-3-Clause | https://github.com/numpy/numpy |
| Pillow | Jeffrey A. Clark and contributors | MIT-CMU (HPND) | https://github.com/python-pillow/Pillow |
| Matplotlib | Matplotlib developers | Matplotlib licence (PSF-based) | https://github.com/matplotlib/matplotlib |
| imageio / imageio-ffmpeg (FFmpeg binary) | imageio contributors; FFmpeg developers | BSD-2-Clause; FFmpeg: LGPL-2.1+ / GPL depending on build | https://github.com/imageio/imageio |
| Rerun (optional 3D recording) | Rerun Technologies AB | MIT / Apache-2.0 | https://github.com/rerun-io/rerun |

`room/scene.py` also uses the classic MuJoCo humanoid body from Gymnasium (MIT), stored in a local
`assets/humanoid.xml` that is not included here.
