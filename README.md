# G1 Humanoid at Home

**A Unitree G1 humanoid (with hands) learning to live in a furnished room: balance, walking, seeing, and eventually everyday chores, all in MuJoCo.**

![The furnished room](media/overview.png)

The long-term goal is a "day in the life" robot that can walk to a table, find the right mug, tidy up and recover when it falls. The project builds toward that in stages. It started on the CPU with Stable-Baselines3, and moved locomotion to GPU-parallel training (MuJoCo Playground + JAX) once it was clear that walking needs hundreds of millions of steps.

| | |
|---|---|
| **Robot** | Unitree G1 with dexterous hands: 43 position-controlled actuators |
| **Simulator** | MuJoCo 3 (CPU), MuJoCo MJX / Playground (GPU) |
| **Learning** | PPO: Stable-Baselines3 (CPU), Brax (GPU); a small CNN with FiLM conditioning for vision + language |
| **Hardware** | One laptop: i7-11800H, RTX 3070 Laptop 8 GB, 16 GB RAM. GPU training runs in WSL2. |

---

## Progress

| # | Sub-project | Status | Headline result |
|---|-------------|--------|-----------------|
| 1 | [Furnished room](#1-furnished-room) | Done | 8 × 6 m room, 16 movable objects, a hinged door, 6 cameras, procedural textures |
| 2 | [Standing and scripted poses](#2-standing-and-scripted-poses) | Done | Holds the stand pose with PD control; arm wave, squat and push tests |
| 3 | [Balance under pushes](#3-balance-under-pushes-cpu-ppo) | Paused at 2.5 M steps | Survival time up 7× (1.8 s → 13 s) under random 50–150 N shoves |
| 4 | [Does the robot see?](#4-does-the-robot-see-vision--language-test) | Done | Picks the named mug **54 %** of the time from the head camera (blind baseline: 25 %) |
| 5 | [GPU walking](#5-walking-gpu-training) | Done | 150 M steps: follows walk / turn / sidestep / stop commands with **0 falls**; reward −5.9 → +5.6, episodes 10× longer |
| 6 | Rough ground and get-up | Next | Fine-tune the walking policy on uneven terrain, then train recovery from a fall |
| 7 | Room tasks | Planned | Walk to an object, push the box, carry a mug, and long chains such as making a cup of tea (see [task list](room/TASKS_ROOM.md)) |

---

## 1. Furnished room

**What.** A procedurally built 8 m × 6 m living space: bed, sofa, coffee table and rug, a work table and chair, a bookshelf, a kitchen counter, a door on a hinge, a trash bin, and 16 free objects (mugs, books, a box, a ball, trash). Floor, walls, wood and fabric use textures generated with NumPy (`textures.py`), so nothing is downloaded. The scene has shadow-casting lights and six cameras, including one on the robot's head.

**Why.** Everyday tasks need clutter, furniture to avoid and objects to interact with. An empty plane can't test any of that.

| | |
|---|---|
| ![Living room](media/living_room.png) | ![Head camera](media/head_cam.png) |
| living-room camera | the robot's head camera |

`room/realistic_room.py`, `room/textures.py`, `room/g1_scene.py`

## 2. Standing and scripted poses

**What.** The G1 holds its stand keyframe with its built-in PD actuators, then runs scripted motions: waving an arm, bending at the waist, a slow squat. Horizontal pushes on the torso test how much it tolerates before falling.

**Why.** It checks the model, the gains and the contact setup before any learning, and gives the push magnitudes for the balance task.

`room/stage1_room_realistic.py`, `room/stage2_poses.py`

## 3. Balance under pushes (CPU PPO)

**What.** PPO with 10 parallel CPU simulations. Random 50–150 N shoves hit the torso every 2–4 s. The reward is for staying upright at the right height with smooth actions.

**Result.** After 2.5 M steps, the time the robot stays up between falls went from 1.8 s to about 13 s, and the evaluation reward rose from 145 to 1260. Training was paused there and the effort moved to GPU training, where the same budget takes minutes instead of hours.

![robot pushes (animated preview)](media/robot_pushes.gif)

![room tour (animated preview)](media/room_tour.gif)

![Robot being pushed](media/robot_pushes.png) · [video](media/robot_pushes.mp4) · [room tour](media/room_tour.mp4)

`room/train_balance.py`, `room/showcase_room.py`, `room/envs/g1_env.py`

## 4. Does the robot see? (vision + language test)

**What.** Every policy above gets exact positions from the simulator. This test takes that away. The G1 stands at the work table with four coloured mugs scattered at random. Given only a 128 × 128 head-camera image and an instruction such as *"the blue mug"*, a small CNN conditioned on the word (FiLM) predicts where that mug is relative to the robot. As a control, the same network is trained with the image blanked out.

**Why.** Before training any vision-based policy, it confirms that the camera, the rendering and the language conditioning actually carry the information.

**Result** (6 000 rendered scenes):

| Model | Picks the right mug | Mean position error |
|---|---|---|
| Vision + language | **54 %** | 25 cm |
| Language only (blind) | 25 % (chance with 4 mugs) | 40 cm |

The gap shows the model uses the image. The absolute accuracy leaves room for a bigger encoder and more data.

![Vision test samples](media/vision_test_samples.png)

`room/vision_test.py`

## 5. Walking (GPU training)

**What.** Velocity-command ("joystick") walking for the G1 using MuJoCo Playground's `G1JoystickFlatTerrain` and Brax PPO. The policy gets a commanded forward, sideways and turning speed and has to track it with all 29 body joints, thousands of robots simulated in parallel on one GPU.

![g1 walk 150M steps (animated preview)](media/g1_walk_150M_steps.gif)

![G1 walking](media/g1_walking.png) · [video: stand, walk, turn, sidestep, stop](media/g1_walk_150M_steps.mp4)

**Why.** Humanoid walking takes 100–200 M environment steps. On the CPU that is days; on the GPU it is a few sessions.

**Engineering for a laptop.** The 16 GB of RAM is shared with the OS and the GPU has no extra cooling, so training is built to run in short, safe sessions:
- **Resumable chunks.** Training runs in 6 M-step chunks, each ending in a checkpoint. Any stop resumes from the last chunk.
- **Session cap.** `--max-minutes` limits each session to about 35 minutes.
- **Watchdog.** A Windows watchdog (`watchdog.ps1`) shuts the training VM down if available RAM drops below 1.2 GB or the GPU reaches 85 °C.
- **Lower compile memory.** A persistent JAX compilation cache, single-threaded XLA compilation and evaluation off during training cut peak host RAM during compilation.
- **Pause file.** A `PAUSE` file ends a session cleanly.

**Result.** 150 M steps in total. The first 12 M ran on the laptop (2 048 robots); a laptop session that hit the temperature guard at 20.5 M was discarded. The rest ran on a cloud GPU (Colab L4, 8 192 robots, about 16 minutes per 10 M steps), resumed from the same checkpoint through Google Drive.

| | Start | 12 M (laptop) | 72 M | **150 M** |
|---|---|---|---|---|
| Episode reward | −5.9 | −2.5 | +2.0 | **+5.6** |
| Episode length (steps) | 46 | 50 | 310 | **445** |

In a 14 s test the trained policy follows a command script of stand, walk forward at 0.6 m/s, walk while turning, step sideways, and stop, with **no falls**.

![Walking training curve](media/walk_training_curve.png)

The pale line dips at the start of every 10 M chunk because each chunk restarts all simulated robots with fresh episodes; the dark line is the value at the end of each chunk.

**What made it work.**
- **Moving the bulk of training to a bigger GPU.** The same code and checkpoints run on the laptop or the cloud. Only the number of parallel robots changes (2 048 → 8 192), and the episode length took off once training had enough throughput (the jump at 35–45 M steps).
- **Chunked, resumable training.** The cloud session was reset twice (an idle timeout and a lost GPU), and both times training resumed from the last 10 M checkpoint on Drive with nothing lost.
- **Two environment fixes** that are easy to miss, documented in the notebook: Colab's preinstalled CUDA 13 JAX plugin clashes with the CUDA 12 one and breaks GPU callbacks during training, and Brax's checkpoint loader needs a default for kernel initialisers stored as `null`.

`gpu-training/train_g1.py`, `gpu-training/run_session.sh`, `gpu-training/watchdog.ps1`, `gpu-training/render_policy.py`, `gpu-training/plot_walk_curve.py`, `gpu-training/colab_g1_walk.ipynb`

---

## Repository layout

```
room/
  realistic_room.py       furnished, textured room builder
  textures.py             procedural textures (NumPy + Pillow)
  g1_scene.py             G1 in a simple room
  stage1_room*.py         standing tests
  stage2_poses.py         scripted poses + push tests
  envs/g1_env.py          Gymnasium envs (stand-up, walk)
  train_balance.py        CPU PPO, balance under pushes
  vision_test.py          head-camera vision + language grounding test
  showcase_room.py        presentation renders
  TASKS_ROOM.md           12 room tasks with observations, rewards, success criteria
gpu-training/
  setup_wsl.sh, setup_pg02.sh   WSL2 + JAX/CUDA environment setup
  train_g1.py             resumable chunked GPU training
  run_session.sh          one safe training session
  watchdog.ps1            RAM / temperature guard (Windows side)
  render_policy.py        drive the trained robot with joystick commands, save a video
  plot_walk_curve.py      training curve from log.csv
  colab_g1_walk.ipynb     the same training on a Colab GPU, resumable via Google Drive
media/                    renders, videos, plots
```

## Running it

**Room and CPU training** (Windows or Linux, Python 3.11+):
```
pip install mujoco gymnasium stable-baselines3 torch numpy pillow imageio[ffmpeg]
git clone https://github.com/google-deepmind/mujoco_menagerie room/assets/mujoco_menagerie
python room/textures.py                    # generate textures
python room/stage1_room_realistic.py       # open the room in the MuJoCo viewer
python room/train_balance.py --steps 2e6   # short balance training run
```

**GPU walking on Google Colab:** open `gpu-training/colab_g1_walk.ipynb` in Colab, pick a GPU runtime and run all cells. Checkpoints go to Google Drive, and running it again resumes.

**GPU walking** (WSL2 Ubuntu with an NVIDIA GPU):
```
bash gpu-training/setup_wsl.sh && bash gpu-training/setup_pg02.sh
bash gpu-training/run_session.sh           # one ~35 min session, resumes automatically
```

## Credits and licences

This repository contains only original code, results and renders. The robot model is not redistributed; download it from MuJoCo Menagerie as shown above.

- **Unitree G1 model**: Unitree Robotics, BSD-3-Clause, via [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- **MuJoCo / MJX**: Google DeepMind, Apache-2.0
- **MuJoCo Playground** (G1 joystick environment): Google DeepMind, Apache-2.0
- **Brax** and **JAX**: Google, Apache-2.0
- **Stable-Baselines3** (MIT), **Gymnasium** (MIT), **PyTorch** (BSD-3-Clause)

The original code here is under the [MIT License](LICENSE).
