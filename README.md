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
| 6 | [Standing reach: fingertip touch](#6-standing-reach-fingertip-touch-on-a-mug) | Done | Thumb + finger tips on a randomly placed mug in **98.8 %** of 256 unseen trials, never with the palm, 0 knocked over |
| 7 | [A mug from the floor, and staying upright](#7-a-mug-from-the-floor-and-staying-upright) | Done | Learned whole-body pick-up: **100 of 100** new starts. With recovery steps it survives hard pushes in **78 of 100** starts, without them in 59 |
| 8 | [Pick up the object I name](#8-pick-up-the-object-i-name) | Done | One learned policy, four objects, typed command: **378 of 400** new starts (94.5 %), its hand-written teacher 320 |
| 9 | Rough ground and get-up | In progress | Rough-terrain fine-tune of the walker trained to 300 M steps; I haven't measured it properly yet. Get-up next |
| 10 | Room tasks | Planned | Walk to an object, push the box, carry a mug, and long chains such as making a cup of tea (see [task list](room/TASKS_ROOM.md)) |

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

**Result.** After 2.5 M steps, the time the robot stays up between falls went from 1.8 s to about 13 s, and the evaluation reward rose from 145 to 1260 (`room/results/balance_eval.csv`). Training was paused there and the effort moved to GPU training, where the same budget takes minutes instead of hours.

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

## 6. Standing reach: fingertip touch on a mug

**What.** Task 3 from the [room task list](room/TASKS_ROOM.md). The G1 stands at a table and a mug appears somewhere in a 10 × 25 cm area in front of its right hand. The robot has to touch it the way a person would: **thumb tip and at least one finger tip on the mug at the same time**, the mug still upright and moved less than 3 cm, held for 0.5 s. Pushing it with the palm or the back of the hand doesn't count.

![G1 reaching for the mug (animated preview)](media/g1_reach_mug_120M.gif)

[video: the trained policy on new mug positions](media/g1_reach_mug_120M.mp4)

**Why.** Walking gets the robot to the table. Picking things up starts with a controlled, gentle touch, and it's the step between locomotion and the real chores (carry a mug, make tea).

**Setup.** The pelvis is held fixed, so this isolates the upper body: 14 joints are learned (7 right-arm, 7 right-hand), the rest hold the standing pose. My own MJX environment in the MuJoCo Playground format, trained with Brax PPO on the laptop GPU (2 048 robots in parallel). MJX has no cylinder-to-box collision and mesh collisions were 25× slower, so the mug and the finger tips use simple primitive shapes.

**Result.** 120 M steps (about 3.5 hours on the laptop including the reward fixes below). Evaluated on 256 new mug positions the policy never trained on:

| Metric | Value |
|---|---|
| Success (thumb + finger tip, upright, shift < 3 cm, 0.5 s hold) | **98.8 %** |
| Median time to success | 1.3 s |
| Mug knocked over | 0 % |
| Mean mug shift at the end | 1.0 cm |
| Steps with the palm on the mug | 0 % |

**What made it work: the reward, in three tries.**
- **v1 (40 M steps):** reach + "thumb on the mug" + "finger on the mug" terms. The robot learned to poke the mug with the thumb only. Success 0 %.
- **v2 (to 70 M):** added a sharp pinch term (thumb and finger both close to the surface). Still thumb only: the finger term was too narrow to ever be found by exploration. Success 0 %.
- **v3 (to 120 M):** a **wide** pinch term that already rewards the fingers for heading towards the mug from far away, plus a term for closing the fingers around it. Solved within 30 M steps.

The lesson: a contact reward that is only non-zero at contact is almost invisible to PPO; a smooth, wide "getting closer" signal for every finger that should touch is what lets it be learned.

`gpu-training/reach/g1_reach_env.py`, `gpu-training/reach/eval_reach.py`, `gpu-training/results/g1_reach/`. Train with `python train_g1.py --env G1ReachMug`.

**Next.** Pinch and lift the mug (the same environment with `task="lift"` is written), then free the pelvis so the walker and the reach run as one policy.

---

## 7. A mug from the floor, and staying upright

**What.** The G1, now with a five-finger Wuji Hand 2 on each arm, squats, picks a mug off the floor and sets it on the sideboard. It finds the mug with its head camera. Then I make it
hard: two pushes of up to 120 N on the torso, a mug that moves while the hand comes near, or a mug that slips.

![Four controllers, same start, same disturbance](media/floor_compare.png)

[Video: four controllers side by side](media/p1y_floor_compare.mp4) · [Video: the same pushes without and with recovery steps](media/p1y_floor_step_push.mp4)

**Why.** Picking something off the floor uses the whole body at once: balance, reach and grip. I also wanted a fair comparison, so every method got the same 100 new starts, the same camera and the
same success rule: the mug stands on the sideboard, the hand has let go, and the robot is still standing.

**Which method?** Successes out of 100:

| Method | No disturbance | Pushes (falls) | Mug moved | Mug slips |
|---|---|---|---|---|
| **PPO, one network for the whole body** (learned) | 100 | **51** (27) | 98 | 30 |
| **Imitation of the reach and grasp, DAgger** (learned) | 100 | 44 (46) | 95 | 43 |
| Hand-written controller (the teacher) | 100 | 46 (44) | 97 | 41 |
| Rule-based planner | 96 | 39 (46) | 98 | 44 |
| Rule-based planner with PPO | 98 | 50 (29) | 92 | 30 |

- PPO falls less often than its teacher, but its lead in success under pushes is within the error margin.
- It lets go more often when the mug slips. Nothing here solves slipping yet.
- The planner, a set of written rules, gives no clear advantage on this task.

**Learning to take a step.** In all of these the feet stay planted, and strong pushes from the front or back tip the robot over. So I trained a second network that may move the feet when the balance
is about to be lost, with pushes that grow during training. It was tested on 100 other new starts with two pushes each:

| Method | Success | 95 % interval | Falls |
|---|---|---|---|
| **PPO with recovery steps** (learned) | **78 of 100** | 69-85 % | 12 |
| PPO without steps | 59 of 100 | 49-68 % | 25 |
| Hand-written controller | 57 of 100 | 47-66 % | 33 |

On 22 starts only the new policy succeeded, on 3 only the old one (exact paired test, p = 0.0002).

**What it costs, and the limits**
- Without pushes the stepping policy managed 47 of 50; three mugs ended up in the wrong place.
- It moves less smoothly: twice the joint jerk and more foot sliding than the version without steps.
- Only 28 of the 78 successes contain a real step. The rest of the gain seems to come from better balance.
- Which foot moves, when and where is learned. The rule that allows a step is written by hand.
- The film shows the first test start on which only the new policy succeeded with a step. The tables say how often it works.

`gpu-training/floor-pickup/`, results per episode in `gpu-training/results/floor_pickup/` and `gpu-training/results/recovery_steps/`. The trained weights are not included.

---

## 8. Pick up the object I name

**What.** I type a short command, "grab the bottle and place it on the right mat". The G1 squats, picks that object out of four on the floor (mug, bottle, box, can) and sets it on the mat I named. One learned
policy controls all 29 body joints and the right hand for all four objects.

![The robot placing a named object](media/named_object.jpg)

[Video: six commands in real time](media/named_object.mp4)

**Why.** Section 7 handled one mug. A robot at home needs one skill that carries over to objects of other shapes, and it must not knock over what stands next to them.

**How**
1. A hand-written whole-body controller showed the task, and a network learned to imitate it from 166 successful runs. That alone reached a bit over half of the starts.
2. A second set of 791 successful runs gave PPO its start positions and kept it close to the shown motion early on. (Imitating this larger set did not work better.)
3. PPO then trained a second network that corrects the first one. It practised for five and a half hours in four light scenes on one GPU (Tesla T4), one scene per object, 2048 robots in total.
4. I chose among six training snapshots (the five best in the light scenes and the last one) on 96 validation starts in the full scene. Four tied at 93 of 96; the rule, fixed in the code before, takes the earliest. Only then came the test on 400 starts nobody had used.

**Result.** 100 new starts per object, with random mass and friction. It only counts if the right object stands upright on the named mat (within 5 cm), the hand has let go, the robot is standing and nothing else
was moved more than 5 cm or knocked over.

| Method | Mug | Bottle | Box | Can | All 400 | 95 % interval | Falls |
|---|---|---|---|---|---|---|---|
| **One policy after PPO** (learned) | **97** | **100** | **86** | **95** | **378 (94.5 %)** | 91.8-96.3 % | 2 |
| Hand-written controller (the teacher) | 84 | 88 | 61 | 87 | 320 (80.0 %) | 75.8-83.6 % | 37 |
| One policy per object, imitation only | 57 | 62 | 42 | 65 | 226 (56.5 %) | 51.6-61.3 % | 54 |
| Same policy before PPO, imitation only | 48 | 65 | 34 | 78 | 225 (56.3 %) | 51.4-61.0 % | 25 |
| Mug policy from section 7, unchanged | 32 | 29 | 29 | 34 | 124 (31.0 %) | 26.7-35.7 % | 7 |

On 63 starts only the PPO policy succeeded, on 5 only its teacher (exact paired test, p < 0.0001). With imitation alone, four separate networks were not clearly better than one shared network.

**Where it still fails.** 22 of 400:
- 14 times it never got the object off the floor (8 boxes, 4 cans, 2 mugs). In 10 of these it kept waiting or trying until the time ran out.
- 3 times the object ended up lying down, 2 times it was placed well but a neighbour got knocked, 2 times the robot fell, once it lost the object on the way.
- The box is the hardest: 14 of the 22. Its flat sides must line up with the fingers. The teacher is also weakest there.

**How smooth is it?** PPO paid for its success with rougher motion: the joint jerk is 92, close to the teacher's 95, while the networks that only imitate move at 47 to 54. The feet slide less than the teacher's.
On 144 development starts, using only 70 % of the learned correction kept the success (137 of 144 both ways) and cut the jerk from 98 to 64. It then had to pass a check fixed beforehand, at least
90 of the 96 validation starts. It reached 89, against 93 for the full strength, with jerk 60 instead of 92. So I did not adopt it. The table above and the film show the full-strength policy.

**Limits**
- Simulation only.
- The command goes through a small fixed grammar ("pick up / grab / take ... put / place / set down on the left / middle / right mat"). It does not understand free language.
- The object's position comes from the simulator with a camera-like error. My camera network only knows the mug so far.
- The box is turned by at most 20 degrees, sizes vary by 6 %, and the object is always within reach of the squat.
- These starts have no pushes. The recovery steps from section 7 are not part of this policy.

**What did not work.** Letting the network and its teacher take turns every second made the robot fall in over half of the recordings, and training on them cut success from about 62 to 17 of 96. Three causes: the noise
added to the teacher was too strong, the teacher's advice was useless once the robot had left its plan, and the network was timed by the teacher's clock instead of its own. After the repair, more rounds of imitation still did
not help. Practice with PPO did.

**Next:** find the object with the camera for all four shapes, and a better grip on the box.

Code: `gpu-training/floor-pickup/obj_*.py`, results per episode in `gpu-training/results/named_object/` (`ppo3800` is the policy after PPO, `tryold0` the same policy before it, `single2` one policy per object, `mugppo0` the mug policy of section 7). The four objects are plain shapes I built myself. The trained weights are not included.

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
  reach/g1_reach_env.py   standing reach env: fingertip touch on a mug (MJX, Playground format)
  reach/eval_reach.py     success-rate evaluation on unseen mug positions
  floor-pickup/           section 7: controllers, whole-body PPO, recovery steps, tests and films
                          section 8: obj_*.py, picking the named object
media/                    renders, videos, plots
```

## Running it

**Room and CPU training** (Windows or Linux, Python 3.11+):
```
pip install -r requirements.txt
git clone https://github.com/google-deepmind/mujoco_menagerie room/assets/mujoco_menagerie
python room/textures.py                    # generate textures
python room/stage1_room_realistic.py       # open the room in the MuJoCo viewer
python room/train_balance.py --steps 2e6   # short balance training run
```

**GPU walking on Google Colab:** open `gpu-training/colab_g1_walk.ipynb` in Colab, pick a GPU runtime and run all cells. Checkpoints go to Google Drive, and running it again resumes.

**GPU walking** (Linux or WSL2 Ubuntu with an NVIDIA GPU):
```
bash gpu-training/setup_wsl.sh && bash gpu-training/setup_pg02.sh    # run as root; creates /opt/rl02
/opt/rl02/bin/python gpu-training/train_g1.py --env G1JoystickFlatTerrain \
    --total 150e6 --chunk 6e6 --envs 2048 --max-minutes 35 --run g1_walk    # one ~35 min session, resumes automatically
```
`run_session.sh` runs that same session and `run_rough_overnight.sh` the rough-terrain one. Both use `/opt/rl02/bin/python`; set `PYTHON` to use another environment. `watchdog.ps1` is the Windows-side guard and takes the WSL distribution's name as `-Distro`.

**Standing reach** (`--env G1ReachMug`) uses the same MuJoCo Menagerie clone as the room. Set `MENAGERIE_DIR` if yours is somewhere else.

**Mug from the floor** (section 7) also needs the Wuji hand model:
```
git clone https://github.com/wuji-technology/wuji-description assets/wuji-description
python gpu-training/floor-pickup/task_floor.py --seed 0      # one pick-up with the hand-written controller
```

**Named object** (section 8), in the same folder:
```
python gpu-training/floor-pickup/obj_learn.py run --who teacher --start 22000 --n 4 --tag dev    # the hand-written teacher
```

## Credits and licences

This repository contains only original code, results and renders. The robot model is not redistributed; download it from MuJoCo Menagerie as shown above.

- **Unitree G1 model**: Unitree Robotics, BSD-3-Clause, via [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- **Wuji Hand 2 model**: Wuji Technology, MIT, via [wuji-description](https://github.com/wuji-technology/wuji-description)
- **MuJoCo / MJX**: Google DeepMind, Apache-2.0
- **MuJoCo Playground** (G1 joystick environment): Google DeepMind, Apache-2.0
- **MuJoCo Warp** and **NVIDIA Warp**: Google DeepMind and NVIDIA, Apache-2.0
- **Brax** and **JAX**: Google, Apache-2.0
- **Stable-Baselines3** (MIT), **Gymnasium** (MIT), **PyTorch** (BSD-3-Clause)

**Concepts used in section 7:** proximal policy optimisation (Schulman et al. 2017), dataset aggregation, DAgger (Ross, Gordon and Bagnell 2011), noise in demonstrations, DART (Laskey et al. 2017), and the
capture point as a sign of lost balance (Pratt et al. 2006).

**Concepts used in section 8:** those of section 7 without the capture point, plus residual policy learning (Silver et al. 2018; Johannink et al. 2019), a critic with extra information during training (Pinto et al. 2017), and averaging of training snapshots (Izmailov et al. 2018), which I only tried for smoother motion.

The original code here is under the [MIT License](LICENSE).

## Purpose and disclaimer

This is a personal learning and research project. It is not a product and is not affiliated with any company or university named here.

- **Simulation only.** Nothing here has been tested or approved for use on real robots. Please do not rely on it for safety, medical or traffic decisions.
- **Third-party work.** The code is my own. The libraries and robot models it uses belong to their authors and keep their own licences, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Product names and trademarks belong to their owners, who do not sponsor or endorse this project.
- **Something not credited correctly?** Please open an issue and I will fix it quickly.
