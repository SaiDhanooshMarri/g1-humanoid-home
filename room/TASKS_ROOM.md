# Trainable tasks for the G1 in the realistic room

Scene: `realistic_room.build_realistic_scene()`. It's an 8 m × 6 m room with a bed, sofa, coffee table and rug, a work table and chair, a bookshelf, a kitchen counter, a hinged door (`door_hinge`), a trash bin (`ids["bin_center"]`), and 16 free objects: 4 mugs, 4 books, a cardboard box, a ball and 6 trash items. Names are in `ids["objects"]` and `ids["object_kinds"]`.

The robot is the Unitree G1 with hands: 43 PD position actuators, and the `stand` keyframe at the origin facing +x.

Shared defaults (same as `envs/g1_env.py`):
- **Action:** 43 joint targets in [-1, 1], mapped to the actuator ranges, at 50 Hz (`FRAME_SKIP=10`).
- **Base observation (96):** pelvis height, projected gravity, base linear and angular velocity, joint positions relative to stand, and joint velocities.
- **Task observations** add target and object positions in the robot's own frame (heading-relative).
- **Cameras:** `head_cam` (on the torso, looking forward), `overview`, `overview_2`, `living_room`, `table_closeup`, `robot_view`. Images from `mujoco.Renderer` can feed a vision policy or VLA later.

**About training times.** Estimates assume Stable-Baselines3 PPO/SAC on this laptop (i7-11800H, RTX 3070 Laptop). MuJoCo physics runs on the **CPU**, so the CPU sets the speed and the GPU barely helps a small MLP policy. The full room runs at about 3.7× real time on one core.
- Train locomotion in the bare shell (`_build_shell` in `envs/g1_env.py`) with 8 or more parallel envs (`SubprocVecEnv`), then fine-tune or test in the furnished room.
- Humanoid walking with PPO usually needs 50–200 million steps, which means overnight to multiple days on a laptop CPU. The real speed-up is GPU simulation (MJX/mjlab with `g1_mjx.xml`), which needs Linux or WSL2 for JAX on the GPU.

| # | Task | Difficulty | Hands? | Rough time (3070 laptop) |
|---|------|-----------|--------|--------------------------|
| 1 | Balance under pushes | ★☆☆☆☆ | no | 1–3 h |
| 2 | Turn in place to face an object | ★★☆☆☆ | no | 3–8 h |
| 3 | Standing reach: touch a mug with the right hand | ★★☆☆☆ | yes (arm + hand) | 1–4 h |
| 4 | Walk to a target point on the open floor | ★★★☆☆ | no | overnight–2 days |
| 5 | Kick or push the ball to a target | ★★★☆☆ | no | 1–2 days after #4 |
| 6 | Navigate to a named object around furniture | ★★★★☆ | no | 2–4 days (with #4 as warm start) |
| 7 | Push the cardboard box to a marked spot | ★★★★☆ | optional | 2–4 days |
| 8 | Sit on the chair and stand back up | ★★★★☆ | no | 2–5 days |
| 9 | Open the door | ★★★★★ | yes | days; needs demos or curriculum |
| 10 | Pick up trash and drop it in the bin | ★★★★★ | yes | weeks; hierarchical / imitation |
| 11 | Carry a mug from the coffee table to the work table | ★★★★★ | yes | weeks; hierarchical / imitation |
| 12 | Tidy the books onto the shelf | ★★★★★ | yes | research-level |
| 13 | Make a cup of tea | ★★★★★ | yes, both | research-level; chain of learned skills |
| 14 | Set the table for one | ★★★★★ | yes | weeks; chain of learned skills |
| 15 | Clear the coffee table into the kitchen | ★★★★★ | yes | weeks; reuses 10, 11 |
| 16 | Answer a spoken request ("bring me the blue mug") | ★★★★★ | yes | research-level; vision + language + skills |
| 17 | Sort the room from the head camera: every object to its home | ★★★★★ | yes | research-level; vision-driven skill chain |
| 18 | Find a hidden object (search the room by looking) | ★★★★☆ | no | weeks; vision policy + walking |
| 19 | Notice and fix what changed ("someone moved the chair") | ★★★★★ | optional | research-level; scene memory + skills |

---

## 1. Balance under pushes
- **Observation:** base 96, plus the time since the last push.
- **Action:** 43 joint targets (or only the 29 body joints, with the hands held at stand).
- **Reward:** +alive, −tilt, −|pelvis height − 0.79|, −action rate, −joint velocity. Random 50–150 N pushes on `torso_link` for 0.1 s every 2–4 s (`stage2_poses.py` already has the push code).
- **Success:** survives 20 s with 5 or more pushes and no fall (pelvis above 0.45 m, tilt below 60°).

## 2. Turn in place to face an object
- **Observation:** base, plus the heading error (sin and cos) to a random object from `ids["objects"]`.
- **Reward:** +cos(heading error), −foot slip, −tilt, small −energy.
- **Success:** heading error under 10° held for 1 s, feet inside a 0.3 m circle.

## 3. Standing reach: touch a mug (best first manipulation task)
- **Setup:** turn on the pelvis weld (`use_weld=True`) or hold the legs at stand, so only the 7 right-arm joints and 7 right-hand joints are learned. Put a mug on a stand or the coffee table about 0.4–0.6 m in front of the robot, at random positions.
- **Observation:** arm and hand joints, plus the mug position relative to the right palm.
- **Reward:** −distance(palm, mug), +bonus when touching, −knocking the mug over (mug tilt), −action rate.
- **Success:** palm within 3 cm of the mug for 0.5 s without tipping it.

## 4. Walk to a target point
- **Observation:** base, plus the target (dx, dy) in the robot frame.
- **Reward:** +velocity toward the target (capped at 0.6 m/s), +reach bonus, −tilt, −torque, −foot air-time shaping (as in legged_gym), −falls.
- **Success:** within 0.3 m of the target. Start in the bare shell, then move to the room with targets placed only in free space.

## 5. Kick or push the ball to a target
- **Observation:** base, plus the ball position and velocity, plus the goal position (robot frame).
- **Reward:** +ball velocity toward the goal, −ball-to-goal distance, standing terms.
- **Success:** the ball stops within 0.5 m of the goal.

## 6. Navigate to a named object around furniture
- **Observation:** base, plus the target object position, plus 16–32 horizontal range rays (`mj_ray`) or a coarse occupancy patch.
- **Reward:** progress toward the target (geodesic or straight-line), −collision with any static geom, standing terms.
- **Success:** within 0.6 m of the object with no furniture collisions. Warm-start from task 4.

## 7. Push the cardboard box to a marked spot
- **Observation:** base, plus the box pose and goal (robot frame).
- **Reward:** +box velocity toward the goal, −box-to-goal distance, −hand-box distance (shaping), standing terms.
- **Success:** the box center is within 0.2 m of the goal.

## 8. Sit on the chair and stand back up
- **Observation:** base, plus the chair seat pose (robot frame), plus a phase flag (sit or stand).
- **Reward:** sit phase: pelvis over the seat and pelvis z at about 0.5 m, low velocity. Stand phase: back to the stand pose. −impact force.
- **Success:** seated for 2 s, then standing for 2 s without falling.

## 9. Open the door
- **Observation:** base, plus the door handle position, plus `door_hinge` angle and velocity.
- **Reward:** +hinge angle (up to 1.2 rad), −hand-handle distance (shaping), standing terms.
- **Success:** the door is open past 70°. Needs a reach policy (task 3) and a stable stance first.

## 10. Pick up trash and drop it in the bin
- **Structure:** hierarchical. Navigate to the trash (6), crouch and grasp with hands, carry, release over the bin (`ids["bin_center"]`).
- **Reward:** staged (reach, grasp, lift, carry, drop), −falls.
- **Success:** a `trash_*` body ends inside the bin box.
- **Practical route:** scripted or teleoperated demos plus imitation learning, or train each skill separately.

## 11. Carry a mug from the coffee table to the work table
Same structure as task 10, plus keeping the mug upright (−mug tilt). Success: the mug rests on `work_table_top` and is upright.

## 12. Tidy the books onto the shelf
Grasp a `book_table_*`, carry it, and insert it upright between `shelf_book_*`. Precise, contact-rich, two-handed. A good long-term VLA target.

---

## Long-horizon household tasks (13–16)

These are the "day in the life" goals. None of them can be learned end-to-end with PPO from a single success reward: the reward arrives only after hundreds of correct actions, so random exploration never finds it. Instead, each one is a **sequence of reusable skills**, each trained on its own with a dense reward, plus a **task planner** that chains them and checks the result of every step (the same pattern as the dexterous-hand puzzles). Later, a vision-language-action model can replace the hand-written planner.

Shared skills they need: walk to a pose (4, 6), reach (3), grasp with the hands, carry upright (11), place on a surface, open/close (9), pour.

## 13. Make a cup of tea
- **Scene additions:** a kettle on the kitchen counter (with a hinged lid and a "water level" variable), a tea-bag box, a mug, a sink tap button. Liquids are simulated as a level variable plus a pour-angle rule, not as fluid.
- **Skill chain:** walk to the counter, grasp kettle, fill at the tap (hold under it until the level reaches a mark), place on its base and press the switch, wait, grasp a tea bag and drop it in the mug, pour from the kettle (tilt until the mug level rises, without spilling), walk the mug to the work table and place it upright.
- **New skills to train:** press a button with a fingertip, pour (reward: mug level up, spill down, kettle upright afterwards), pick a small light object (tea bag).
- **Success:** the mug on `work_table_top`, upright, with a tea bag inside and the level above 70 %, with nothing spilled and no fall.

## 14. Set the table for one
- **Skill chain:** fetch a plate, a mug and a book (as a stand-in for cutlery) one by one from the counter and shelf, and place each on a marked spot on the work table, then pull out the chair.
- **Success:** every item within 5 cm and 15° of its spot, upright, and the chair pulled out by at least 20 cm.

## 15. Clear the coffee table into the kitchen
- **Skill chain:** for every object on the coffee table: identify it (vision, see the head-camera test), choose a destination (mugs to the counter, trash to the bin, books to the shelf), then carry it there. Repeat until the table is empty.
- **Success:** the coffee table empty, every object in its right place, in under 3 minutes of simulated time.

## 16. Answer a spoken request
- **Example:** "bring me the blue mug from the kitchen".
- **Structure:** language and the head camera pick the object and the destination (extends the vision + language test), then the skill chain fetches it and walks back to the person (a marker in the room).
- **Success:** the correct object handed over (placed within reach of the marker) for 8 of 10 different requests.

## Vision as the input (tasks 17–19)

In tasks 1–16 the policies may read object positions from the simulator. These three tasks take that away: the robot only gets its **head camera** (RGB + depth, 128 × 128 or 224 × 224), its own joint and body state, and a goal. That is what a real robot has.

**Perception stack.**
1. **Object detector / segmenter** trained on rendered images. The simulator gives perfect labels for free: segmentation masks, object class and 3D pose for every frame. Randomise textures, lighting and camera noise so it doesn't overfit to one look.
2. **Object map.** Detections plus depth are turned into 3D positions in the room frame and kept in a small memory (what is where, last seen when), so objects behind the robot are not forgotten.
3. **Skills** (walk, reach, grasp, carry, place) take targets from the map instead of from the simulator.
4. Later, replace 1–2 with an end-to-end vision policy trained by **teacher–student distillation**: a teacher trained with true positions, a student that copies it from camera images only.

The vision + language test (section 4 of the README) already shows that the head camera plus a small CNN can pick the right mug 54 % of the time; this stack is the grown-up version of it.

## 17. Sort the room from the head camera
- **Start:** 16 objects scattered at random over the floor, sofa, tables and bed (mugs, books, a ball, a box, trash).
- **Rules:** mugs → kitchen counter, books → shelf, trash → bin, ball and box → a corner mat.
- **Loop:** look around (turn the head and body), build the object map, pick the nearest unsorted object, walk to it, pick it up, carry it to its home, place it, update the map. Repeat until the map holds no unsorted objects, then do a final check sweep.
- **Reward / training:** each skill is trained on its own (dense rewards). The top-level loop is a planner over the map; an RL high-level policy that chooses the order can be added later (reward: objects sorted per minute, −falls).
- **Success:** at least 14 of 16 objects at home within 10 minutes of simulated time, with no falls and no broken items (a mug landing hard counts as broken).

## 18. Find a hidden object
- **Setup:** a named object ("the red ball") is placed out of view: under the table, behind the sofa, on a high shelf.
- **Policy:** a vision policy picks where to walk and look next (reward: +1 when the object is detected with confidence, −time); the walking policy carries it out.
- **Success:** the object is centred in the head camera and within 1.5 m in under 60 s, on rooms the policy has not seen.

## 19. Notice and fix what changed
- **Setup:** the robot looks around the tidy room and stores the object map. Then up to three things are changed while it "isn't looking": a chair pulled out, a book on the floor, the door left open.
- **Task:** look again, compare with the stored map, list the differences, and undo them with the existing skills (push the chair in, shelve the book, close the door).
- **Success:** all differences found (no false alarms) and at least 2 of 3 fixed.

---

## Recommended first three
1. **Task 1, balance under pushes.** Fastest win. It teaches reward shaping and observation design, and gives you a robust standing controller that every other task needs.
2. **Task 3, standing reach to a mug.** Manipulation without balance (the weld holds the robot), with small action space and quick training. It's the stepping stone to grasping, doors and VLA work.
3. **Task 4, walk to a target point.** The core locomotion skill that tasks 5–11 build on. Train it in the bare shell in parallel, overnight, then test it in the room.
