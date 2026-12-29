# dv-hammer-strike: DexVerse FunctionalHammerStrike with its human teleop demos

Source: DexVerse release, collection `cross_20`, task `Dexverse-FunctionalHammerStrike-v0`, robot `floating_sharpa_right`:
20 demos teleoperated by a person, all successful in the source simulator.
Demonstrations and assets: CC BY 4.0, "DexVerse Project Contributors" (huggingface.co/datasets/dexverse/DexVerse_release).
Task code: BSD-3-Clause (github.com/ycyao216/DexVerse, revision 30cc673; `tasks/config/functional/hammer_strike_cfg.py`,
success in `tasks/mdp/terminations.py` `hammer_strike_success`).

- `task.py`, `task.json`: the task for our simulator. Objects keep the source scene's names: `object` (the hammer),
  `hammer_stand`, `hammer_target` (the block with the nail; joint `nail_prismatic`, positive = driven in).
- `layouts.json`: where the three objects start in each of the 20 demos, in our world frame. `DEXBENCH_DV_LAYOUT=k` starts the task from demo k's layout.
- `demos/demo_NN.npz`: demo NN on our robot at 20 Hz (fields in `scripts/tasks/dexverse_convert.py`), including the recorded
  poses of the three objects and the nail joint (`obj_hammer_target_joints`).
- `demos/demo_NN.steps.jsonl`: the same motion as joint-target commands. `demos/index.json`: source episode, length and reachable share of every demo, and the scene shift (`scene_shift_m`).

Check without a simulator: `python scripts/tasks/dv_task_check.py dv-hammer-strike` runs `success()` on every demo's recorded
states: 20 of 20 consistent (not success at frame 0; first success 3 to 4 frames before the last frame).

## What is ported

| object | file | scale | mass | kind | notes |
|---|---|---|---|---|---|
| `object` | `ycb/048_hammer_usd/048_hammer.usd` | 1.2 | 0.6 kg | loose rigid body | the file's own collider (mesh, convex decomposition); friction 0.5/0.5 |
| `hammer_stand` | primitive cylinder | radius 0.1, height 0.05 | none | fixed | colour (0.35, 0.22, 0.12) |
| `hammer_target` | `dexverse_authored/nail_board/nail_board.usd` | 1 | file's own (block 4 kg, nail 0.2 kg) | articulation, root fixed to the world by the file's `root_joint` | colliders: the file's box (block) and two cylinders (nail); gravity off on both bodies; joint `nail_prismatic`: stiffness 0, damping 0.1, no friction, effort limit 1.0, velocity limit 10.0, start 0, limits 0..0.07 m; 16 position / 1 velocity solver iterations |

Success: `abs(q_nail - q_start) >= 0.06` m (source: `press_distance_m = 0.06`, `press_mode = "displacement"`) and, on the
same step, no fingertip point of either hand inside the source's forbidden zone: a sphere of radius 25 mm fixed to the
block, 134 mm above its centre, where the nail head starts (`target_forbidden_zones`). No partial
credit in the source, so `score` is 1 or 0. `distance` is the remaining travel to 0.06 m.

## Differences from the source

1. **Hand-on-nail gate: ported.** The source refuses success while any fingertip body origin is inside a sphere of
   radius 25 mm centred 134 mm above the block's centre (where the nail head is at joint position 0; the sphere does
   not move with the nail). `task.py` applies the same point test (`zone_violated`) to the ten fingertip-link origins
   of both hands (the source has one hand), read from the simulator each control step by a dvkit `on_step` callback;
   if they cannot be read, the server log gets a `DV_ZONE_GATE ERROR` line and no step counts as a success. The CPU
   check has no fingertip points and skips the zone. Not yet run in our simulator. In the 20 demos no fingertip point comes closer than 126 mm to that centre (measured on the `fingertips` field of the converted demos, which holds our hand's fingertip points, not the source's fingertip body origins).
2. **Gravity on the nail: same as the source now.** The source spawns the block and nail with gravity disabled
   (`hammer_strike_cfg.py:119`). `task.py` passes `gravity=False` to `dvkit.usd`, which disables gravity on every body of
   the object. That the nail then stays at joint position 0 until struck has not been run in our simulator.
3. **Nail drive limits: same as the source now.** The source sets `effort_limit_sim = 1.0` and `velocity_limit_sim = 10.0`
   on the nail actuator (`:233-234`). `task.py` sets `Joint(effort_limit=1.0, velocity_limit=10.0)`, which replaces the
   file's authored values (drive max force 50, max joint velocity 0.5 m/s).
4. **Solver iterations.** Block and nail: same as the source, 16 position / 1 velocity (`hammer_strike_cfg.py:123-124`);
   that is dvkit's default and `task.py` does not change it. Hammer: the source's `build_object_cfg_from_usd` sets
   16 position / 0 velocity (`functional/base_cfg.py:145-146`); here it has dvkit's defaults, 16 / 1, with max
   depenetration velocity 1 m/s and contact offset 2 mm with rest offset 0. So the hammer's velocity iterations differ
   (1 here, 0 in the source).
5. **Hammer friction.** The source cfg declares static/dynamic friction 2.0 for the hammer (`:205-206`) but
   `functional/base_cfg.py` `build_object_cfg_from_usd` (`:113-153`) never uses those arguments and no event applies a
   material, so the source hammer runs with Isaac Lab's default material (0.5/0.5, restitution 0). The port sets 0.5/0.5,
   the value the demos were recorded with, not the declared 2.0.
6. **Success timing.** The source ends the episode at the first step the test is true; here it must hold for 0.15 s,
   3 steps at 20 Hz (`SUCCESS_HOLD_S`). The source's demo recorder asked for 10 passing steps in a row at 60 Hz (0.167 s).
7. **Source docstring vs code.** The source module docstring also lists "affinity-zone overlap between the hammer head and
   the nail" and a hammer-head forbidden zone; the code has neither (`forbidden_zones = ()`, no overlap test). Nothing to port.
8. **Randomisation.** The source draws at every reset: hammer x in [-0.05, 0.2], y in [-0.2, -0.05] around its nominal
   spot, yaw in [-1.4, -0.9] rad; block x in [-0.05, 0.2], y in [0, 0.1] around its nominal spot, at least 0.10 m (xy)
   from the hammer; the stand is placed from the hammer's pose (offset (-0.07, 0.08) in the hammer's frame). Here the
   start is one of the 20 recorded layouts and nothing is drawn.
9. **Stand.** Kinematic rigid body (mass 1.0, unused) in the source; a fixed task-file `Cylinder` here, with this
   simulator's default material for primitives.
10. **Hammer start height.** As in the source, the hammer's origin starts 20 mm above the stand top
    (`object_half_height = 0.02`), while the mesh's underside is at the origin's height, so the hammer drops at the start. In the
    recording (demo 0) its origin falls 25 mm within three frames and it comes to rest tilted by about 6 degrees,
    overhanging the stand. The layouts keep the recorded pre-drop start pose.
11. **Observations, rewards, other terminations.** The source's observation terms (nail press depth, block position,
    required press distance, object pose), its shaping rewards and its out-of-bounds termination (hammer leaving the
    table footprint) are not ported. Source control rate 60 Hz (physics 120 Hz); ours 20 Hz.
12. **Table and placement.** One fixed shift of the whole scene, (+0.50, -0.15, +0.1475) m (source table top z 0.600,
    ours 0.7475); table size, friction and contact parameters are this simulator's. In layouts.json the hammer's origin
    is at x 0.46 to 0.69, y -0.54 to -0.40, the stand at x 0.48 to 0.75, y -0.44 to -0.30, and the block at x 0.45 to
    0.68, y +0.05 to +0.15 (left of the midline). Our arm reaches every frame (`reachable_share` >= 0.999) of 9 of the
    20 demos; lowest share 0.842, median 0.9705.
13. **Not verified in a simulator.** Only the CPU check was run; nothing here has been run in our simulator yet. In
    particular unverified: that the block stays at its layout pose (its `root_joint` ties it to the world with no
    body0, and dvkit references the file under a posed parent prim), that the nail stays up with gravity off, and how
    the nail moves under a strike with the drive limits above. Colliders: the file authors its own (a box and two
    cylinders), so by dvkit's rule it keeps exactly those and its `visuals` Cube/Cylinder prims get none.

What is the person's and what is ours: the wrist path, finger motion, hammer motion and nail motion are the recording.
The arm joints are computed (the source hand has no arm). Replaying on our robot need not succeed.
