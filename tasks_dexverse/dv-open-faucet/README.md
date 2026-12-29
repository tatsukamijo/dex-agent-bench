# dv-open-faucet: DexVerse OpenFaucet with its human teleop demos

Source: DexVerse release, collection `cross_20`, task `Dexverse-OpenFaucet-v0`, robot `floating_sharpa_right`:
20 demos teleoperated by a person, all successful in the source simulator (2.35 to 3.2 s each; every one turns the
right handle to its -90 degree stop).
Demonstrations and assets: CC BY 4.0, "DexVerse Project Contributors" (huggingface.co/datasets/dexverse/DexVerse_release).
Task code: BSD-3-Clause (github.com/ycyao216/DexVerse, revision 30cc673), `tasks/config/articulation/openfaucet_cfg.py`
on `tasks/config/articulation/articulation_base/articulation_base_cfg.py`.

- `task.py`, `task.json`: the task for our simulator (objects through `../dvkit.py`, success test copied from the source).
- `layouts.json`: where the faucet, sink and pedestal start in each of the 20 demos, in our world frame.
  `DEXBENCH_DV_LAYOUT=k` starts the task from demo k's layout.
- `demos/demo_NN.npz`: demo NN on our robot at 20 Hz: right tool point pose, finger joints (measured and commanded),
  fingertip points, arm joints by inverse kinematics, object poses, and `obj_articulation_joints` (columns: left
  handle, right handle; rad).
- `demos/demo_NN.steps.jsonl`: the same motion as joint-target commands.
- `demos/index.json`: source episode, length and reachable share of every demo, and the scene shift (`scene_shift_m`).

## What is on the table

| name | file | scale | body | mass | contact friction | collider |
|---|---|---|---|---|---|---|
| `articulation` (faucet) | `synthesis/faucet001/model_faucet_3__cleaned__collsimple.usd` | 0.75 | articulation, base body `E_body_1` fixed to the world | file's own: base 4 x 1.0 kg, each handle 0.12 + 0.01 kg | file's own material: static 0.8, dynamic 0.4, restitution 0.6 | file's own: convex decomposition (spout, handles), convex hull (three base plates) |
| `sink` | `synthesis/sink/sink.usd` | 0.83 | kinematic rigid body | 1.0 kg (nominal) | none set (simulator default) | file's own: convex decomposition |
| `faucet_support` | primitive box 0.12 x 0.32 x 0.10 m, colour (0.8, 0.8, 0.8) | - | drawn only (`dvkit.ghost_box`), does not move | - | - | none |

Faucet joints, both passive (stiffness 0, damping 0, joint friction 0.4 N m static / 0.3 N m dynamic, armature 0.01),
both starting at 0:
`RevoluteJoint_faucet_3_left` (0 to +90 degrees) and `RevoluteJoint_faucet_3_right` (-90 to 0 degrees), about the
vertical axis. The faucet is turned -90 degrees about z, so its right handle is on the robot's right.

Success (source: `mdp.joint_relative_move`, mode `displacement`, `>=`, reduce `any`, all joints): some joint is at
least 80 degrees (`math.radians(80)`) from its start angle. It is an absolute angle, not a fraction of the joint range,
and either handle counts. Score: the source's reward term `mdp.joint_open_reward`, max |joint angle| / 80 degrees,
clipped to 0..1.

## Differences from the source

- **Which faucet file.** The config names `model_faucet_3.usd`; the source's loader replaces it with the cached repairs
  beside it (`__cleaned`: one articulation root instead of two; `__collsimple`: the six `sdf` colliders rewritten to
  `convexDecomposition`). We load that final file directly. No SDF collider exists on either side.
- **Joint friction model: same values as the source now.** The source sets static joint friction 0.4, dynamic joint
  friction 0.3 and armature 0.01 through its actuator. `task.py` passes all three (`Joint(friction=0.4,
  dynamic_friction=0.3, armature=0.01)`), and dvkit hands them to the actuator. How the handles then move has not been
  run in our simulator. The source also sets the drive's maximum effort to 0, which `task.py` does not; with zero gains
  that changes nothing.
- **Fixed base.** The file does not fix the faucet: the source config does (`articulation_fix_root_link = True`, which
  makes Isaac Lab add a fixed joint from the world to `E_body_1`). Here `dvkit.usd(fix_base="E_body_1")` adds that
  joint, with the base's world pose (as placed by the layout) as the joint's world-side frame. This path has not been
  run in our simulator yet.
- **Pedestal: drawn only, as in the source.** In the source `faucet_support` is drawn only (kinematic, collision
  disabled): the hand passes through it. Here it is a `dvkit.ghost_box`, which is drawn and has no collider. The
  handles clear its top by 6 mm.
- **Placement randomisation.** The source moves the faucet at every reset (x uniform in +0..0.2 m, y in -0.2..0.2 m,
  no rotation) and re-seats the sink (25 cm nearer the robot, 10 cm lower) and pedestal relative to it. Here the start
  is one of the 20 recorded placements; nothing is randomised.
- **End of episode.** The source ends the episode on the first step the success test is true (60 Hz control); here the
  test runs at 20 Hz and must be true for `SUCCESS_HOLD_S = 0.15` s (3 steps in a row). The source's only other termination is the 20 s time limit; it has no
  term that needs contact sensing.
- **Not ported.** Observation terms (articulation link poses in the table frame, joint angles, "open amount", link and
  joint velocities, fingertip contact forces against the faucet from contact sensors), the action penalties in the
  reward, and the teleoperation device setup.
- **Solver settings.** The source runs the faucet with 16 position and 1 velocity solver iterations and self-collision
  off at 120 Hz physics; dvkit's default is the same 16 / 1 with self-collision off (`task.py` does not change it), at
  our simulator's step. The sink has 16 position iterations on both sides; its velocity iterations are 0 in the source
  and 1 here (dvkit's default). Faucet and sink colliders get dvkit's default contact offset 2 mm with rest offset 0,
  and their bodies its 1 m/s max depenetration velocity.
- **Sink orientation.** The source builds the sink's rotation with scipy (x, y, z, w order) and passes it where
  Isaac Lab expects (w, x, y, z). The rotation that results (half a turn about the y+z diagonal) is what stands the
  basin upright, and it is what the demos recorded; `layouts.json` carries that recorded rotation and we use it as is.
- **Scene shift and robot.** The whole scene is shifted by (0.30, 0.10, 0.1475) m. The source hand floats; ours is on a
  6-joint arm that reaches every frame (`reachable_share` >= 0.999 in `demos/index.json`) of 11 of the 20 demos; lowest
  share 0.618, median 1.0. Replaying need not succeed.
- **Distance.** `distance()` reports radians still to turn, not metres.

Checked only without a simulator: `scripts/tasks/dv_task_check.py dv-open-faucet` evaluates `success()` on the recorded
object states of all 20 demos. The objects have not been loaded in our simulator yet. Unverified there: the fixed-base
joint, that the handles stay where they are left and how they turn with the joint friction and armature, and that the
pedestal is drawn without colliding.

Nothing in this folder is given to an agent by the existing run scripts.
