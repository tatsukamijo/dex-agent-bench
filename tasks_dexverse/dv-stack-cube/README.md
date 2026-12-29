# dv-stack-cube: DexVerse StackCube with its human teleop demos

Source: DexVerse release, collection `cross_20`, task `Dexverse-StackCube-v0`, robot `floating_sharpa_right`:
20 demos teleoperated by a person, all successful in the source simulator. The project's teleoperation streams the
simulation to an XR headset and retargets the tracked hand to the robot hand (its README names Apple Vision Pro; the
release does not say which device recorded these files). They were recorded with this hand: the same task's files for
other hands have different start layouts, lengths and wrist paths, and the file header marks them `recorded`.
Demonstrations and assets: CC BY 4.0, "DexVerse Project Contributors" (huggingface.co/datasets/dexverse/DexVerse_release).
Task code: BSD-3-Clause (github.com/ycyao216/DexVerse, revision 30cc673).

- `task.py`, `task.json`: the task for our simulator (success test copied from the source).
- `layouts.json`: where the cubes start in each of the 20 demos, in our world frame. `DEXBENCH_DV_LAYOUT=k` starts the task from demo k's layout.
- `demos/demo_NN.npz`: demo NN on our robot at 20 Hz (fields in `scripts/tasks/dexverse_convert.py`): right tool point pose,
  22 finger joints (measured and commanded), fingertip points, arm joints by inverse kinematics, cube poses.
- `demos/demo_NN.steps.jsonl`: the same motion as joint-target commands, for `scripts/tasks/dv_demo_replay.sbatch`.
- `demos/index.json`: source episode, length and reachable share of every demo.

What is the person's and what is ours: the wrist path, finger motion and cube motion are the recording. The arm joints
are computed (the source hand has no arm). Replaying on our robot need not succeed: our arm tracks the wrist path with
its own lag and our contact parameters differ.

Nothing in this folder is given to an agent by the existing run scripts.
