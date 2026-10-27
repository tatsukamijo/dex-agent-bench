# Task 6: open a bottle on the DexJoCo Panda rig (`DEXICL_TASK=bottle`)

A new task, not part of DexJoCo, on the same two-Panda Sharpa Wave rig as the microwave task (`docs/MICROWAVE.md`): same
task frame, executor, approver, cameras, observation text and 56-dim action space. The scene is the Sharpa microwave scene
with the microwave and hot dog removed (as `pick_env` does) and a capped bottle added, cached as
`data/dexjoco/bottle_sharpa.xml`. Implementation: `dexicl/bottle_env.py`.

## Task

"Open the bottle: unscrew its blue cap by turning it counterclockwise (seen from above) through at least one full turn, and
leave the bottle standing upright. The bottle stands loose on the table and spins if the cap is twisted without holding it."
The instruction names no hand: which hand holds the bottle and which turns the cap is the agent's choice (and, with
retrieval on, can come from the clips; VITRA-1M's kitchen footage has many cap-twisting clips).

## Objects

* Bottle (free body, 250 g): a glass lab bottle (GL45 media-bottle look), 12.4 cm tall; body cylinder 6.2 cm across
  (0-8.5 cm, milky translucent, two faint graduation bands), short shoulder 5.4 cm across and neck 4.3 cm across. Base
  friction 0.12 (with contact priority, so the table's friction of 1 does not override it).
* Cap (child body on a hinge about the bottle axis, 15 g): wide, 5.3 cm across, 2.5 cm tall (9.9-12.4 cm), friction 1.5
  against the fingers; collision is a cylinder, the 16 alternating light/dark blue ribs are visual only.
  Joint friction 0.05 N m, so the cap turns only under a firmer twist than the one that spins a loose bottle.
  Checked in sim with a hand-like twist (cap driven through 230 degrees at 2 rad/s by a stiff torque-limited loop): with
  the bottle loose the cap turned 0 degrees relative to it and the bottle spun along; with the bottle held the cap turned
  225 degrees, needing a peak of 0.067 N m (about 3.5 N of tangential fingertip force at the cap's rim). This makes the
  task bimanual. Hinge range [0, 30] rad:
  positive = counterclockwise from above = loosening; it cannot be tightened past closed. There is no thread lift and the
  cap never comes off; the task ends at one full turn.
* Marks: an orange mark on the cap's side and a black mark on the shoulder show the cap's rotation in the images.
* Layout per seed (`bottle_env.sample_layout`): table height dh ~ U(0, 0.05); bottle at task x ~ U(0.60, 0.70),
  y ~ U(-0.02, 0.10) (between the arms; the left base is at y = +0.40, the right at -0.32), random yaw.

## Success and metrics

Success: cap turned >= 360 degrees relative to the bottle and the bottle upright (tilt < 25 degrees) at the end. Wrist yaw
is bounded to [-pi, pi] and each move to 1 rad of rotation, so one full turn needs at least one regrasp of the cap.
Metrics (`BottleEnv.metrics`): `cap_turn_deg`, `cap_turn_max_deg`, `bottle_spin_deg`, `upright`, `bottle_lift_cm`,
`cap_held_left/right`, `bottle_held_left/right`, `opened`, `success`. The observation text carries a `state[bottle]` line
with the same information. Budget: 50 LLM calls per episode.

## Running

Inside the workbench allocation: `bash <scratchpad>/analysis/run_task_on_workbench.sh bottle <tag> <prior 1|0> [seed]
[episodes]`; or `slurm/prior_trials.sbatch bottle <tag> 0 "1" <prior> gpt-6-astra codex`. The task is bimanual
(`--side bimanual`).
