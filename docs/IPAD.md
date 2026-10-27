# Task 4: unlock the tablet on the DexJoCo Panda rig (`DEXICL_TASK=ipad`)

A port of DexJoCo-X's `benchmark7_v3_bimanual_unlock_ipad` (Sharpa Wave variant) to this harness: the same two Franka Panda
arms with Sharpa Wave hands as the microwave task (`docs/MICROWAVE.md`), same task frame, executor, approver, cameras,
observation text and 56-dim action space. The scene XML is the DexJoCo file with the shared rig patches
(`mw_env.patch_rig`), cached as `data/dexjoco/ipad_sharpa_patched.xml`. Implementation: `dexicl/ipad_env.py`.

## Scene

A tablet (27 x 41 cm, 3 cm thick, 150 g, free body) leans on a static stand on the table. It sits in landscape orientation,
screen toward the robots, leaning back 30 degrees from vertical; its centre sits over the stand, about 15 cm above the table
(the `ipad_body` origin is the midpoint of one short edge, so lift and position are measured at the screen geom, not the
body origin). The screen shows ten digit discs (radius 2.4 cm) laid out as a phone keypad; because the tablet is turned
sideways, the digits 1, 2, 3 form the right-hand column as seen from the robots (1 at the top, 3 at the bottom) and 0 is at
the far left.

Layout per seed (`ipad_env.sample_layout`): table height dh ~ U(0, 0.05) as in the microwave task; the stand's world xy
~ U([-0.43, -0.10], [-0.31, 0.06]) (task frame x 0.62-0.74, y -0.10..0.06), tablet and stand moved together as in
DexJoCo's reset. DexJoCo samples the stand in [-0.35, 0.05] x [-0.30, 0.10]; the far part of that range puts the digits
more than 0.9 m from the right arm base, beyond this harness's IK reach, so the stand is kept 8 cm nearer than DexJoCo's
nearest position (deviation).

## Rule (`DEXICL_IPAD_RULE`)

DexJoCo's unlock logic is ported as is: a press is a rising edge of fingertip contact with a digit disc (or with the screen
panel within 1.15 disc radii of a password digit); after a correct press the fingertip must leave the screen before the next
press counts; a wrong digit latches failure for the rest of the episode; success when 1, 2, 3 have registered in order (the
screen then shows its unlocked picture and the buttons disappear). Touched buttons light up as in DexJoCo.

* `free` (default): fingertips of **either** hand count, but presses only register while the tablet is **off its stand**
  (centre at least 2 cm above its rest height and no tablet-stand contact). Instruction: "Unlock the tablet. Lift it off its
  stand and hold it in the air, then press the digits 1, 2 and 3 on its screen in that order with a fingertip. ..." Which
  hand holds and which presses is the agent's choice, consistent with the experience-retrieval design (the agent is asked
  to decide the arm from the retrieved clips).
* `dexjoco`: DexJoCo's benchmark rule, right-hand fingertips only, lifting not checked, DexJoCo's instruction ("First lift
  the tablet off its stand with the left hand ... then use the right hand to press 1, 2, then 3 ...").

Metrics (`IpadEnv.metrics`): `lift_cm`, `on_stand`, `held_left`, `held_right`, `pressed` (digits registered, in order),
`next_digit`, `unlocked`, `failed`, `lift_max`, `unlocked_step`, `success`, `rule`. The observation text carries a
`state[tablet]` line with the same information. Budget: 50 LLM calls per episode (`tasks.py`).

## Running

On Torch, inside the workbench allocation (prior server resident):
`bash <scratchpad>/analysis/run_task_on_workbench.sh ipad <tag> <prior 1|0> [seed] [episodes]`, or through
`slurm/prior_trials.sbatch ipad <tag> 0 "1" <prior> gpt-6-astra codex` as for the other tasks. Odd seeds only matter for the
layout; the task is bimanual (`--side bimanual`).

Not in this checkout: DexJoCo's `bimanual_assembly` (tray + peg) scene. DexJoCo-X-public only carries LEAP-hand tuning
constants that name the IndustReal 8 mm peg and tray bodies; no XML or meshes, upstream included (checked 2026-10-22).
