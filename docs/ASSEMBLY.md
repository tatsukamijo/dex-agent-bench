# Task 5: peg-in-tray assembly on the DexJoCo Panda rig (`DEXICL_TASK=assembly`)

DexJoCo's `bimanual_assembly` ("Grasp the tray with the left hand and the peg with the right hand, then insert the peg
into the hole") on the same two-Panda Sharpa Wave rig as the microwave task (`docs/MICROWAVE.md`): same task frame,
executor, approver, cameras, observation text and 56-dim action space. Implementation: `dexicl/assembly_env.py`.

## Where the scene comes from

The Sharpa Wave scene set in `third_party/DexJoCo-X-public` (benchmark7_v3) has no assembly task; the official DexJoCo
repository (github.com/brave-eai/dexjoco, Allegro hands) has it: `arena_arm_hand_bimanual_assembly.xml` includes
`industreal_round_peg_8mm.xml` and `industreal_tray_insert_round_peg_8mm.xml` (IndustReal meshes scaled x4.5). Those two
object XMLs and the `industreal_pegs` mesh directory are copied to `data/dexjoco/industreal/`; `assembly_env.assembly_xml()`
takes the Sharpa microwave scene, applies the shared rig patches, removes the microwave and hot dog (as `pick_env` does),
appends the peg and tray bodies and assets (absolute mesh paths) and sets DexJoCo's `noslip_iterations=5`, cached as
`data/dexjoco/assembly_sharpa.xml`. Table and cameras are identical between the two DexJoCo scenes; the arm bases are
not: the official assembly arena mounts them at world x = -0.80, the Sharpa scene's rail is at x = -1.05, so the objects
are 15-25 cm farther from the arms here even after the 5 cm shift below (geometrically harder than DexJoCo's version).

## Objects and layout

* Peg: 3.6 cm diameter, 22.5 cm long, about 25 g; a 13.5 cm round section (the end that goes into the socket) and a 9 cm
  square section. It starts lying flat, round end toward the robots, square end away, yaw within +-10 degrees.
* Tray: 18 x 18 cm base, 1.4 cm thick, about 60 g, free on the table; a raised square socket in its centre (4.05 cm
  opening, 11 cm walls) with a thin "bottom contact" plate at the pocket floor. Clearance to the peg: about 2.4 mm per side.
* Layout per seed (`assembly_env.sample_layout`): table height dh ~ U(0, 0.05); peg world xy ~ U([-0.35, -0.25],
  [-0.30, -0.20]) (task frame x 0.70-0.75, in front of the right arm); tray world xy ~ U([-0.35, 0.15], [-0.25, 0.25])
  (task x 0.70-0.80, in front of the left arm); tray yaw +-20 degrees. DexJoCo samples both 5 cm farther from the rail
  (peg x in [-0.30, -0.25], tray x in [-0.30, -0.20]); they are kept nearer for the same reach reason as the tablet task
  (deviation).

## Success and rule

DexJoCo's success rule, ported: the peg's collision cylinder is in contact with the socket's bottom plate for `INSERT_STEPS`
= 6 consecutive 0.1 s control steps (DexJoCo: 30 steps of 0.02 s). Hands are not part of the rule in either version.
`DEXICL_ASSEMBLY_RULE` only selects the instruction text: `free` (default) names no hand ("Insert the peg into the tray's
square socket: pick up the peg, bring its round end into the socket's opening and push it down until it rests on the
bottom. The tray is loose on the table, so steady it with the other hand while inserting."); `dexjoco` is DexJoCo's sentence.

Metrics (`AssemblyEnv.metrics`): `peg_end_to_socket_bottom_cm`, `peg_in_socket`, `peg_axis_cos` (peg axis vs socket axis),
`bottomed`, `peg_held_left/right`, `tray_held_left/right`, `tray_lift_cm`, `inserted`, `insert_max_steps`, `success`,
`rule`. The observation text carries a `state[assembly]` line with the same information. Budget: 50 LLM calls per episode.

## Running

Inside the workbench allocation: `bash <scratchpad>/analysis/run_task_on_workbench.sh assembly <tag> <prior 1|0> [seed]
[episodes]`; or `slurm/prior_trials.sbatch assembly <tag> 0 "1" <prior> gpt-6-astra codex`. The task is bimanual
(`--side bimanual`).
