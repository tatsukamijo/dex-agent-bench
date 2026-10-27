# Task 3: can pick-up on the DexJoCo Panda rig (`DEXICL_TASK=pick`)

The microwave scene (`docs/MICROWAVE.md`: DexJoCo-X `benchmark7_v3_bimanual_microwave_cook_sharpa_wave`, two Franka Panda
arms with Sharpa Wave hands on a table) with the microwave and the hot dog removed and one upright can added. Same task
frame, executor, approver, cameras, observation text and 56-dim action space as the microwave task; the scene XML is
derived at import time by `dexicl/pick_env.py:pick_xml()` and cached as `data/dexjoco/pick_sharpa.xml` (unused microwave
assets are pruned).

## Task

"Pick up the red can from the table with your {side} hand and hold it at least 10 cm above the table top. Use your
{side} arm and hand only; keep the other arm where it is."

* Object: an upright red can with a white stripe (radius 2.6 cm, height 10 cm, 100 g; the xArm7 can-task cylinder).
* Layout per seed (`pick_env.sample_layout`): table height dh ~ U(0, 0.05) as in the microwave task; can at
  x ~ U(0.62, 0.78), y ~ U(-0.08, 0.08) in the task frame (middle of the table, between the arms), random yaw.
  Seeds: odd = right hand, even = left hand (same convention as the can task).
* Success (`PickEnv.success`): at the end of the trial (after the 1 s settle) the can's lowest point is >= 10 cm above the
  table top (`clearance`) and the can touches the assigned hand (`held`). Metrics also report `max_clearance` over the
  trial and `upright`.
* Budget: 35 LLM calls (`tasks.py`).

## Scripted experts (`dexicl/pick_scripted.py`, `python -m dexicl.pick_check`)

`side`: turn the palm to face forward with the thumb up (right: yaw=-pi/2, roll=-pi/2; left: +pi/2, +pi/2), approach from
behind at mid height, seat the can against the palm, wrap the fingers (can-task CLOSED posture), lift.
`top`: palm down onto the can's top with the knuckles just past its far edge, curl fingers and thumb, lift.
Long motions are split into <= 0.24 m / 0.95 rad calls. `pick_check` records front + wrist camera videos per seed.

## Hand priors

With `run_trial --prior-port`, the agent also gets the past-experience tools (VITRA-1M, see `/scratch/tk3817/vitra`). By default
(`DEXICL_EXPERIENCE_TOOLS=video`) that is one tool, `retrieve_past_experience(instruction)`, which returns the best-matching
clips as raw video frames (8 frames per clip, no hand-pose overlay) and nothing else. Its only argument is the sentence to
search for: the search is never filtered by hand and always returns `DEXICL_EXPERIENCE_K` clips (default 4), so the agent
cannot narrow what it sees; the caption of each clip states which hand the person used and the prompt asks the agent to choose
its arm from the clips. The JPEGs the agent received are kept in the trial directory as `exp_<id>_<episode>.jpg` and shown in
the viewer. `DEXICL_EXPERIENCE_TOOLS=legacy` restores `retrieve_hand_prior`
/ `inspect_experience` / `replay_fingers` / `replay_hand` (fingertip numbers and replay, the interface of the runs up to
2026-10-21). On Torch the trials run through `slurm/prior_trials.sbatch pick <tag> <k> "<seeds>" [prior]`.
