# Results: microwave task (DexJoCo-X scene, human teleop demos) with Claude Fable 5.1

Task: *Put the hot dog in the microwave, close the door, and press the START button* (bimanual, Panda arms + Sharpa Wave hands,
scene and demos from DexJoCo-X; see `docs/MICROWAVE.md`). Policy: `claude-fable-5-1` (effort medium) via headless Claude Code,
50-call budget, all 56 action dims per call. Demos = human teleop episodes re-executed as 22-23 move_to calls. Test seeds 1-6
(new table heights and hot dog poses), same seeds for every k. Reduced design (k in {0, 3}, 6 seeds) because one k=3 trial
costs ~5x a can-task trial (138k-token initial prompt).

## Success and stage-wise progress vs number of in-context demonstrations

Stages from deterministic replay of each trial's logged actions (`dexicl/mw_stages.py`): door opened = door angle > 0.5 rad at
some point; lifted = hot dog raised > 5 cm; inside = hot dog inside the cavity at some point; START = button touched with the door
closed and the hot dog inside (the DexJoCo success rule).

| k demos | success | door opened | hot dog lifted | hot dog inside | START pressed | mean calls | mean cache-read tokens |
|---|---|---|---|---|---|---|---|
| 0 | 0/6 (0%) | 1/6 | 2/6 | 0/6 | 0/6 | 30.7 | 1.8M |
| 3 | 2/6 (33%) | 6/6 | 5/6 | 3/6 | 2/6 | 33.0 | 6.1M |
| nearest-demo replay (no VLM) | 2/6 (33%) | 6/6 | 3/6 | 3/6 | 2/6 | 22.4 | 0 |

Replay check: re-simulating the logged actions reproduces the verdict of all 12 trials.

Nearest-demo replay baseline (`dexicl/mw_baselines.py`): for each test seed, the chunked move_to sequence of the demo whose hot dog
position and table height are closest is replayed verbatim. It succeeds only when both the hot dog offset (<= 1.4 cm) and the table-height difference (<= 1.5 cm) are small: seed 1 -> scene_003 (fail, offset 30 mm), seed 2 -> scene_001 (success, offset 14 mm), seed 3 -> scene_000 (fail, offset 33 mm), seed 4 -> scene_004 (success, offset 10 mm), seed 5 -> scene_001 (fail, offset 73 mm), seed 6 -> scene_002 (fail, offset 3 mm but table 4.4 cm higher). The VLM at k=3 matches the replay rate (2/6) but on different seeds: it succeeded on seeds 1 and 6, where verbatim replay
fails (3 cm hot dog offset; 4.4 cm table-height difference), and failed on seeds 2 and 4, where replay succeeds (offsets <= 1.4 cm).
So the two VLM successes are adaptations, not copies, but the overall rate is not above copying at this sample size.

Statistics (Fisher exact, k=3 vs k=0, n=6 each): full success 2/6 vs 0/6 p=0.45 (not significant); door opened 6/6 vs 1/6 p=0.015;
hot dog lifted 5/6 vs 2/6 p=0.24; inside 3/6 vs 0/6 p=0.18. The supported finding is the door-opening stage, not full-task success.
Run-to-run variance at a fixed layout is large: the k=3 pilot on seed 1 (40-call budget) gave up at call 28 after four failed grasps,
while the sweep trial on the same seed (50 calls) succeeded in 24 calls.

## Per-trial outcomes

| k | seed | result | end reason | calls | max door opening (rad) | max hot dog lift (m) | inside | START | output tokens | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | fail | give_up | 33 | 0.00 | 0.01 | False | False | 86k | 1154 |
| 0 | 2 | fail | give_up | 33 | 0.99 | 0.03 | False | False | 90k | 1209 |
| 0 | 3 | fail | give_up | 25 | 0.34 | 0.12 | False | False | 58k | 755 |
| 0 | 4 | fail | give_up | 27 | 0.16 | 0.02 | False | False | 48k | 615 |
| 0 | 5 | fail | give_up | 32 | 0.21 | 0.00 | False | False | 69k | 989 |
| 0 | 6 | fail | give_up | 34 | 0.15 | 0.20 | False | False | 53k | 648 |
| 3 | 1 | success | done | 24 | 0.98 | 0.16 | True | True | 31k | 353 |
| 3 | 2 | fail | done | 45 | 0.98 | 0.15 | True | False | 76k | 926 |
| 3 | 3 | fail | give_up | 29 | 0.98 | 0.05 | False | False | 50k | 610 |
| 3 | 4 | fail | give_up | 29 | 1.23 | 0.10 | False | False | 59k | 743 |
| 3 | 5 | fail | give_up | 37 | 1.60 | 0.16 | False | False | 68k | 824 |
| 3 | 6 | success | done | 34 | 0.98 | 0.19 | True | True | 49k | 555 |

## What the demonstrations transfer, and what they do not

Caveat on demo diversity: the 50 DexJoCo episodes of this task share one start pose and one length and differ by 2-7 cm, so they
appear to be re-executions of a single human demonstration over seeded layouts (the hanoi task's manifest states this explicitly;
the microwave manifest does not). The three in-context demos are therefore one strategy under three layouts.

- **Door opening transfers from the demos.** With k=3 the door was opened in 6/6 trials, by call 6 in four of them (calls 14 and
  18 in the other two), by copying the demo's handle approach (roll the palm toward the handle, hook the fingers, pull along the
  arc). Zero-shot, 5/6 trials never found the handle gap: the model probed blindly (hooks, pinches, flat fingers), pressed on the
  door face or keypad, and the wrist cameras do not show the handle well; one zero-shot trial (seed 2) opened the door at call 27.
- **The hot dog grasp is the bottleneck.** The demo's grasp is a palm-down enclosure whose success depends on 1-3 cm of placement
  relative to the hot dog (and on the per-trial table height). The model reproduced the finger values but repeatedly pinned the hot
  dog with the thumb (75-156 N) while the fingers curled above it; it diagnosed this from fingertip forces and finger-joint readings
  and re-approached (1-4 attempts), succeeding in 5/6 k=3 trials at lifting the hot dog and in 3/6 at placing it inside.
- **Two k=3 failures were model-plus-executor.** The model commanded targets at or beyond the arm's reach; the differential IK then
  wound into a joint-limit branch (joints pinned at +-2.9 rad, torques saturated) and did not recover (seeds 3, 5; also k=0 seeds
  4-6). The can-task rig did not expose this. Future work: a global IK re-seed when tracking error grows.
- Other failure modes: hot dog knocked off the table (k=3 seed 4, k=0 seed 3); door re-opened while pushing it shut and the model
  declared done with the door half open (k=3 seed 2).
- Zero-shot the model still shows the intrinsic tactile re-grasp reasoning seen in the can task, but without a demo it has no
  strategy for the articulated door and runs out of budget probing for the handle.

## Token use

Total over 12 trials: cache-read 47.2M, output 737k tokens;
k=3 trials average 6.1M cache-read (138k-token initial prompt: 3 demos x 22-23 decisions of
dense numeric state text, 49 images), k=0 trials 1.8M. The sweep took the Max five-hour window from 14 % to 65 % and the
seven-day window from 27 % to 37 %. Videos of every trial: `runs/videos_microwave/`; transcripts: `runs/mw_main/index.html`.
