# Results: in-context learning of bimanual Sharpa Wave pick-and-place with Claude Fable 5.1

Policy: `claude-fable-5-1` (effort medium) via headless Claude Code, 35-call budget, all 56 action dims per call. 
Test seeds 1-10 (odd: right hand, even: left hand), same seeds for every k. See `docs/PROTOCOL.md`.

## Success rate vs number of in-context demonstrations

| k demos | VLM success | nearest-demo replay | mean calls (VLM) | median wall s | mean output tokens |
|---|---|---|---|---|---|
| 0 | 5/10 (50%) | n/a | 13.2 | 231 | 23951 |
| 1 | 7/10 (70%) | 40% | 11.6 | 130 | 20647 |
| 3 | 10/10 (100%) | 60% | 10.7 | 129 | 11761 |
| 5 | 10/10 (100%) | 90% | 10.2 | 121 | 10921 |
| scripted expert | 100% | | 10 | | |

k=0 has no replay baseline (there is no demo to copy); 0-shot is the control. The replay baseline replays the action sequence of the same-hand demo whose initial can position is closest to the trial's.
Replay cross-check: all 40 trials were re-simulated from their logged actions; 39/40 reproduce the final can position within 1 cm and all 40 reproduce the verdict (the one divergence is a 0-shot trial in which the can was knocked over and rolled off the table, which is chaotic over 28 calls).

## Per-trial outcomes

| k | seed | hand | result | end reason | calls | final dist to pad (m) | upright | released |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | right | fail | give_up | 9 | 0.539 | False |  |
| 0 | 2 | left | fail | give_up | 14 | 0.479 | False |  |
| 0 | 3 | right | fail | give_up | 28 | 0.651 | False |  |
| 0 | 4 | left | success | done | 10 | 0.027 | True |  |
| 0 | 5 | right | fail | give_up | 11 | 0.399 | False |  |
| 0 | 6 | left | success | done | 10 | 0.029 | True |  |
| 0 | 7 | right | success | done | 16 | 0.039 | True |  |
| 0 | 8 | left | fail | give_up | 10 | 0.610 | False |  |
| 0 | 9 | right | success | done | 13 | 0.020 | True |  |
| 0 | 10 | left | success | done | 11 | 0.015 | True |  |
| 1 | 1 | right | success | done | 12 | 0.015 | True |  |
| 1 | 2 | left | success | done | 9 | 0.015 | True |  |
| 1 | 3 | right | success | done | 10 | 0.020 | True |  |
| 1 | 4 | left | success | done | 10 | 0.015 | True |  |
| 1 | 5 | right | success | done | 10 | 0.025 | True |  |
| 1 | 6 | left | success | done | 10 | 0.015 | True |  |
| 1 | 7 | right | fail | give_up | 18 | 0.382 | False |  |
| 1 | 8 | left | fail | done | 11 | 0.079 | True |  |
| 1 | 9 | right | fail | give_up | 15 | 0.307 | False |  |
| 1 | 10 | left | success | done | 11 | 0.024 | True |  |
| 3 | 1 | right | success | done | 14 | 0.027 | True |  |
| 3 | 2 | left | success | done | 10 | 0.019 | True |  |
| 3 | 3 | right | success | done | 10 | 0.038 | True |  |
| 3 | 4 | left | success | done | 10 | 0.011 | True |  |
| 3 | 5 | right | success | done | 10 | 0.028 | True |  |
| 3 | 6 | left | success | done | 11 | 0.020 | True |  |
| 3 | 7 | right | success | done | 11 | 0.030 | True |  |
| 3 | 8 | left | success | done | 11 | 0.026 | True |  |
| 3 | 9 | right | success | done | 10 | 0.013 | True |  |
| 3 | 10 | left | success | done | 10 | 0.041 | True |  |
| 5 | 1 | right | success | done | 10 | 0.019 | True |  |
| 5 | 2 | left | success | done | 10 | 0.023 | True |  |
| 5 | 3 | right | success | done | 11 | 0.017 | True |  |
| 5 | 4 | left | success | done | 10 | 0.011 | True |  |
| 5 | 5 | right | success | done | 11 | 0.031 | True |  |
| 5 | 6 | left | success | done | 10 | 0.035 | True |  |
| 5 | 7 | right | success | done | 10 | 0.008 | True |  |
| 5 | 8 | left | success | done | 10 | 0.030 | True |  |
| 5 | 9 | right | success | done | 10 | 0.030 | True |  |
| 5 | 10 | left | success | done | 10 | 0.037 | True |  |

## Failure modes (from step logs)

- k=0 seed 1 (right): reason=give_up, rejected calls=0, can lifted at some point=False, final: dist=0.539 upright=False released=. give_up: The red can was knocked off the table's right edge by the extended open fingers during my repositioning moves and is now on the floor, outside the reachable workspace (z >= 0, |y| <= 0.35). It is no longer visible in any camera, so it cannot be picked up or placed on the blue pad.
- k=0 seed 2 (left): reason=give_up, rejected calls=0, can lifted at some point=False, final: dist=0.479 upright=False released=. give_up: The red can was knocked over during the first approach, then rolled progressively forward on the table with each subsequent approach until it left the left arm's reachable workspace (x > 0.75 m) and finally rolled off the far edge of the table, where it is no longer visible in any camera. With the r
- k=0 seed 3 (right): reason=give_up, rejected calls=0, can lifted at some point=False, final: dist=0.651 upright=False released=. give_up: The closing fingers flicked the can away: it now lies on its side at the table centre, roughly 0.67 m forward and 0.30 m left of the right arm's base — at or beyond the right arm's reach — and with the wrist pitch limited to ±0.6 rad there is no way to upright a lying can there. Only 5 LLM calls rem
- k=0 seed 5 (right): reason=give_up, rejected calls=0, can lifted at some point=True, final: dist=0.399 upright=False released=. give_up: The can was grasped and carried to the blue pad, but on release it tipped over and began rolling forward across the table. It is now ~0.79 m from the right base (beyond the arm's ~0.70 m reach) and still rolling away, and the task restricts me to the right arm only, so the goal can no longer be achi
- k=0 seed 8 (left): reason=give_up, rejected calls=0, can lifted at some point=False, final: dist=0.610 upright=False released=. give_up: The red can was knocked over during the first grasp attempt (the thumb struck it while closing), and once on its side it rolled steadily forward on its own, beyond the arm's reach (x > 0.75) and then off the far table edge — it is no longer visible in the overhead view. The last reach toward the x l
- k=1 seed 7 (right): reason=give_up, rejected calls=0, can lifted at some point=True, final: dist=0.382 upright=False released=. give_up: The red can tipped over when released on the pad, and my two attempts to re-grasp the lying can pushed it instead: a lying can rolls freely on this table, and it has now rolled to x≈0.78–0.80 in the right arm's frame, beyond both the right_x bound (0.75) and the arm's practical reach (~0.70 m to the
- k=1 seed 8 (left): reason=done, rejected calls=0, can lifted at some point=True, final: dist=0.079 upright=True released=. 
- k=1 seed 9 (right): reason=give_up, rejected calls=0, can lifted at some point=False, final: dist=0.307 upright=False released=. give_up: The initial grasp squeezed the can out of the hand and knocked it over; it then rolled on its side steadily leftward across the table and is now beyond the right arm's lateral workspace limit (y≈0.36 > 0.35) and still moving. Re-orienting a lying can also requires a ~90° yawed side grasp at table he

## Token use

Total over 40 trials: cache-read 27.2M, output 673k tokens.
