# Experience database (optional)

Only present when the trial was started with a prior server (`run_agent_trial --prior-port`). A record of short
egocentric clips of human hands doing everyday tasks, with their 3D hand motion, searchable by words.

```python
from experience import Experience
ex = Experience(r)                                   # r = robot.Robot()
hits = ex.search("Pick up the can from the table.", hand="right", k=5)
```
Each hit: `id` (P1, P2, ...), `text`, `hand`, `duration_s`, `n_frames`, `tip_aperture_cm` (thumb-index gap at
start / middle / end), `tips_keyframes` (3 x 5 x 3: fingertips at start / middle / end, already mapped to this robot
hand, same frame as `obs.state['<side>_fingertips_m']`).

```python
traj = ex.trajectory("P1")   # {'dt', 'tips' (T,5,3), 'gap_cm' (T,), 'hand_q' (T,22), 'wrist_dR' (T,3,3), 'wrist_dt' (T,3)}
path = ex.frames("P1")       # saves six frames of the clip's video to an image file; open it to look
more = ex.neighbors("P1")    # the clips recorded just before / after P1 in the same video
```
`wrist_dR` / `wrist_dt` are the human wrist's motion relative to the clip start in the hand frame: a hand pose T0
follows the human with T(t) = T0 @ [wrist_dR[t] | wrist_dt[t]]. Each of these four calls uses one of the episode's
experience queries (`r.budget()['queries_per_episode']`).
