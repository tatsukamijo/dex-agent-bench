# Robot and experience API

Everything you can do goes through two Python modules in `/workspace/client` (on `PYTHONPATH`; use `python3`, numpy
and pillow are available). There is no other way to reach the robot or the database. Write whatever code you like in
`/workspace`: controllers, servo loops, helpers, analysis of the experience database. Your files persist across episodes.
The robot's kinematic descriptions are in `/workspace/robot_model` (Sharpa Wave hand URDF, Franka Panda MJCF) if you
want your own kinematics; the optional helpers below use the same models.

## robot.Robot

```python
from robot import Robot
r = Robot()
spec = r.spec()
```
`spec()`: task, instruction, `control_dt` (0.05 s), `cameras`, `arm_joints` / `hand_joints` (names, per side),
`joint_limits` (per `left_arm`, `right_arm`, `left_hand`, `right_hand`), `max_joint_vel` (rad/s), the grasp-site offset in
the hand frame, and the budgets.

```python
obs = r.observe()                 # free
obs.state                         # dict, per side: <side>_arm_q (7), <side>_arm_qd, <side>_arm_torque, <side>_hand_q (22),
                                  #   <side>_fingertip_force_N (per finger), <side>_fingertips_m (5 x 3, wrist frame),
                                  #   <side>_grasp_site [x, y, z, yaw, pitch, roll] in the task frame; plus sim_time, episode
obs.text                          # the same as text
obs.images["right_cam"]           # RGB uint8 arrays; also "left_cam", "front_cam"; obs.composite tiles the three
obs.save("step12")                # writes step12_<camera>.png and step12_composite.png; open them to look
```

```python
r.command({"right_arm": q7, "right_hand": q22}, duration=0.5, note="...")
```
Absolute joint position targets (rad) for any subset of `left_arm` (7), `right_arm` (7), `left_hand` (22),
`right_hand` (22), reached by linear interpolation over `duration` seconds (rounded to 0.05 s ticks). Joints not listed
hold their current target. Safety: targets are clamped to the joint limits, and the motion is limited to
`max_joint_vel`; `obs.report` tells you when that happened. This is the only motion primitive; a 10 Hz servo loop is
`command(..., duration=0.1)` in a loop with `observe()` in between. `note`: what you see and why you move, for the human
watching the replay (also `r.note(text)` any time, free).

Optional kinematics helpers (do not use any budget):
```python
r.ik("right", pos=[0.70, 0.0, 0.15], rpy=[0, 0, 0])   # -> {'arm_q': 7 angles, 'position_error_m': ...}
r.fk("right", q7)                                     # -> [x, y, z, yaw, pitch, roll] of the grasp site
r.tips_to_joints("right", tips5x3)                    # -> {'hand_q': 22 angles, 'fingertips_m': achieved 5 x 3}
r.joints_to_tips("right", q22)                        # -> fingertips 5 x 3
```
The grasp site is a point 5 cm in front of the palm and 6 cm along the fingers from the wrist (hand frame
(0.05, 0, 0.06)); `pos` is in the task frame, `rpy` relative to the start orientation (see the embodiment notes).

```python
r.done(summary, hindsight)        # ends the episode: scored, then the next episode's first observation is returned
r.give_up(reason, hindsight)
r.budget()                        # sim time used / per episode, queries used / per episode, episode, n_episodes
```
When the episode's simulated-time budget is used up the episode ends by itself and the next one starts.

## experience.Experience

```python
from experience import Experience
ex = Experience(r)
hits = ex.search("Pick up the can from the table.", hand="right", k=5)
```
Each hit: `id` (P1, P2, ...), `text`, `hand`, `duration_s`, `n_frames`, `tip_aperture_cm` (thumb-index gap at
start / middle / end), `tips_keyframes` (3 x 5 x 3: fingertips at start / middle / end, already mapped to this robot
hand, same frame as `obs.state['<side>_fingertips_m']`).

```python
traj = ex.trajectory("P1")   # {'dt', 'tips' (T,5,3), 'gap_cm' (T,), 'hand_q' (T,22), 'wrist_dR' (T,3,3), 'wrist_dt' (T,3)}:
                             #   the clip's finger motion (fingertips, and the 22 joint angles that realise it) and the human
                             #   wrist's motion relative to the clip start, in the hand frame (+x out of the palm, +y thumb side,
                             #   +z along the fingers): hand pose T(t) = T0 @ [wrist_dR[t] | wrist_dt[t]]; combine with
                             #   r.fk / r.ik to move the arm along it, stream hand_q with r.command for the fingers
path = ex.frames("P1")       # saves six frames of the clip's egocentric video to an image file; open it to look
more = ex.neighbors("P1")    # the clips recorded just before / after P1 in the same video (what the person did next)
```
Each of these four calls uses one of the episode's experience queries.
