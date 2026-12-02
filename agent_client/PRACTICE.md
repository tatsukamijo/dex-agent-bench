# Practice phase and policy runner (policy mode only)

## Phases and scoring

```python
r.budget()        # phase, sim_time_left, practice_sim_time_used, ...
r.score()         # practice only: the task scorer's judgement of the scene right now ({'success': ..., ...})
r.reset()         # practice only: new layout, arms home; returns the first observation; obs.feedback scores the attempt that ended
r.reset(same=True)                      # practice only: the same layout again
r.done(summary, hindsight) / r.give_up(reason, hindsight)   # end the attempt; it is scored as the scene stands
```
In the practice phase `done` and `give_up` behave like `reset`. Practice ends when its simulated time is used up or
when you call `r.start_test()`.

## Running a policy the way the evaluator does

```bash
python3 /workspace/client/run_policy.py --episodes 3          # practice phase: 3 fresh layouts, prints each score
```
A policy file defines `run(robot)`. The runner starts a new Python process per episode, calls `run` once with a
connected `Robot` on a freshly reset scene, and scores the scene when `run` returns. Output of each episode goes to
`/workspace/policy_runs/`.
