# Tasks of the coding-agent mode

One folder per task with a `task.json`, after the layout of robocurve/benchmark-tasks:

* `instruction`: the one thing the agent is told about the task. It says what has to be achieved and nothing about the
  scene, the objects' dimensions or how to do it. `{side}` is replaced by the hand the trial assigns (`--side`).
* `title`, `scoring`, `run_limit`, `env`: for people. The scorer itself is the environment's `success()`.

`dexicl/task_spec.py` reads these; `run_agent_trial` puts the instruction in the prompt and hands it to the robot server
(`DEXICL_INSTRUCTION`), so `spec()` and the observation text carry the same sentence. The tool-calling mode
(`run_trial.py`) still uses the instruction strings in the environment modules.
