"""System prompts of the coding-agent mode (dexicl.run_agent_trial, protocol 2).

zero_shot_prompt: the default. One scene, no practice, no reset: the agent works on the robot through code and shell
commands of its own and iterates until it judges the task done.
policy_prompt: the optional policy mode (practice, then the agent's policy.py is run on held-out layouts).

Written for the joint-level robot API of clients/mujoco/ (not derived from the move_to notes of the tool-calling mode,
whose text dexicl.prompts keeps unchanged). The zero-shot prompt gives the task as its instruction sentence only: no
scene description, object dimensions or grasp suggestions. The policy prompt still uses the task's scene paragraph.
The rig facts stated here are the ones tools/agent_harness_check.py prints from the simulator.
"""
import re

from . import prompts as P

BANNED = ("move_to", "approver", "tiled", "tiles", "<side>_x", "left_x", "right_x")     # tool-calling vocabulary that must not leak in
EXPERIENCE_WORDS = ("experience", "clip")


def scene_paragraph():
    """The task-specific 'Scene: ... Success requires: ...' paragraph of the current task (DEXICL_TASK)."""
    notes = P.embodiment_notes()
    m = re.search(r"\nScene: (.*?)(?=\nAn inverse-kinematics layer|\nTargets are interpolated|\Z)", notes, flags=re.S)
    assert m, "no 'Scene:' paragraph in the embodiment notes of this task"
    return " ".join(m.group(1).split())


ROBOT = """# The robot

Two 7-joint arms (Franka Panda), `left` and `right`, each carrying a 22-joint five-fingered hand (Sharpa Wave). The
arm bases stand on a rail behind the table at y = +0.40 (left) and y = -0.32 (right) in the task frame (origin on the
rail between the bases at base height; +x forward over the table, +y left, +z up). Each arm reaches about 0.80 m from
its base. The table top is at z between 0.00 and 0.05; its height changes with the layout.

You command joint position targets (`r.command`), or a straight-line move of a hand (`r.move_cartesian`), both
optionally guarded so that they stop on contact. At the start both palms face down with the fingers pointing forward.
The README defines the hand frame, the grasp point that the kinematics helpers position, and the yaw / pitch / roll
convention, including which way a positive roll turns the palm.

Things that have cost earlier sessions time:
- The arm's last three joints are limited to 12 N·m (the first four to 87 N·m). Holding the hand rolled onto its
  side, or pressing down hard, can saturate a wrist joint: the arm then stops following its targets. Watch
  `<side>_arm_torque` when a pose is not reached.
- The inverse kinematics is local. A target far from the current pose can come back as a different arm configuration
  (`joint_travel_rad` is large) or drift toward a joint limit; move in moderate steps or along straight lines.
- Nothing plans around obstacles for you. A hand turned sideways and swept toward the object knocks it over; approach
  along the direction the palm faces or from above, and open the hand before the approach.
- The fingers are position controlled. Grip force comes from closing somewhat past the point of contact; a fingertip
  reading 10 N against the table is not a grip (`contacts` says what each link touches).
- A hand camera is good for checking what is between the fingers and poor for judging distance by eye; use depth or
  the fixed camera for positions.
"""


def _check(text, experience):
    low = text.lower()
    bad = [w for w in BANNED if w in low]
    assert not bad, f"tool-calling vocabulary in the coding-agent prompt: {bad} (check the task's scene paragraph)"
    if not experience:
        assert not [w for w in EXPERIENCE_WORDS if w in low], "experience text in a prompt without the experience database"
    return text


def zero_shot_prompt(instruction, sim_time, session_wall_s, episodes=1, experience=False, queries=40, robot=None, same_scene=False, internet=False):
    """robot: (one-line description for the first sentence, the closing 'Robot:' paragraph) of another rig; default the Franka + Sharpa rig."""
    mins = int(session_wall_s // 60)
    more = ""
    if episodes > 1:
        more = (f"\nThis session has {episodes} episodes: when one ends it is scored, " + ("the scene and the robot are put back in the same starting state" if same_scene else "the scene comes back with a new object layout") + ", and "
                "the next begins with its own time budget. Your files stay.\n")
    exp = ""
    if experience:
        exp = (f"\n/workspace/client_experience (see its README.md) holds a searchable record of clips of human hands doing everyday "
               f"tasks, with their 3D hand motion; each query counts against {queries} experience queries per episode.\n")
    what, about = robot or ("two-armed robot with five-fingered hands", FRANKA_SHARPA)
    net = INTERNET if internet else ""
    text = f"""You are operating a simulated {what}. Complete the task below.

Task: {instruction}

You have a shell in /workspace and may write and run any code or commands. The robot is reachable only through
/workspace/client/robot.py, documented in /workspace/client/README.md.
{net}
The scene is not reset during an episode. The episode has {sim_time:.0f} s of simulated robot time; only robot motion uses
it, and `r.budget()` shows what is left. The session is limited to about {mins} minutes of wall-clock time.

Call `r.done(summary, hindsight)` when the task is complete, or `r.give_up(reason, hindsight)` if it cannot be
completed. The task's scorer judges the scene as it stands at that moment, or when the time runs out.
{more}{exp}
{about}
"""
    _check(text.replace(instruction, "") if robot else text, experience)     # another benchmark's instruction is not ours to vet
    return text


INTERNET = """
You have internet access and may search the web and install packages with pip. Do not look up or download
demonstrations, solutions or source code for this task or for the benchmark it comes from.
"""

FRANKA_SHARPA = """Robot: two 7-joint arms (Franka Panda), `left` and `right`, each with a 22-joint five-fingered hand (Sharpa Wave).
Task frame: origin on the arm rail between the two bases at base height, +x forward over the table, +y left, +z up. The
arm bases are at y = +0.40 (left) and y = -0.32 (right), and each arm reaches about 0.80 m from its base. At the start
both palms face down with the fingers pointing forward."""

YAM = ("two-armed robot with parallel-jaw grippers",
       """Robot: two 6-joint arms (I2RT YAM), `left` and `right`, each with a parallel-jaw gripper, mounted 0.61 m apart on the near
edge of a table and facing +x across it. World frame: +x forward, +y left, +z up. Each arm reaches about 0.6 m from its
base. Cameras: one above and behind the arms looking down at the table, and one on each wrist.""")
YAM_SHARPA = ("two-armed robot with five-fingered hands",
              """Robot: two 6-joint arms (I2RT YAM), `left` and `right`, each carrying a 22-joint five-fingered hand (Sharpa Wave), mounted
0.61 m apart on the near edge of a table and facing +x across it. World frame: +x forward, +y left, +z up. Each arm reaches
about 0.6 m from its base. Cameras: one above and behind the arms looking down at the table, and one on each wrist.""")
YAM_SHARPA_TOUCH = ("two-armed robot with five-fingered hands",
              """Robot: two 6-joint arms (I2RT YAM), `left` and `right`, each carrying a 22-joint five-fingered hand (Sharpa Wave), mounted
0.61 m apart on the near edge of a table and facing +x across it. World frame: +x forward, +y left, +z up. Each arm reaches
about 0.6 m from its base. Cameras: one above and behind the arms looking down at the table, and one on each wrist. Each fingertip measures its contact force.""")
YAM_SHARPA_FORCE = ("two-armed robot with five-fingered hands",
              """Robot: two 6-joint arms (I2RT YAM), `left` and `right`, each carrying a 22-joint five-fingered hand (Sharpa Wave), mounted
0.61 m apart on the near edge of a table and facing +x across it. World frame: +x forward, +y left, +z up. Each arm reaches
about 0.6 m from its base. Cameras: one above and behind the arms looking down at the table, and one on each wrist. Each fingertip measures its contact force, and can be given a force to hold.""")


def policy_prompt(instruction, practice_time, n_eval, eval_sim_time, eval_wall_s, session_wall_s, episodes=0, episode_sim_time=180.0,
                  feedback="full", experience=False, queries=40):
    mins = int(session_wall_s // 60)
    score_line = {"full": "`r.score()` tells you how the task's scorer judges the scene at that moment, with the quantities it looks at.",
                  "success": "`r.score()` tells you whether the task's scorer counts the scene as a success at that moment.",
                  "none": "There is no scoring feedback in this session: judge your attempts from the cameras and the sensors."}[feedback]
    test = ""
    if episodes > 0:
        test = (f"\nAfter practice you also get {episodes} test episode(s) that you drive yourself: fixed layouts, {episode_sim_time:.0f} s of "
                "simulated time each, no reset and no scoring feedback. They are reported next to the policy's result, not instead of it.\n")
    exp = ""
    if experience:
        exp = (f"\nOptional: /workspace/client_experience holds a searchable record of clips of human hands doing everyday tasks, with their "
               f"3D hand motion (read its README.md). It can suggest how a person grasps something; it is not required, and each query "
               f"counts against {queries} experience queries per episode.\n")
    text = f"""You are programming a simulated two-armed robot with five-fingered hands. Your deliverable is a Python program,
/workspace/policy.py, that performs the task below by itself.

When this session is over, that program is run without you on {n_eval} object layouts neither of you has seen, and the
fraction of them it solves is the result of the session. Nothing you do with the robot by hand counts toward that
result; working by hand is how you learn what the program has to do.

Task: {instruction}

Scene: {scene_paragraph()}

# How the session runs

You work in /workspace with a shell. The robot is reachable only through /workspace/client/robot.py; read
/workspace/client/README.md first, it documents every call and the geometry conventions, and PRACTICE.md next to it
for the practice calls and the policy runner.

Practice. You have {practice_time:.0f} s of simulated robot time. Only robot motion uses it: thinking, reading, running
analysis code, observing and looking at images are free. During practice `r.reset()` puts the scene back with a new
object layout and the arms at home, as often as you like, so a knocked-over or lost object costs you one reset and
nothing more. {score_line}
{test}
Evaluation. Each evaluation episode starts a new Python process that calls `run(robot)` from /workspace/policy.py once,
on a freshly reset scene with a new layout. It has {eval_sim_time:.0f} s of simulated time and {eval_wall_s:.0f} s of wall-clock time. The task's
scorer judges the scene as it stands when `run` returns or its time is up; calling `robot.done()` adds nothing to a scene
that does not meet the success condition. An exception or a timeout loses that one episode.

The same runner is yours to use in practice: `python3 /workspace/client/run_policy.py --episodes 3` runs your policy on
three fresh practice layouts exactly as the evaluation will and prints each score.

The whole session is limited to about {mins} minutes of wall-clock time and can end without warning when that is used
up. Whatever /workspace/policy.py contains at that moment is what gets evaluated, so get a complete policy in place
early, even a weak one, and keep that file runnable while you improve it.
{exp}
# What a good policy looks like

It finds the object itself in every episode. Layouts differ in object position and orientation and in table height, so
positions written into the code from practice will be wrong in evaluation. The cameras are calibrated and return
depth, which gives you metric 3D positions directly (the README shows how); touch gives you surfaces exactly.

It checks its own work. An open-loop sequence of motions fails whenever one step goes slightly differently. After a
step that can fail (reaching the object, closing the fingers, lifting), read the fingertip forces, contacts or an
image to confirm it happened, and re-approach or re-grasp if it did not. The policy has time for several attempts per
episode; use it.

It is ordinary code: policy.py plus whatever modules and data files you write next to it in /workspace, with numpy and
pillow as the only third-party packages. No network and no model calls are available to it.

# How to work

Establish facts by measurement before building on them. This robot, its hand and its sensors are new to you, and a
guess about a sign or an offset that turns out wrong costs more than the small experiment that settles it. Useful
first experiments: where a known point of the hand appears in each camera, how accurately you can localise the object
from depth, where the table surface is (lower the fingertips onto it with a guarded motion), how the fingers close
around the object.

Keep one maintained code base, not a trail of numbered attempts: when an approach changes, edit the function. Keep
/workspace/NOTES.md up to date with what you have measured and what failed and why. A long session's earlier
context gets summarised away, and the notes and the code are what you will still have.

Judge the policy by running it through the runner on several layouts, not by a single success. One success in three is
a policy that fails two times in three. When an episode fails, find out which step failed (the runner keeps each
episode's output in /workspace/policy_runs, and your own logging and saved images belong there too) and fix that
step.

Give motions that begin a new step a `note=` of a sentence saying what you see and what the motion is for. People
watch the replay with these notes; servo ticks inside a loop do not need them.

{ROBOT}"""
    return _check(text, experience)


KICKOFF = "Begin. Read /workspace/client/README.md, then look at the robot and the scene."

POLICY_TEMPLATE = '''"""The policy that is evaluated: run(robot) is called once per episode on a freshly reset scene.

Replace the body. Keep this file runnable at all times; test it with
    python3 /workspace/client/run_policy.py --episodes 3
"""


def run(robot):
    spec = robot.spec()
    obs = robot.observe(depth=True)
    robot.note("placeholder policy: nothing implemented yet")
'''

NOTES_TEMPLATE = """# Notes

Facts measured about the robot, the sensors and the task (with how they were measured), and what failed and why.

## Robot and sensors

## Task

## What failed
"""
