"""The prompts a coding agent gets: the task's instruction sentence, the rules of the session and the robot, nothing else about the scene."""

INTERNET = """
You have internet access and may search the web and install packages with pip. Do not look up or download
demonstrations, solutions or source code for this task or for the benchmark it comes from.
"""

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

KICKOFF = "Begin. Read /workspace/client/README.md, then look at the robot and the scene."


def zero_shot_prompt(instruction, sim_time, session_wall_s, episodes=1, *, robot, same_scene=False, internet=False):
    """robot: (one-line description for the first sentence, the closing 'Robot:' paragraph) of the rig, such as YAM_SHARPA."""
    mins = int(session_wall_s // 60)
    more = ""
    if episodes > 1:
        more = (f"\nThis session has {episodes} episodes: when one ends it is scored, " + ("the scene and the robot are put back in the same starting state" if same_scene else "the scene comes back with a new object layout") + ", and "
                "the next begins with its own time budget. Your files stay.\n")
    what, about = robot
    net = INTERNET if internet else ""
    return f"""You are operating a simulated {what}. Complete the task below.

Task: {instruction}

You have a shell in /workspace and may write and run any code or commands. The robot is reachable only through
/workspace/client/robot.py, documented in /workspace/client/README.md.
{net}
The scene is not reset during an episode. The episode has {sim_time:.0f} s of simulated robot time; only robot motion uses
it, and `r.budget()` shows what is left. The session is limited to about {mins} minutes of wall-clock time.

Call `r.done(summary, hindsight)` when the task is complete, or `r.give_up(reason, hindsight)` if it cannot be
completed. The task's scorer judges the scene as it stands at that moment, or when the time runs out.
{more}
{about}
"""
