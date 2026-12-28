# Technical interface

On this platform the robot layout is YAM58 (58 values per row, defined
below) wherever the instructions above say RAW16 or 16 values, and an
action chunk is [16, 58].

## Demonstrations
Read all selected episodes with
pixel_policy.demonstrations.iter_episodes(demonstrations_path).
Each episode has an index, RGB observations and aligned robot
action targets. Preserve episode boundaries and record episode
counts and identifiers. RGB arrays are uint8 HWC, 180 x 320.

The recordings are aligned Zarr observations with stored
targets, at 20 Hz. Row t holds the RGB images and the measured
robot state before control step t+1 and the target that was
commanded in that step. These targets are logged
collection-time commands, not successor measured states.
The initial robot state aligns with the first image.
Interpret target provenance from the dataset.

## Runtime interface
A policy directory contains policy.py, a manifest and the
declared local fitted parameters.

def load_policy(bundle_dir): ...

class Policy:
    def reset(self): ...
    def predict(self, observation, horizon=16): ...
    def on_action_issued(self, action): ...
    # Optional JSON-safe diagnostic hook
    def get_debug_state(self): ...

Observation.rgb is the current RGB image.
Observation.robot_state is the current measured robot state.
On this platform the RGB observation comes from the head camera
(a fixed camera above the workspace) and the robot state is a
float32 YAM58 vector. The optional initial_state is a
first-decision bootstrap field aligned with the initial
observation. Named RGB camera views head, wrist_1 (left hand
camera) and wrist_2 (right hand camera) are present in both the
demonstration and runtime data; Observation.rgb_views holds the
views the manifest declares under "observation_cameras"
(default: head only). All views are uint8 HWC, 180 x 320.

The program itself maintains any task progress, historical
features and issued-command history. The environment does not
supply task progress or object state. Reset clears episode-
specific state.

## Action targets
Return exactly horizon finite floating-point rows, each with
58 values in the following order (29 per arm, left arm first):
[left x,y,z, left qw,qx,qy,qz, left hand joint 1..22,
 right x,y,z, right qw,qx,qy,qz, right hand joint 1..22]

Positions are absolute end-effector (tool point) coordinates in
meters. Orientations are unit quaternions in wxyz order. Each
arm carries a five-fingered hand with 22 joints; hand values are
absolute joint angle targets in radians, in this joint order:
thumb_CMC_FE, thumb_CMC_AA, thumb_MCP_FE, thumb_MCP_AA,
thumb_IP, index_MCP_FE, index_MCP_AA, index_PIP, index_DIP,
middle_MCP_FE, middle_MCP_AA, middle_PIP, middle_DIP,
ring_MCP_FE, ring_MCP_AA, ring_PIP, ring_DIP, pinky_CMC,
pinky_MCP_FE, pinky_MCP_AA, pinky_PIP, pinky_DIP.
The quaternions q and -q represent the same orientation. The
standard horizon is 16. The robot state has the same 58-value
layout with measured values.

The adapter executes the first 4 targets of a predicted chunk,
one per 20 Hz control step, and then asks for a new chunk.
on_action_issued is called only for a target actually issued.
A command accepted by the execution interface does not
establish that the robot reached that target. Use measured
robot state to assess attainment. Preserve the platform's
execution and observation cadence. An episode has at most
400 control steps. A terminal decision
(get_debug_state()["terminal"] true) issues no action.

## Policy artifacts and offline checks
Save the policy, reproducible fitting code, fitted parameters,
manifest, fitting report, data and source provenance, and an
implementation README. Declare the artifact hashes and use
local relative paths to load fitted parameters. Keep rollout
records separate from the demonstrations used to write the policy.

The manifest is manifest.json: "entrypoint" (default
"policy.py:load_policy"), "observation_cameras" (the views the
policy reads), and "artifacts", a map from each fitted file's
relative path to its SHA-256 hash, checked when the policy
loads. The layout, cadence and action bounds of this platform
are in task_config.json next to the demonstrations;
pcp_runtime.py (load_bundle, make_observation, check_actions)
is the runtime that will load and call the policy.

No offline validator is supplied. Check loading, reset, declared
observations, action shape and values, and issued-command
callbacks yourself on recorded observations with
pcp_runtime.py. Such checks do not simulate physical tracking
or establish rollout success. Environment evaluation uses the
completed policy through the native platform adapter, which
runs it under Python 3.12 with NumPy, SciPy, OpenCV (cv2) and
Pillow only: the policy must not import anything else at run
time (Zarr is available to you for fitting, not to the policy).
