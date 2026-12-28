# Pose and action records: YAM arms + five-fingered hands

{% if formal_episode %}
How [experience memory](../../experience-memory/SKILL.md) records a motion of this robot
for reuse.
{% else %}
How [experience memory](../../experience-memory/SKILL.md) records a motion of this robot
for reuse. These fields fill the robot-specific part of an example in
[its format](../../experience-memory/references/format.md).
{% endif %}

## Encode poses

- Record the executed rows separately from the reusable pose recipe. Tool-point targets
  are world-frame positions with rotation vectors (actions) or `[w, x, y, z]`
  quaternions (state); say which, and which arm.
- Store targets relative to a visible anchor or the measured tool pose, together
  with how to find the anchor again; object placement changes between layouts, so
  absolute coordinates do not transfer.
- Record a hand posture as the 22 joint targets with what each finger does (which
  fingers close, how far past contact), in the hand's own joint order.
- Do not hand-edit quaternion or rotation-vector components; keep measured or
  computed values.

## Example fields

```json
{
  "action_kind": "rows | hold",
  "executed_action": {
    "tool": "yam_step",
    "representation": "yam_action_rows_20hz",
    "rows": "transition.steps[*].executed_action"
  },
  "pose_recipe": {
    "representation": "relative_world",
    "arm": "left | right",
    "anchor": "<visible point or measured tool pose>",
    "frame": "world",
    "position_offset_m": [0.0, 0.0, 0.05],
    "tool_rotation_vector_rad": [0.0, 0.0, 0.0]
  },
  "hand_recipe": {
    "joint_targets_rad": "<22 values in the hand's joint order>",
    "fingers": "<which fingers close and how far past contact>"
  },
  "point_reacquisition": {
{% if camera_geometry %}
    "tool": "yam_pixel_to_position",
{% else %}
    "method": "RGB visual alignment with measured tool poses",
{% endif %}
    "visible_feature": "<feature description>",
    "preferred_views": {{ robot.cameras | list | tojson }},
    "offset_m": [0.0, 0.0, 0.05]
  }
}
```

Record executed rows as `yam_action_rows_20hz`: the rows from
`transition.steps[*].executed_action` (a held step reports the row it held), each
paired with the observation it was sent from, step `step_id - 1`. Replaying rows only
reproduces an effect from a matching measured state and layout.
