---
name: object-localization
description: Locate objects from RGB images and measured tool-point poses, without depth, camera intrinsics or camera poses. Use to judge where objects are relative to the hand before reaching, grasping or pressing.
---

# Object localization: RGB only

Only RGB images and the measured state are supplied: no depth, camera intrinsics or
camera poses. One image gives a direction, not a metric position, so never turn image
pixels alone into coordinates. Do not seek simulator files or hidden camera or object
state.

The state's tool-point poses are a point 5 cm in front of each palm, not fingertip,
camera or object poses; the open fingertips are about 0.12 m beyond the tool point
and move with the finger joints.

## Find the target

- Use `{{ robot.overview_camera }}` for the overview: where the target is relative to the hands,
  the table edges and other objects.
- Learn how the image maps to the world: move an empty hand a small, known tool-point
  displacement at a safe height and see how a visible hand feature moves in a fresh
  image. Do not assume image axes equal world axes.
- The wrist cameras resolve much finer detail near the hands. Recheck after moving
  any camera.

## Align with measured motion

- Bring the empty hand near the target at a safe height, then compare the same
  visible hand feature with the target in fresh images and correct with small
  tool-point moves.
- Judge height and alignment from more than one view: a pixel overlap in one image
  does not prove contact or alignment (parallax). Confirm in another camera or
  after a small motion before contact.
- A learned image-to-motion mapping holds only near that height, orientation and
  camera; refit after large changes. Alignment motions consume episode steps; keep
  them few and small.
{% if not formal_episode %}
Record in memory what you aligned against, the views and motions used, and the
outcome, not coordinates.
{% endif %}
