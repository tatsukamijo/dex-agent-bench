---
name: hand-control
description: Shape, close and open the 22-joint five-fingered hands with action rows - joint roles, grasp postures, squeezing past contact, holding and releasing - and verify grasps from images. Use before any grasp, press or release.
---

# Hand control: five-fingered hand

Each hand has a thumb, an index, a middle, a ring and a little finger (`pinky`); 0 on
every joint is the open, flat hand, and the names and positive directions are the same
on both hands. `{{ robot.status }}` lists the joints in row order with their limits.

- **Thumb (5 joints):** `thumb_CMC_FE` swings the thumb across in front of the palm
  (opposition), `thumb_CMC_AA` and `thumb_MCP_AA` move it sideways, `thumb_MCP_FE`
  and `thumb_IP` bend it.
- **Index, middle, ring (4 joints each):** `_MCP_FE` bends the finger towards the
  palm at the knuckle, `_MCP_AA` spreads it sideways, `_PIP` and `_DIP` bend its two
  outer joints.
- **Little finger (5 joints):** `pinky_CMC` cups the palm, then as the other fingers.

Before relying on a posture, move one joint at a time on the empty hand and watch
the wrist image to see what it does. See
[robot-interface](../robot-interface/SKILL.md) for where these sit in a row.

## Postures

- **Open:** all joints 0. Approach with the hand open and the thumb out of the way.
- **Power grasp:** wrap the fingers (knuckle and outer joints together) and bring
  the thumb across (`thumb_CMC_FE` up, `thumb_MCP_FE` and `thumb_IP` bent) so the
  object sits against the palm.
- **Precision grasp:** oppose the thumb tip and one or two fingertips (index, or
  index and middle) with the other fingers curled away; good for thin or small parts
  and for pressing with one fingertip.
- **Pointing/pressing:** extend one finger (flexion near 0) and curl the others;
  move the tool point so that fingertip makes the contact.

## Closing and squeezing

Joints are position servos with small torque limits: a finger stopped by an object
pushes with a force that grows with the gap between its target and its measured
angle, up to the limit. To hold an object, command flexion clearly beyond the
contact angle (for example 0.2-0.4 rad past where the fingers stopped), and keep
that target on every following row while the object is held. Copying the measured
hand joints into later rows releases the squeeze.

- Close over several steps (10-30 rows), then hold a few steps before lifting.
- Lift slowly at first and look: an object that slides in the fingers needs a
  different posture or more squeeze, not a faster lift.
- Keep the tool-point target moving smoothly while a grasped object is carried;
  large jumps whip the hand.
- The fingers, the thumb and the palm collide with each other: a finger that stops
  short on the empty hand may be blocked by another finger.

## Releasing and contact

- Release by opening the fingers over a few rows with the tool point held still,
  then retreat upward.
- Verify every grasp and release from images (wrist and overview), not from the
  commanded joints: the measured joints show where the fingers stopped, not whether
  the object is held.
- Joints that do not reach their target while the hand is empty usually mean the
  fingers are touching something; observe before pushing further.
