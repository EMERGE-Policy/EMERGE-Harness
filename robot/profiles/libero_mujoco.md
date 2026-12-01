# LIBERO MuJoCo Embodiment

Driver: `libero_mujoco`

## Configurable VLA Skills

This block is the authoritative semantic-to-bank mapping and local completion
configuration. The loaded server manifest determines which adapters exist.
Only routes whose `bank_skill` is loaded may be used. Keep the existing skill
guidance below; append new definitions here when adding experts. If a general
example below assumes a legacy shared adapter, this block takes precedence.
The `instruction` fields are grammar examples, not fixed object targets.
Unknown or visually uncertain states do not prove completion. Step-budget
exhaustion is not semantic success and does not itself authorize stopping.

```vla-skills
{
  "version": 1,
  "skills": {
    "pick": {
      "bank_skill": "pick",
      "purpose": "Grasp and lift the intended movable object.",
      "preconditions": "The target identity is established and an approach is feasible.",
      "instruction": "pick up the target object",
      "completion": "The named object is securely held between the gripper fingers, is no longer supported by its original surface, and has visible lift clearance. Contact, dragging, or an empty closed gripper does not count.",
      "recovery": "Check identity and holding evidence; follow the existing Pick recovery rules without unnecessary release."
    },
    "place": {
      "bank_skill": "place",
      "purpose": "Place the held target at the requested destination.",
      "preconditions": "The intended object is securely held and the destination is identified.",
      "instruction": "place the target object into the container",
      "completion": "The intended carried object has been released and is stably supported by, on, or inside the requested destination. Hovering or an outside drop does not count.",
      "recovery": "Check holding, target relation and visible progress; use the existing bounded stalled-Place recovery."
    },
    "turn": {
      "bank_skill": "turn",
      "purpose": "Rotate a control to the explicitly requested state.",
      "preconditions": "The task requires this state change and the correct control is identified.",
      "instruction": "turn on the stove",
      "completion": "The named control has visibly reached the requested state or rotation.",
      "recovery": "Inspect the control state and retry only the unfinished rotation."
    },
    "open": {
      "bank_skill": "open",
      "purpose": "Open the named articulated mechanism.",
      "preconditions": "Opening is required and the target mechanism is identified.",
      "instruction": "open the drawer",
      "completion": "The named articulated mechanism is visibly in the requested open state.",
      "recovery": "Inspect contact and progress; use the existing articulated-mechanism recovery guidance."
    },
    "close": {
      "bank_skill": "close",
      "purpose": "Close the named articulated mechanism.",
      "preconditions": "The contents are appropriately placed and closure is requested.",
      "instruction": "close the drawer",
      "completion": "The named articulated mechanism is visibly closed with no meaningful remaining opening.",
      "recovery": "Inspect obstruction and actual retreat; follow the existing Close recovery rules rather than reopening merely to inspect."
    },
    "push": {
      "bank_skill": "pick",
      "purpose": "Move an object along its support surface using the legacy shared adapter.",
      "preconditions": "The task explicitly requests pushing, not recovery from a failed grasp.",
      "instruction": "push the plate to the front of the stove",
      "completion": "The named object has moved along its supporting surface into the requested destination region or relation; lifting and gripper closure are not required.",
      "recovery": "Reassess target relation and contact; do not reinterpret this as a grasp."
    },
    "slide": {
      "bank_skill": "pick",
      "purpose": "Slide an object along its support surface using the legacy shared adapter.",
      "preconditions": "The task explicitly requests sliding.",
      "instruction": "slide the target object toward the destination",
      "completion": "The named object has slid along its supporting surface into the requested destination region or relation.",
      "recovery": "Reassess surface displacement; do not assume the object is held."
    }
  }
}
```

The embodiment uses a Panda robot controlled by LIBERO / robosuite `OSC_POSE`
at 20 Hz. All poses use metres and world-frame XYZW quaternions.
##
**Remember to update your plan on time.**

The plan should be updated and checked on time according to the planning phase.

call `task_verification`
## Success Check

After every `execute_robot_action`, re-read `ROBOT_STATE.md`. If the fresh
`robots.libero_mujoco.success` value is `true`, stop immediately; otherwise,
reassess the current subgoal.

## Task Route

Choose one of the following routes before the first robot action. An earlier
route takes priority over a later route.

### VLA-Only Contact Tasks

For microwave and moka-pot tasks, use only `vla_execute` for normal robot
control. `object_location` may still measure targets and obstacles because
observation is not robot control. This route overrides the default attach-based
control workflow below, but it does **not** override phase-local VLA
instructions or skill routing. Rule-motion exceptions are the single
`Stalled Held-Object Place Recovery` and the empty-gripper staging in
`Verified Wrong-Object Pick Recovery` and `Confirmed No-Progress Pick Recovery`
below, only when their respective
trigger and swept-path safety conditions are satisfied. These exceptions do
not authorize ordinary attach approach, localization-based transport, or
repeated reset motions.

Wine-bottle tasks are not globally VLA-only. Route their movable-object phase
through the normal Pick-to-Place workflow below. When the requested destination
is a narrow elevated rack or stand, the measured fixed-destination staging rule
below takes priority over the default direct Pick-to-Place handoff; Place still
owns the final alignment, insertion, and release.

Split every multi-phase mission into separately verified VLA phases. Every
`vla_execute` call must describe only the current unfinished phase and select
exactly the matching expert:

- grasp or lift a movable object: `skill: "pick"`
- insert, set down, or release a held object: `skill: "place"`
- open an articulated fixture: `skill: "open"`
- close an articulated fixture: `skill: "close"`
- rotate or actuate a stove control: `skill: "turn"`

Never send a complete multi-phase mission to one adapter. In particular, do
not use an instruction such as `put the mug in the microwave and close it`
with only `skill: "place"`. Use the VLA skill's phase-appropriate step-budget
guidance instead of assigning `step: 320` to every phase. After each phase,
re-read `ROBOT_STATE.md`; when phase completion is visually uncertain, call
`task_verification` before selecting the next expert.

Examples:

- Microwave: `pick` the mug -> `place` the held mug inside the microwave ->
  `close` the microwave door. Add an `open` phase first only when the door
  actually blocks access.
- When the mission explicitly requests turning on the stove: `turn` on the
  stove -> `pick` the moka pot -> `place` the held moka pot on the stove.
  A placement-only request, including placing both pots on the stove, requires
  only Pick/Place phases. Do not infer a Turn prerequisite from the presence
  of a stove or from an assumed cooking workflow.

### Staging for Relative-Position Placement

For a movable object to be placed on an open support beside a reference object
(for example, to its left or right), use this route for that object's phase:

`localize source and destination region -> high pre-Pick attach -> Pick ->
verify secure lift -> constant-Z XY attach -> Place`

This route takes priority over Direct Visual Pick and the default direct
Pick-to-Place handoff for this phase only. It does not apply merely because
left/right identifies a source or a named receptacle (such as the left plate),
and it does not apply to placement on or inside the reference object. The
earlier VLA-only route still takes priority; fixed-fixture insertion and
rack/stand staging retain their separate rules.

For directional relations such as "left of" or "right of", establish one task
reference frame before choosing a transport target. Use that same frame for
localization, transport, and verification. Do not silently substitute the
robot's own left/right, another camera's image left/right, or an assumed
world-axis sign. A camera being designated as the observation reference does
not by itself establish the task's directional convention.

Declared task-frame convention for all tasks using this embodiment profile:
`task_right_world = [0, 1, 0]`, `task_left_world = [0, -1, 0]`.
For every task-level left/right relation, including source identification and
destination selection, right means increasing world Y relative to the named
reference; left means decreasing world Y. This is the configured directional
convention, not a visual hypothesis or the robot's own left/right. Record it
in PLAN.md and pass it to both object_location and task_verification. Do not
ask them to rediscover the meaning of right from an arbitrary camera view.
This profile-wide declaration defines vocabulary; it is not a claim that every
benchmark variant's goal predicates have been validated against it.
The convention supplies direction only: measure the reference object and
support geometry to choose a placement region with object-size and obstacle
clearance; it supplies neither a fixed landing coordinate nor proof of success.

Ask the perception subagent to independently identify the requested side in a
designated reference view consistent with the task frame, then use localization
and camera geometry to ground that region in world coordinates. Do not supply
an assumed axis direction for the subagent to merely confirm. Record the task
frame, reference view, requested side, and grounded destination region in
PLAN.md, and pass the same frame and view to subsequent verification calls.
If the frame cannot be established or observations disagree, keep staging
pending and resolve the ambiguity before issuing a transport `move_linear`.

1. Before Pick, localize the source, the reference, and clearance-critical
   obstacles. Resolve the requested spatial relation in the task's reference
   frame, not from image-left/right or an assumed world axis. Identify a clear
   destination region on the support, allowing for the source object's extent.
   Record `relative_position_staging: armed` in PLAN with the reference frame,
   measured source top, destination region, and obstacle geometry. If these
   cannot be established, record `relative_position_staging: pending` and
   obtain observations; do not guess coordinates or silently bypass staging.
2. With the empty gripper, complete one high, non-contact pre-grasp attach using
   `move_linear` and the High Non-Contact Staging rules below. The final target
   is approximately `measured_top_z + 0.12 m`; higher transit clearance is not
   part of this final offset. Keep XY centered unless observed obstacles require
   an offset toward free space. Leave final descent, grasp orientation, closure,
   and lifting to Pick.
3. Call Pick with the unchanged local grasp instruction and verify the intended
   object is securely held, unsupported, and lifted. An uncertain grasp does
   not authorize transport. Read the current calibrated EEF pose and cache its
   Z as `relative_transport_z_m`. Check the full swept volume of the carried
   object, fingers, wrist, and arm using fresh observations. Invalidate cached
   destination geometry if the reference or relevant obstacles have moved.
4. Choose a coarse destination EEF XY consistent with the measured destination
   region and the observed grasp offset/extent. Do not equate an object landing
   point with an EEF target, invent an unseen offset, or re-localize the held
   object to derive repeated corrections. If clearance or grasp geometry is
   unresolved, reassess before moving.
5. Use `move_linear` with `position_m: [target_x, target_y,
   relative_transport_z_m]`. Preserve the current orientation (omit orientation
   parameters) and gripper closure. Keep this same Z for every transport
   segment: do not insert a post-Pick lift, height normalization, or descent.
   Use a clear same-height XY detour if the direct path is obstructed. If no
   safe, reachable same-height route is established, reassess; do not change Z
   automatically or force a blocked translation.
6. Complete only one transport sequence. After each segment, re-read state;
   non-convergence does not establish arrival and must not trigger an identical
   retry. Verify grasp preservation once at the destination, then immediately
   call Place with the original local relation, such as `place <object> to the
   right of <reference>`. Place owns final alignment, descent, and release.
   Do not add another attach correction or repeat Pick while correctly holding
   the object. Stop immediately whenever the environment reports success.

The constant-Z restriction applies only to post-Pick attach in this route;
pre-grasp attach may change height, Pick may lift, and Place may descend.

### High Non-Contact Staging Before Pick

Outside the relative-position staging route above, the Direct Visual Pick
rule below takes priority for a clearly visible,
unambiguously identified, locally reachable cup or other affordance-sensitive
target on its first attempt. Available center coordinates alone do not justify
attach. For other eligible approaches outside the VLA-only route, prefer one
coarse attach staging motion before
Pick when `object_location` provides reliable object-top geometry and the
empty-gripper path can be staged through demonstrably clear space. Stop
approximately **0.10–0.14 m above the measured object top**, preferring
**0.12 m**. Remain non-contact and leave grasp-side choice, wrist adjustment,
final descent, contact, closure, and lift to Pick. If localization or path
clearance is unreliable, skip attach and use Direct Pick rather than guessing
a waypoint.

For an authorized staging motion, record the measured world-frame top height
and final target separately from any transit waypoint. Use
`final_staging_z = measured_top_z + 0.12 m` by default (allowed clearance
0.10–0.14 m). Use `center_z + size_z / 2` as the top only when the reported
geometry actually describes world-vertical bounds; do not treat a tilted
object's local size axis as its vertical extent. Never add half-height twice,
extra safety margins, or the transit clearance to this final target. A higher
transit waypoint may clear obstacles, but descend through verified free space
to the final staging height before handing off to Pick. If that final pose is
unsafe or unreachable, replan rather than treating a higher waypoint as arrived.
Keep XY centered by default. Offset only toward observed free space when the
centered approach would conflict with an obstacle, protruding handle, or an
already placed object. Do not use a fixed left/right rim offset or choose the
final grasp contact with attach.

### Direct Visual Pick for Affordance-Sensitive Grasps

Apply this default only when Staging for Relative-Position Placement has not
selected the current object's phase.

When grasp success depends on selecting a view-dependent affordance rather than
approaching the object's bounding-box center, let the Pick expert own the visual
approach. Typical evidence includes a narrow handle, an open vessel rim, a thin
edge, a concave opening, or another grasp region whose useful side and wrist
orientation must be chosen from the current image.

Use this route only when the intended object is clearly visible, unambiguously
identified, locally reachable, and not separated from the end effector by a
cluttered or occluded transit path. Select it from observed grasp geometry, not
from an object-class name alone.

For a visible, locally reachable vessel or handled object whose rim, opening,
handle, side wall, or narrow edge provides the grasp affordance, Direct Pick is
required on the first attempt when these visibility, identity, reachability,
and clear-access conditions hold. Do not insert attach just because localization
returned a center and size. Never turn the localized object center into a low
pre-grasp target. High staging is reserved for an applicable disambiguation
rule, a measured obstruction that defeats direct access, or the verified
wrong-object / confirmed no-progress recovery rules below. It must use reliable
object-top geometry and a clear path. Pick still owns approach-side choice,
wrist pose, final descent, contact, closure, and lift.

- Do not execute an attach `move_to_pose` or `move_linear` toward a low target
  at the localized object center before Pick. `object_location` may establish
  identity, object-top height, and obstacle context. An authorized high staging
  target must be computed from the measured top surface and remain non-contact.
- Call `vla_execute` directly with `skill: "pick"`, the unchanged phase-local
  grasp instruction, and approximately **50–70 steps**, preferring **60**, so
  Pick can choose the approach side, wrist pose, final alignment, contact, and
  closure without continuing far beyond an early successful lift. Verify at
  that boundary and use one **20–30 step** continuation only when the same Pick
  phase is visibly incomplete but still making useful progress.
- Apply the normal secure-lift verification gate afterward. An exhausted step
  budget or mere contact does not complete the grasp.
- This route owns only the grasp approach. After a verified lift, follow the
  Pick-to-Place handoff below. Normally Place owns the full continuation; when
  measured fixed-destination staging was armed before Pick, attach may perform
  only that one coarse non-contact transport and Place still owns final
  destination approach, alignment, and release.
- Decide the Pick route independently of the later transport route. In
  particular, object-to-destination distance must never justify pre-Pick rule
  motion. Use Direct Pick on the first clear, unambiguous, reachable attempt;
  high staging needs one of the explicit triggers above, not geometry alone.
  Never add lateral grasp-side
  selection or a low object-center approach with attach.

### Same-Class Instance Disambiguation Before Pick

Use one coarse, empty-gripper attach approach before Pick when all of the
following are true:

- two or more movable objects are visually near-identical in class, color, and
  shape;
- exactly one of them is the current target, distinguished primarily by its
  initial support or spatial relation, such as `on the stove`, `on the wooden
  cabinet`, or `next to the ramekin`;
- `object_location` distinguishes the target from the distractor(s)
  with a usable target position and the empty-gripper path can be kept clear.

This is a narrow target-selection exception to Direct Visual Pick, not a
generic viewing improvement. Objects that are already distinguishable by
color, appearance, or semantic role do not satisfy it. Neither do phases in
which all same-class objects are valid targets in sequence.

Before Pick, delegate a focused `object_location` request with
`required_targets: ["grasp_target"]`. Define `grasp_target` in the task using
the original full target description and identity-defining relation. Prioritize
this object's geometry; inspect other plausible instances and its reference
support for identity checks, without requiring a full scene inventory of
coordinates. Never use the reference support's center as the target position.
Check `output.target_resolution.complete` and the required object's `found`
value, not the outer `status: success`. These fields establish measured target
geometry, not whether visual target identity is known. A partial localization
is not target localization. If the target is missing, make at most one additional focused
localization request for that same target and relation, with fewer irrelevant
objects. Preserve the required key and original identity; do not substitute a
more easily localized distractor. Record this retry in PLAN.

In that focused retry request, explicitly ask for short appearance-only SAM3
prompts (for example `bowl` or `patterned bowl`) rather than another longer
relational phrase. Preserve the full original target relation in the delegated
task and require cross-view selection of the matching physical instance from
all returned mask ranks (up to four per prompt/view). Keep only relevant
reference objects. Each required-target delegation uses one segmentation batch;
do not turn the one retry into repeated internal segmentation cycles. A broad
mask prompt does not make other same-class objects eligible grasp targets.

When reliable target geometry is available, record the target's initial support
relation and available distractor geometry in PLAN. With the gripper open and
empty, use attach's staged clear-space
motion to stop roughly **0.10–0.14 m above** the measured top of the selected
target, preferring **0.12 m**. The
approach must remain non-contact: do not descend to the object center, enter a
bowl or vessel, choose a grasp side, close the gripper, or disturb either
instance. Then immediately call `skill: "pick"` with the unchanged phase-local
instruction including the discriminating relation. Pick owns the final visual
alignment, wrist pose, contact, closure, and lift. Check the actual final EEF
position against the measured staging target before Pick. A submitted motion,
or non-convergence without actual arrival, does not establish target staging.

If the focused retry still lacks measured target geometry, separate identity
from geometry instead of treating both as unresolved:

- Obtain fresh `task_verification` evidence (or reuse the latest verification
  only if the scene has not changed) that identifies the intended instance by
  its original support/spatial relation across views, distinguishes the
  distractor(s), and confirms an empty gripper and a visible, supported target.
  Ask for visible identity/contact evidence, not a certificate of world-space
  path clearance. Record that evidence and the missing geometry separately in
  PLAN. A generic `outcome: achieved` without these predicates is insufficient.
- If identity is confirmed, the target is visibly accessible in the normal
  Pick workspace, and no observed obstruction or unsafe contact requires a
  geometric detour, authorize one monitored Direct Pick attempt without attach.
  Use the unchanged relation-bearing local instruction and an initial
  **30–40 steps**, then verify intended-target engagement and progress. Permit
  one **20–30 step** continuation only if the same intended-target approach is
  visibly progressing. Preserve a verified correct grasp and hand off normally.
  On evidence of wrong-target engagement, interrupt/reassess and follow the
  appropriate recovery; do not automatically open an uncertain grasp.
- This identity-confirmed, geometry-missing route explicitly overrides the
  initial staging requirement above. Missing metric coordinates alone must
  not cause `stop` when this route's conditions hold. Do not guess coordinates,
  use reference-object centers, or repeat the fallback from an unchanged setup.
- If identity itself remains ambiguous, or an observed obstruction makes the
  direct approach unsuitable, do not blind-pick. Report the specific remaining
  blocker and reassess; do not repeat localization indefinitely.

This fallback applies only to an initial Pick with no confirmed wrong-object
acquisition; it does not bypass verified wrong-object recovery. Clear
unambiguous Direct Pick and interchangeable-target routes remain unchanged.

After a verified wrong-instance Pick, use `Verified Wrong-Object Pick Recovery`
below. Unlike this initial disambiguation exception, that recovery also applies
to targets and distractors distinguishable by color or appearance.

This exception ends when Pick begins. Once the intended object is verified as
securely lifted, this disambiguation rule itself never authorizes further
attach motion. Follow either the normal direct Pick-to-Place handoff or the
separate relative-position or measured fixed-destination staging route when
its gates were established before Pick.

### Verified Wrong-Object Pick Recovery

Trigger this recovery only when observation or verification establishes that
the gripper has acquired an object that is not an eligible target for the
current mission phase. Different color, appearance, class, or assigned role
can establish a mismatch; near-identical appearance is not required. An
unverified lift, an empty-gripper miss, or uncertain identity alone does not
trigger release. Another eligible interchangeable target is not a wrong pick.

1. Record the intended target, the observed wrong object, and mismatch evidence
   in PLAN. Pause the incorrect Pick; do not continue carrying the wrong object
   toward the intended destination.
2. Safely return the wrong object to a suitable support, using Place if it is
   suspended. Open only once it is visibly supported and release will not cause
   a fall or disturb a completed relation. Confirm the gripper is empty and the
   released object is stable before any pre-grasp staging.
3. Jointly re-localize the intended target and the mistaken distractor with
   explicit appearance/role cues and exclusions. Preserve original destination
   bindings and completed relations. Record usable target-top geometry and a
   clear approach path in PLAN.
4. Before retrying Pick, complete one high, non-contact attach staging sequence
   above the intended target: roughly **0.10–0.14 m above its measured top**,
   preferring **0.12 m**. Use separate clearance, horizontal translation, and
   descent segments when needed; never sweep diagonally through clutter. Keep
   the gripper empty and leave grasp-side selection, wrist alignment, final
   descent, closure, and lift to Pick. Check actual arrival: non-convergence
   does not count as completed staging.
5. Then call Pick with the original phase-local target description, including
   its distinguishing attributes or required relation. Verify target membership
   and secure lift before advancing to Place.

This recovery takes priority over Direct Pick, including the VLA-only route's
normal empty-gripper approach restriction. It permits only this measured
pre-Pick reset, not attach transport after a correct grasp. If localization or
path clearance is unreliable, obtain new observation/geometry rather than
guessing a waypoint or repeating the same Pick from the same setup. If another
wrong pick occurs after staging, reassess the target binding and approach;
do not blindly repeat the same release/staging/Pick cycle.

### Confirmed No-Progress Pick Recovery

After two consecutive Pick chunks without meaningful approach, closure, or
lift progress, first obtain fresh verification. Staging is allowed only when
the gripper is confirmed empty, the target remains supported, and retreat will
not snag it. An uncertain grasp or an occluded support boundary is not evidence
of an empty gripper: inspect again before moving. Preserve a verified correct
grasp and hand off to Place; continue a visibly progressing Pick with its normal
bounded continuation instead of resetting it.

For confirmed empty-gripper no-progress, refresh target and obstacle geometry
and perform one high non-contact restaging sequence using the top-height and
XY rules above, then retry the same local Pick. This is a narrow pre-Pick
exception to Direct Pick and VLA-only approach restrictions. Do not issue an
independent gripper-open command as a routine reset. Record the recovery in
PLAN; if the retry again makes no progress, reassess geometry or strategy rather
than cycling identical restaging motions. It never permits rule transport of
a held object.

### Pick-to-Place Handoff

For a task whose next semantic phase after grasping is placement, use this
default chain:

`skill: "pick" -> verify secure lift -> skill: "place"`

- A completed Pick call is not enough. Advance only after the intended object
  is explicitly verified between the fingers, unsupported, and visibly lifted.
- At that successful verification, read the calibrated current end-effector
  position from `ROBOT_STATE.md` and cache it in the PLAN as
  `post_pick_recovery_position_m`. This is only a candidate recovery reference:
  Pick may already have transported the object near the destination before
  verification. Record whether the object, fingers, and wrist are clear of the
  entrance and have room to re-approach; a successful lift alone does not
  establish this. Recording the pose does not authorize motion before Place.
- Once that verification succeeds, update the PLAN pointer and immediately
  call `vla_execute` with `skill: "place"` and the unchanged phase-local
  destination instruction, unless relative-position staging or the measured
  fixed-destination staging rule was explicitly armed before Pick.
- Do not call `object_location`, attach, `move_to_pose`, `move_linear`,
  `set_gripper`, or another Pick chunk between verified Pick and Place outside
  those explicitly armed staging routes. Do not localize the held object or
  turn raw object and destination centers into a carried-object displacement.
- On the direct route, Place owns the complete learned continuation including
  lift and transport. After either authorized staging route, Place owns
  the remaining destination approach, alignment, lowering, insertion, and
  release. Use about **100–140 steps** initially and rely on the phase monitor
  to stop early.
- For a narrow or pose-sensitive insertion, use **120–160 steps**. If the same
  Place behavior is visibly progressing but incomplete, allow one **20–40
  step** continuation without attach or a gripper reset.
- If Pick is not verified, remain in Pick. If the held object visibly drops,
  return to Pick. Never call Place with an empty or uncertain gripper.

This direct handoff remains the normal workflow, but it is subordinate to an
armed relative-position or measured fixed-destination staging route. Distance
alone, a convenient destination center, or an ordinary container never
authorizes rule transport.

### Measured Fixed-Destination Staging Before Place

Use one coarse attach staging sequence between a verified Pick and Place when
the destination is a fixed support or fixture for which either:

- an adjacent support is visually easy to confuse with the requested landing
  surface, such as a burner beside a cabinet top; or
- the requested landing is a narrow elevated rack or stand whose exterior
  entry region must be approached before learned final placement.

A stove landing adjacent to a counter or cabinet and a narrow wine-rack
landing are qualifying examples. Do not classify either as an ordinary direct
handoff merely because the destination is visible or the Place expert can
perform learned transport. Apply the same test to other fixtures from their
observed geometry rather than from a task ID.

This is not a route for every receptacle. When either criterion above is
present, destination localization before Pick is mandatory: jointly localize
the movable target, the fixed destination geometry, and relevant adjacent
obstacles. Do not let the normal direct handoff bypass this planning step.
Record exactly one of the following in the PLAN before the first Pick call:

- `fixed_destination_staging: armed`, together with the requested support or
  entry relation, measured destination geometry, nearby obstacles, and a clear
  surface-above or fixture-exterior staging region; or
- `fixed_destination_staging: required_pending` for a rack or stand whose
  usable exterior target still requires narrower localization; or
- `fixed_destination_staging: unavailable`, together with the concrete failed
  localization, identity ambiguity, or swept-path safety reason.

If localization provides a usable, unambiguous destination and a clear swept
path, arm the route and execute it after Pick; this is not optional. Use the
direct Place fallback only when the PLAN records `unavailable`. A preference
for learned transport, destination distance, or visual confidence without the
required measurement is not a valid reason to mark it unavailable.

For a rack or stand, staging is a hard prerequisite for Place and the direct
fallback in the preceding paragraph does not apply. Record
`fixed_destination_staging: required_pending` when rack geometry is not yet
usable, retry a narrower destination-localization request, and do not Pick or
Place until a fixture-exterior staging target has been armed. After Pick, do
not change an armed rack route to `unavailable` merely because a verifier cannot
semantically name the entry normal or cannot visually certify every point of
an otherwise measured clear corridor.

When the rack body or landing bounds are measured but an explicit entry normal
is absent, derive a conservative exterior direction geometrically. Project the
initial movable-object-to-rack-center vector into the horizontal plane, select
the source-facing nearest exterior face of the oriented rack bounds, and place
the staging point **0.04–0.06 m outside** that face. Retain the verified
post-Pick end-effector height only when it lies in the calibrated reachable
transport band. If it is too high for reliable horizontal motion, first lower
vertically at the current source-side XY through verified free space; if it is
too low for carried-object clearance, first make one small vertical lift. Then
use separate axis-simple segments through measured open space. The staging
endpoint must remain outside the rack bounds; it is not the final insertion
target. Do not classify missing semantic entry labels alone as `unavailable`.

After the intended object passes the secure-lift gate:

1. Keep the gripper command unchanged and do not localize the held object.
2. Account for the object's initially measured size and its visible hanging
   extent below the end effector. For an exposed support, establish sufficient
   vertical clearance before horizontal transport. For a rack or stand, first
   choose a reachable transport height close to the post-Pick pose. If the
   current end effector is above the reliable transport band, lower vertically
   at the current source-side XY until it re-enters that band; if it is below
   the required measured clearance, lift vertically only as much as needed.
   In the current LIBERO Panda calibration, treat an EEF Z above approximately
   **1.32 m** as the high transport regime and, when the source-side vertical
   corridor is clear, lower toward **1.30 m or slightly below** before any
   horizontal rack transport. This is a calibrated reachability guard, not a
   destination-height estimate and not a final placement target.
   Perform this height normalization as its own segment through verified free
   space. Do not require the carried object to clear the full top of the
   fixture, and do not sweep it diagonally through a cabinet, rack, stove edge,
   or another object.
3. Holding the normalized transport height, translate horizontally through
   clear space toward one cached, destination-relative staging region. For an
   exposed support, stop with the carried object roughly **0.08–0.12 m above**
   the requested landing surface. For a rack or stand, stop roughly
   **0.04–0.06 m before** its usable entry/landing region along the observed
   entry normal. Before handing off to Place, establish a compact exterior
   pre-place pose: when measured free space permits, make one short vertical
   adjustment of approximately **0.03–0.06 m** at that exterior XY to reduce an
   excessive remaining height gap. Keep the carried object's lowest point
   visibly clear of the fixture and landing surface throughout; if that
   clearance is already small, retain the current height rather than forcing a
   descent. Remain outside and noncontact, and leave final approach and
   insertion to Place. A small separate
   clearance lift of roughly **0.03–0.08 m** is allowed only when measured
   geometry requires it and the resulting pose is demonstrably reachable;
   never increase the end-effector height by more than **0.10 m** for this
   staging route. Use **30–50 path steps** and **15–25 settle steps** for each
   rack/stand `move_linear` segment instead of a minimal settling budget.
   Specifically, do not compute rack staging height as rack-top height plus the
   object's full hanging length plus clearance, and do not command a high pose
   merely to put the object's bottom above the entire rack. Final lifting,
   posture change, and insertion belong to Place.
4. Do not move to the fixture center, enter a rack gap, touch the support,
   rotate for insertion, lower into final contact, open the gripper, or release
   the object with attach. Those operations belong to Place.
5. Re-read robot state and verify that the same intended object remains
   securely held. Then immediately call `skill: "place"` with the canonical
   phase-local instruction, such as `place the bowl on the stove` or `place the
   wine bottle on the rack`.

Permit exactly one completed staged transport sequence. If any segment reports
non-convergence, first verify the actual resulting state and grasp; do not
blindly repeat or enlarge the motion. If the cached geometry or carried-object
clearance proves insufficient during execution, record that concrete reason
and use the normal direct Place handoff for an exposed support. For a rack or
stand, do not invoke Place until the carried object has reached a verified
fixture-exterior staging region; recompute one bounded alternative exterior
route from the already cached fixture geometry instead of bypassing staging.
This exception never permits attach to perform final placement or to push a
released object into the goal relation.
Before issuing the first staging motion, reject any target outside the
calibrated reachable workspace. If the exterior corridor is blocked at the
post-Pick height and no bounded reachable clearance lift opens it, record
the blocked route and choose a different source-facing exterior candidate. For
a rack or stand, unresolved safe staging blocks Place; it does not authorize
direct learned transport. Do not try an extreme-height waypoint and wait for
motion non-convergence.

### Stalled Held-Object Place Recovery

After each Place at a fixture entrance, ask `task_verification` to compare
previous and current observations of the same target and entrance. Record the
observation revisions, visible insertion progress, retained grasp, and contact
location in PLAN. A single static view or repeated `not_achieved` outcomes do
not prove stalling. If comparison images are unavailable, report progress as
uncertain; do not invent temporal evidence or request identical observations
indefinitely.

Activate one local retreat after three freshly verified Place calls show the
same target at the same obstruction with no meaningful insertion progress and
the placement relation remains false. The object must still be visibly retained
by the gripper and unreleased. Contact with or partial support from the entrance
does not itself invalidate retention; check opposing-finger capture separately
from support. Do not require a fully unsupported lift during insertion. Merely
touching the object, an occluded grasp, or a past successful Pick is insufficient.
Obtain further evidence if retention is uncertain; do not blindly retreat,
repeat Pick, or issue a fourth unchanged Place call.

This recovery overrides the VLA-only route for one bounded retreat sequence:

1. Read the current calibrated EEF pose. Determine an outward direction from
   measured entrance geometry or the last documented clear approach segment,
   validated against current views. Treat `post_pick_recovery_position_m` as a
   candidate reference, not an automatically safe or sufficiently distant
   endpoint. Use its current-to-anchor vector only when the saved pose was
   documented outside and before fixture contact, the same object remains
   retained, and the fixture or door configuration has not materially changed.
   Otherwise obtain an outward direction from entrance geometry or a documented
   clear approach segment. Do not ask a visual verifier to re-prove the sign of
   a calibrated vector or choose an axis from image-left. Move away from the
   contact boundary, not deeper into it. Never aim at the
   original object's unverified current coordinate or infer an exit direction
   from image-left or an unrelated fixed world axis.
2. Check the local swept path of object, fingers, and wrist. Do not sweep through
   a door, lip, or overhang, blindly lift, or twist while pinned. A whole-fixture
   bounding box or successful fixture segmentation is not mandatory for a
   valid anchor-based reverse path. Reject it when current observations show an
   obstacle across the reverse corridor, a changed door state, likely mechanical
   pinning, or lost retention. Otherwise the first short reverse segment may be
   used as the measured clearance test; lack of complete segmentation alone
   must not cause another unchanged Place call or an immediate stop.
3. Use position-only `move_linear` along the grounded outward direction in segments
   of approximately **0.03–0.04 m**, with about **20–30 steps** and **5–10 settle
   steps** per segment. Omit orientation and preserve gripper closure. After
   every segment, re-read state and verify actual displacement, retention, and
   increasing clearance. Permit up to **five segments and 0.18 m cumulative
   commanded path length** in this single recovery sequence. These are ceilings,
   not required travel distances; clamp each segment to the remaining allowance
   and keep all waypoints reachable. If the anchor is still near the entrance,
   continue beyond it only along an independently grounded outward direction
   with a currently clear next segment. Do not extrapolate the anchor vector
   alone as proof that space beyond it is clear.
   A non-convergent motion is not arrival: inspect its actual outcome and do
   not repeat it, enlarge its budget, or continue to another segment blindly.
4. Finish recovery only when the held object's body, fingers, and wrist are
   outside and separated from the entrance, with enough free space for a fresh
   approach and wrist alignment. Reaching the anchor or seeing the first small
   gap alone is insufficient. For a small held object, approximately
   **0.08–0.12 m of object-to-entrance clearance** is a useful starting reference
   when geometry supports it, not a mandatory distance or an EEF displacement.
   Adapt to object size, the open door, nearby obstacles, and reachability;
   do not ask vision alone to certify a precise metric gap. Record the actual
   retreat, retained grasp, and evidence of re-approach space in PLAN. If the
   segment/distance limit is reached without that space, record the recovery
   as incomplete and reassess rather than automatically retrying Place.
   With retention and re-approach space verified, allow one fresh Place attempt
   with the canonical local instruction and **120–160 steps**. Let Place choose
   its wrist alignment in this free space; do not rotate while touching the
   fixture or prescribe fixed task-specific Euler angles.

If that attempt stalls again, mark this recovery exhausted and replan; neither
a new wording nor evaluator continuation resets its allowance. If the object
is visibly released outside the goal and the gripper is empty, return to Pick
only after checking that the empty gripper is free of fixture contact. If it is
blocked, the same bounded local-retreat procedure may be used once for empty-
gripper disengagement, with a clear path away from the dropped object; preserve
the gripper command. It does not require the dropped object's top height, but
does require its location relative to the exit corridor to be visually clear.
Only then re-localize and reacquire the target. Record whether the held-object
or empty-gripper branch consumed the single recovery allowance.

Do not use Open or Close as generic unjamming actions while the gripper or target
is against the door. A door-state change requires verified clearance from its
swept path and evidence that changing the door state enables the next phase.
Stop immediately when the environment reports task success.

### Fixed Structures and Large Destinations

Use the LIBERO fixture and region names that correspond to the task:

- Microwave: `microwave_1`; its interior placement region is
  `microwave_1_heating_region`.
- Drawer cabinets: `wooden_cabinet_1` or `white_cabinet_1`; their drawer
  interiors are `top_region`, `middle_region`, and `bottom_region`, producing
  names such as `wooden_cabinet_1_top_region` and
  `white_cabinet_1_bottom_region`. The cabinet top is `top_side`.
- Two-layer shelf: `wooden_two_layer_shelf_1`; its regions are
  `wooden_two_layer_shelf_1_top_region`,
  `wooden_two_layer_shelf_1_bottom_region`, and
  `wooden_two_layer_shelf_1_top_side`.
- Wine rack: `wine_rack_1`; its bottle destination is
  `wine_rack_1_top_region`.

Before an optional empty-gripper attach approach or an explicitly authorized
rule-based safety recovery near one of these structures, call `object_location`
for the clearance-critical structure and objects. This geometry check does not
by itself authorize localization or rule motion between verified Pick and
Place. Only relative-position or measured fixed-destination staging armed
before Pick or another stated safety exception may use the cached geometry in that interval;
Place still owns final contact and release.

Whenever an articulated structure changes state, invalidate nearby cached
free-space paths before the next attach motion. Re-observe the next target and
the moved structure together, evaluate the swept volume of the end effector,
wrist, fingers, and any carried object, and select a pre-manipulation candidate
from the currently measured free space. Do not encode a fixed approach side or
task-specific offset. A non-convergent segment invalidates that candidate and
requires a materially different collision-clear plan rather than more steps.

`object_location` only measures geometry. Let VLA handle visual approach,
handle contact, and opening or closing a drawer, cabinet door, or microwave door
as one coherent action. Do not use attach to pull an articulated structure.

When a task uses a relation such as "initially in the drawer" only to identify a
movable object, that relation does not itself require opening or closing the
drawer. If the object is already visible and accessible, localize it directly.
If it is unclear whether the structure blocks visibility or access, call
`task_verification` before the first robot action, except on the VLA-only route.

### Drawer Approach and Placement

For a task that requires placing a movable object into a drawer and then
closing that drawer, use the default direct Pick-to-Place handoff, followed by
safe empty-gripper egress and Close:

`pick -> verify secure lift -> place -> verify release -> safe outward egress -> close`

After release, rule-based motion is allowed only to move the empty gripper
safely outward from the drawer before invoking `skill: "close"`.

If the drawer initially blocks placement, open it first and then follow the
same default direct Pick-to-Place chain.

Treat an open drawer as an overhanging collision structure, not merely as a
destination point.

Before any rule-based vertical lift near a drawer, verify that the full vertical
column above the end-effector and any held object is clear. If the gripper is
under the drawer front, rim, cabinet body, or another overhang, do not command a
vertical `move_linear`. Use the current phase's VLA expert to retreat outward
through the visible opening until the end-effector is clear of the fixture.

When a movable object will subsequently be placed into an open drawer, plan the
pre-grasp relative to both the object and the drawer.

Construct an outward direction in the table plane from the drawer opening or
drawer-front center toward the object center. When safely visible and
reachable, prefer an accessible grasp edge or rim on the object's outward side,
away from the drawer. This keeps the wrist and forearm outside the drawer
footprint during lift and transport.

For an attach pre-grasp, shift the target from the object center toward that
outward edge by a conservative fraction of the object's measured planar
extent. Do not use a fixed world-axis offset, image-left/image-right rule, or a
task-specific coordinate. Keep the approach above the object and leave final
contact alignment to the Pick expert.

If the outward edge is occluded, too close to another obstacle, or would require
an unsafe wrist posture, use another visibly accessible edge or return to a
centered pre-grasp. Keep the phase-local VLA instruction unchanged, for example:
`pick up the black bowl`.

When carrying an object to an open drawer, do not use the localized
drawer-interior center as an end-effector target and do not stage the held
object with attach. After secure-lift verification, immediately call Place with
the phase-local drawer destination instruction. Place owns clearance, transport,
drawer-entry alignment, lowering, and release.

After the place expert releases an object inside a drawer, closing the drawer
requires a separate egress gate:

Before the hand obscures the drawer front, record any reliably observed drawer
opening direction, exterior free-space region, and observation revision in
PLAN.md. Reuse these only while the cabinet frame and relevant obstacles remain
consistent with fresh observations; moving drawer fronts require updated
positions. Missing or stale geometry is not permission to guess a retreat axis.

Empty-gripper egress and re-staging are geometric motions, not Close or Place
skills. Use position-only `move_linear` with a grounded clear path; do not send
"withdraw", "move away", or "move higher" instructions to a skill LoRA as a
substitute. Keep Close instructions phase-local, such as "close the bottom
drawer of the cabinet". An executed command or exhausted VLA budget does not
establish that the gripper actually withdrew.

1. Verify the released object is supported inside the intended drawer and the
   gripper is empty. Global task failure at this point does not prove that the
   drawer still needs more closing motion.
2. Before selecting `skill: "close"`, move the empty gripper outward through
   the drawer opening by approximately **0.08–0.12 m**, along the opening
   direction. The end effector, wrist, and fingers must all be visibly clear
   of the drawer front, handle, rim, and cabinet overhang. Do not retreat by a
   blind vertical lift while any part of the arm is under the fixture. Execute
   this egress with position-only `move_linear` along a grounded clear path,
   preserving the current wrist orientation and gripper opening. Check actual
   EEF displacement and fresh visual separation before passing the egress gate.
3. From that clear state, establish a drawer-relative pre-close orientation
   instead of using a fixed world-frame Euler angle.

   Treat the drawer as a local task frame:

   - `drawer_up` is the normal of the drawer-bottom plane;
   - `drawer_close` points from the open drawer front toward the cabinet
     interior;
   - `drawer_lateral` runs along the drawer-front edge or the handle's long
     axis.

   At the collision-free exterior staging pose:

   - keep the tool approach axis approximately normal to the drawer-bottom
     plane and directed toward it;
   - align the gripper opening axis approximately parallel to
     `drawer_lateral`, so the fingers present a horizontal cross-drawer contact
     geometry;
   - approach the drawer front from its open side, approximately along
     `drawer_close`.

   Infer this orientation from localized drawer geometry or visible handle
   geometry. Do not use a fixed world-frame yaw or an image-left/image-right
   rule. Perform any coarse rotation only after the gripper, wrist, and forearm
   are fully clear of the drawer front, handle, rim, and cabinet overhang. If
   the orientation cannot be inferred reliably, remain at a safe exterior
   staging pose and let the Close expert establish the final contact posture
   instead of inventing an Euler angle.

   This is only a pre-close staging condition. Once `skill: "close"` begins,
   allow the expert to tilt and rotate the wrist as required while establishing
   contact and pushing the drawer closed.
4. After the drawer-relative exterior staging pose is established, call
   `skill: "close"` once for approximately **60–100 steps**, then verify the
   state of the specifically requested drawer.
5. After the first Close call, classify the currently visible state of the
   specifically requested drawer without requiring temporal comparison:

   - `fully_seated`: the drawer front is flush with its cabinet frame and no
     meaningful opening gap is visible in the useful views;
   - `almost_seated`: only a small residual opening, projecting edge, or
     front-to-frame offset remains;
   - `substantially_open`: a significant part of the drawer interior remains
     exposed.

   Also classify the current contact as `clear`, `possibly_pinned`, or
   `uncertain`. Any consistently visible residual gap or front offset is
   `almost_seated`, even when the drawer interior is no longer visible. If the
   views do not resolve whether a small gap remains, use `uncertain` rather
   than `fully_seated`.
6. Use the current-state classification as follows:

   - For `fully_seated`, finish the Close phase immediately.
   - For `almost_seated` with clear contact, permit exactly one **20–30 step**
     continuation with the same phase-local Close instruction.
   - For `substantially_open`, `possibly_pinned`, or uncertain contact, do not
     continue from the same pose.
7. For a blocked or ineffective Close attempt, preserve any object already
   placed inside the drawer and perform one structured recovery:

   1. Read the current EEF pose and verify the gripper is empty. Use one
      position-only `move_linear` outward along a reliably grounded local
      escape direction, initially about **0.02–0.04 m**, with **20–30 steps**
      and **5–10 settle steps**. Preserve orientation and gripper opening;
      do not rotate or lift blindly while touching the fixture. This short
      recovery segment is not the full post-Place egress distance above.
      Re-read the actual EEF pose and request a before/after visual comparison
      (`compare_previous=true`) to check displacement and increased clearance.
      Only if the first segment converged and visibly improved clearance may
      one further short segment follow along a freshly checked path. Do not
      repeat or enlarge a non-convergent motion, treat missing comparison
      evidence as success, or use a skill expert to bypass an unresolved exit.
      Recovery passes only when the fingers, wrist, and forearm are visibly
      clear of the drawer opening; partial EEF movement alone is insufficient.
   2. In exterior free space, choose a materially different staging position.
      Move modestly higher and/or laterally toward the visibly clearer side so
      the forearm will not repeat the same collision with the handle, drawer
      front, rim, or cabinet.
   3. Preserve the current wrist orientation by default and let the Close
      expert establish its next contact posture. Do not insert `move_to_pose`
      between Close calls merely to impose a preferred orientation. A separate
      orientation change is allowed only when current observations explicitly
      show that wrist orientation caused the pinning and a reliable current
      drawer task frame is available. Perform that one change entirely in
      verified exterior free space; never use a fixed world-frame Euler angle
      or infer an orientation after drawer localization failed.
   4. Record the measured withdrawal and new clearance/contact-line evidence
      in PLAN.md. Only after actual disengagement and materially changed
      staging are verified, retry one phase-local `skill: "close"` call for approximately
      **60–90 steps** and let the Close expert establish contact and perform the
      push.

   A position-only offset is the default recovery when it materially changes
   the contact line and clears the wrist and forearm; it must not return to the
   same blocked pose. Do not reopen the drawer, disturb an object already
   placed correctly inside it, or route this recovery through the Pick or Place
   expert.
8. If the initial Close call and the one materially re-staged Close retry have
   both ended with the specifically requested drawer still `almost_seated`, a
   single guarded linear seating fallback is permitted. This is not a general
   substitute for the Close expert and must satisfy every gate below:

   - the gripper is empty;
   - the preceding Place phase has released the intended object, the gripper is
     empty, and there is no affirmative evidence that the object remains
     outside the requested drawer or entered a different container; hidden
     drawer contents alone do not fail this gate;
   - only a small residual drawer gap remains;
   - the wrist and forearm are not pinned, and the contact corridor is visibly
     clear;
   - a reliable current drawer task frame provides the unit
     `drawer_close` direction; never infer the push from an image-left,
     image-right, or fixed world-axis guess.

   First disengage to exterior free space. Use `move_to_pose` there to establish
   the drawer-relative orientation: gripper opening axis approximately parallel
   to the drawer-front edge and tool approach axis approximately normal to the
   drawer-bottom plane. Rotation must finish before renewed contact. Then place
   the empty gripper at a verified pre-contact point immediately exterior to a
   suitable broad region of the drawer front or handle, never inside the drawer
   gap, and command exactly one short `move_linear` along `drawer_close`.

   Compute the translation from the observed residual travel, with only a small
   seating margin. Clamp total translation to approximately **0.015–0.04 m**,
   use about **20–30 path steps** and **10–15 settle steps**, and preserve the
   geometry-derived orientation. Re-read robot state afterward and judge the
   benchmark result even if `move_linear` reports non-convergence: contact with
   a seated drawer can prevent pose convergence after successfully closing it.
   Never repeat the linear push, increase its displacement, push a neighboring
   drawer, or use it when the drawer remains substantially open.
9. Apply the same classification when Place unexpectedly leaves the requested
   drawer nearly or fully closed before the planned Close phase. If the
   environment goal is false and any residual gap or front offset remains,
   treat closure as unfinished; do not open the drawer. If the empty gripper is
   already in clear, useful contact with that drawer, use one **20–30 step**
   seating continuation. If contact has not yet been established, first use the
   collision-free drawer-relative exterior staging pose, then make one
   phase-local `skill: "close"` call for approximately **40–60 steps** so the
   expert can approach the small residual gap and seat the front.
10. Once the requested drawer is visibly flush and seated, mark the local Close
   phase complete. If the environment goal is still false, passively verify
   containment or another unfinished relation. Hidden contents and an
   `uncertain` containment result are not, by themselves, permission to reopen
   a nearly or fully seated drawer for inspection. Select `skill: "open"` for
   repair only when there is affirmative evidence that the intended object is
   outside the requested container, in the wrong container, or otherwise must
   be reacquired. Never repeat Open merely because the closed interior remains
   invisible.

### Movable-Object Tasks

Use the following route for a normal pick-and-place task:

`optional measured pre-pick approach -> VLA Pick -> verify secure lift -> VLA Place`

An empty-gripper attach approach before Pick remains available when the target
is not yet locally reachable and the measured path is demonstrably clear. It
must stop before fine contact. Once Pick is verified, the default direct
Pick-to-Place handoff above applies unless relative-position or measured
fixed-destination staging was explicitly armed before Pick. Follow the selected
route: relative-position transport preserves post-Pick Z; fixed-destination
staging uses its own surface-above or fixture-exterior geometry. Place still
owns final approach, alignment, contact, and release.

### Canonical Local Place Instructions

Use the short local instruction grammar present in skill training. Do not add
`held`, visual attributes, recovery history, coordinates, approach geometry,
or other scene descriptions that were absent from the demonstrated local
instruction.

- For placement into an open container, use `place <object> into <container>`.
- For placement on a surface, use `place <object> on <surface>`.
- For relative placement, preserve the relation, for example
  `place <object> to the right of <reference>`.
- For the LIBERO task `put the cream cheese in the bowl`, use exactly
  `place the cream cheese into the bowl` with `skill: "place"`.

Do not rewrite that instruction as `place the held pale cream-cheese box inside
the deep black-patterned bowl`.

Do not re-localize the held object after Pick and do not compute a
`move_linear` correction as `destination_position - held_object_position`.
If any held-object estimate is nevertheless considered, reject it when its
center is more than **0.15 m** from the current end-effector position. Do not
turn an implausible held-object estimate into robot motion.

If an exceptional rule-based safety motion reports non-convergence, remember
that all requested simulation steps have still executed. Re-read the robot
state and verify whether the object remains held. Prefer handing off to Place;
never derive another carried-object correction from a newly localized
held-object offset.

## Target Identity

For an ambiguous target, combine:

`object class + visual signature + original task relation`

Lighting may alter any single color cue, so prefer a combination of shape,
color, and label.

### Object Appearance Hints

- **Salad dressing:** tall white bottle, dark-green cap, "Creamy Ranch
  Dressing" label.
- **Ketchup:** tall bright-orange squeeze bottle, light gray or white cap,
  "Tomato Ketchup" label; not the shorter dark orange-brown BBQ bottle.
- **BBQ sauce:** shorter dark orange-brown squeeze bottle, orange flip-top cap,
  "BBQ Sauce" label.
- **Tomato sauce:** short cylindrical metal can with a red-and-green tomato
  label and a silver top; not a squeeze bottle.
- **Butter:** very thin red-orange rectangular carton, usually lying flat, with
  yellow "FARM FRESH", white "BUTTER", and a cow on a light-blue panel; not the
  thicker brown-and-blue chocolate pudding box.
- **Chocolate pudding:** thicker brown box of instant pudding mix with a
  light-blue border and "CHOCOLATE PUDDING" text; not the thin red-orange butter
  carton.
- **Milk:** tall red carton with a folded triangular top, large white "Milk"
  text, and a black-and-white cow on a light-blue panel with a green bottom edge;
  not the yellow-orange juice carton with a large orange image.
- **Cream cheese:** low white or pale-blue rectangular box with a dark
  blue-purple oval label and white "Cream Cheese" text; not butter, chocolate
  pudding, or milk.
- **Porcelain mug:** all-white mug with a lightly dotted or textured body.
- **White-yellow mug:** white mug with prominent yellow outer panels and a
  yellow handle.
- **Plate:** shallow round white or cream plate with two dark-red concentric
  rings near the rim; no black spiral and no square metal base.
- **Akita black bowl / bowl:** deep round bowl with a white interior densely
  covered by black or charcoal radial motifs and a thin yellow rim; not the
  red-ring plate or the flat black spiral burner.
  For an empty-gripper pre-grasp, compute
  `z = center_z + size_z / 2 + 0.08`, keeping approximately 0.08 m of clearance
  above the measured rim/top, and use the measured bowl-center XY. Do not add a
  fixed horizontal backoff or descend farther into the bowl with attach. Let
  `skill: "pick"` choose the final lateral approach, rim, wrist adjustment,
  contact, and closure. Use a lateral offset only when measured obstacle
  geometry clearly requires it, with its direction derived from observed free
  space rather than an arbitrary world axis. For the spatial cabinet-bowl scene
  the resulting Z is commonly near 1.26–1.27 m, but do not hard-code it.
- **Stove:** separate square gray-silver hot plate with a dark circular spiral
  burner and a black control knob; distinguish it from the red-ring plate.

### Identity Binding and Tracking

First distinguish interchangeable targets from role-bound targets using the
original mission, before assigning instance labels:

- If all members of the same target class must satisfy the same destination
  relation and the mission assigns no instance-specific roles, their execution
  order is interchangeable. For example, either unfinished moka pot may be
  selected when both pots must go on the same stove. This does not permit
  substituting a distractor, a different object class, or a different destination.
- Track progress by distinct objects and completed relations: select one
  unfinished target, verify its secure lift, place it, protect the completed
  relation, then select a remaining unfinished target. Never count one object
  twice. Initial front/rear labels may help navigation but are not additional
  success requirements for interchangeable targets.
- In verification requests, include the original mission and explicitly state
  that these targets are interchangeable. Request current target-class
  membership, secure unsupported lift or destination support/release, and
  preservation of completed placements. Do not request proof of initial
  front/rear provenance when the mission does not require it. If current
  membership, grasp, or distinct-object count is uncertain, keep it uncertain.
- Retain strict instance binding when the mission selects a particular source
  relation or assigns different destinations to different objects. The rules
  below apply to those named roles and to tracking completed placements;
  they must not manufacture roles for interchangeable targets.

- Bind an instance using its original task relation, such as "the Akita bowl
  initially in the top drawer" or "the plate initially on the left".
- Before the first robot action in a task containing multiple named movable
  roles or multiple destinations that could be confused, bind every
  object-to-destination relation in the Main Line. When two roles are visually
  similar or distinguished by a shared spatial relation, request them together
  in one `object_location` call, cache their world-frame coordinates, and
  record the mapping in the plan. Do not establish coupled roles with separate
  independent localization calls.
- Bind visually identical bowls or plates by their initial relation and
  cached location. Left and right refer permanently to initial scene roles,
  not to whichever instance is currently left or right after manipulation.
- Treat the cached role-to-coordinate mapping as episode state. Reuse the
  cached destination coordinate when its fixed support has not moved; do not
  ask a later independent localization call to reinterpret the original role.
- Reject an identity update when two distinct roles resolve to the same
  detected instance, when the two returned centers are implausibly close
  (less than **0.08 m** for separate tabletop plates or bowls), or when a
  proposed update swaps two cached roles without observed motion. Reissue one
  joint localization request for all instances and explicitly exclude the
  conflicting cached instance before any robot action.
- After an object moves, track the same instance through observed motion, action
  history, and its last known location.
- Another same-class object near the original source does not invalidate an
  identity already tracked through motion.
- If continuity is lost, re-establish it from action history and location; do
  not invent a visual difference.
- Once one requested relation is verified and its Main Line entry is done,
  protect that relation while completing the remaining entries. The completed
  object may be observed for collision avoidance or verification, but must not
  be re-localized as the active movable target, grasped, displaced, or
  "corrected" unless a later relation in the original mission explicitly acts
  on it or verification clearly shows that the relation regressed.
- A failure on the current target never invalidates a completed binding. Retry
  only the current unfinished object-to-destination relation; do not substitute
  a nearby object, swap two role labels, or repeat an earlier successful
  relation.

### Identity Information for Subagents

The `object_location` specialist does not inherit this profile. Make every
request self-contained with the target's full appearance, original task
relation, and exclusions; a name such as ketchup, butter, or bowl alone is not
enough. Use the same identity in `task_verification` requests.

Except on the VLA-only route, each VLA instruction describes only the current
action phase while preserving the object name, attributes, and target relation
from the original LIBERO task. Do not give VLA later phases in the same
instruction.

## Tool Responsibilities

- `object_location`: localize the current movable object, destination, or
  clearance-critical fixture.
- `attach`: perform measured empty-gripper coarse approach and explicit bounded
  safety recovery outside the normal Pick-to-Place handoff.
- `vla_execute`: perform grasping, learned Pick-to-Place transport, final
  alignment and placement, and visually guided contact with articulated
  structures.
- `task_verification`: check task relations, grasp state, or uncertain structure
  state, except where the active task route forbids it.
