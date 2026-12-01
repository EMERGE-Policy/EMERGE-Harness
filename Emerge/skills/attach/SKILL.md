---
name: attach
description: Use geometry-driven motion primitives for coarse empty-gripper approach, authorized relative-position or fixed-destination staging, clear-space positioning, and explicit safety recovery.
metadata: {"Emerge":{"emoji":"🔧","always":true}}
---

# attach — Rule-Based Robot Control

## Attach Scope

Use attach for predictable geometric motion when the path and destination are sufficiently clear. Its main roles are coarse empty-gripper approach, open-space positioning, explicitly authorized relative-position or fixed-destination staging, and safety recovery. In a Pick-to-Place task it is not the normal transport mechanism after a grasp has been established unless the active embodiment profile has armed or required a staging route before Pick, or explicitly authorizes one verification-driven relocation after a Place rollout is proven stalled.

After `object_location` returns `found: true` for an empty-gripper motion
target, attach may coarse-approach the localized object when the active
embodiment profile authorizes high pre-Pick staging. A localization result
alone does not authorize attach transport between a verified Pick and Place;
the profile's structured no-progress verification gate is also required for a
post-rollout relocation.

Attach should normally stop in a useful pre-manipulation region and leave final visual alignment, grasping, placement, insertion, and other fine contact to VLA. Do not use attach to guess a final wrist pose for an interaction whose success depends on camera view, contact direction, or continuous visual correction.

Every absolute target used by `move_to_pose` or `move_linear` must be derived
from current measured world-frame geometry. Valid sources are a successful
`object_location` result with `found: true` for a movable object, or an explicit
calibrated pose reported by the environment. When the active profile explicitly
defines a parent-geometry proxy, a semantically verified enclosing parent with
reliable measured pose and bounds is also valid after exact-subtarget
localization and its focused retry have failed. Qualitative image descriptions,
`found: false`, failed localization, and model-estimated coordinates are not
motion targets.

For a parent proxy, compute in the measured parent-local frame and transform
through its orientation. Use the upper-footprint center by default. A semantic
side offset may be at most one quarter of the parent's full extent and requires
an explicitly established parent-local axis. Do not derive an offset from
camera left/right, an arbitrary world axis, or the longest box dimension. The
proxy authorizes only a high non-contact coarse stage; it is not evidence that
the missing slot, opening, handle, control, or interior was localized.

## Dynamic Geometry and Collision-Aware Approach Selection

Treat free space as current scene state, not a permanent property of a task.
After an articulated fixture opens or closes, an object moves, or contact
changes the scene, invalidate every previously assumed clear path and
pre-manipulation waypoint affected by that change. Preserve semantic identity
bindings, but re-observe the target together with nearby moved fixtures and
obstacles before the next attach motion.

An endpoint is not safe merely because it is visibly unoccupied. Check the
entire swept volume of every proposed segment, including the end effector,
wrist, fingers, and any carried object. Use the measured position and full
spatial extent of nearby geometry, expanded by suitable robot and safety
clearance. Reject a segment when this swept volume may cross an expanded
obstacle extent or when the available views cannot establish clearance.

Choose a pre-manipulation pose from a small set of candidates supported by the
current geometry. Consider a centered high approach and alternative high or
lateral approaches only where measured free space supports them. Rank viable
candidates by path clearance, reachability, target visibility, and unnecessary
motion, then use the clearest useful candidate. Never select an offset from a
fixed world axis, an object-specific rule, or a remembered layout from another
episode.

When no candidate has a demonstrably clear attach path, remain at or return to
a collision-free staging pose and let the appropriate VLA expert perform the
final visually guided approach. After a motion does not converge, invalidate
that path candidate; do not retry the same endpoint with a larger step budget.
Re-observe changed geometry and choose a materially different viable candidate.

Use staged motion so each segment has a simple clearance condition. If the end
effector is under or beside an overhang, first disengage and move through a
visibly open direction into free space; do not assume that a vertical lift is
safe. Only then establish transit clearance, translate toward the selected
candidate, and make the final coarse approach.

## Choosing a Motion Primitive

Do not use attach between a verified Pick and its corresponding Place in the
active embodiment profile's default Pick-to-Place chain. This prohibition is
independent of task ID, object class, destination type, and transfer distance.
Do not insert a post-grasp lift, destination localization, transport waypoint,
or pre-place alignment in the default chain. Outside an authorized exception,
return control immediately to the Place expert, which owns the learned
transport and release. Attach is allowed in that interval only for
relative-position or measured fixed-destination staging armed before Pick, one
profile-authorized verification-driven relocation after a stalled Place
rollout, or another concrete, explicitly recorded safety exception defined by
the embodiment profile. When the profile requires a fixed-destination eligibility
check, the main plan must not choose the
default direct handoff until it records either `fixed_destination_staging:
armed` or a concrete `fixed_destination_staging: unavailable` reason;
uncertainty or distance alone is not such a reason.

If the destination is a rack or stand and the active embodiment profile marks
fixture-exterior staging as required, `unavailable` never authorizes direct
Place. The main agent must obtain usable fixture bounds, arm an exterior
staging target before Pick, and complete attach staging before Place. When
measured bounds exist but a semantic entry normal does not, derive the
source-facing nearest exterior face from the initial
movable-object-to-fixture direction and stage outside that face. A valid target
must be **0.04-0.06 m outside** the measured entry plane and project inside its
usable lateral footprint. Visual evidence that the object is merely outside,
clear of the fixture, or in open space cannot replace this metric gate. A short
outward clearance move is not staging completion. If current geometry and any
still-valid cached pre-Pick geometry cannot establish the gate, keep staging
pending and do not call Place. Missing an entry label alone is not a reason to
bypass attach.

When the profile selects Staging for Relative-Position Placement, follow its
high pre-Pick attach and verified constant-Z post-Pick transport. This explicit
route takes priority over the Direct Pick default below. Record its own
`relative_position_staging` state rather than `fixed_destination_staging`;
the rack/stand eligibility and height-normalization rules do not apply to it.

When the active embodiment profile selects Direct Pick for an
affordance-sensitive grasp, do not convert an object-location center into a low
pre-grasp target. A narrow handle, vessel rim, thin edge, concave opening, or
other view-dependent grasp region requires Pick to choose the approach side and
wrist pose. For a clearly visible, unambiguous, reachable target with clear
access, use Direct Pick on the first attempt; center coordinates alone do not
authorize attach. High staging needs the profile's relative-position placement,
disambiguation, obstruction, verified wrong-object, or confirmed no-progress
recovery trigger. If the
profile authorizes a high pre-Pick staging motion and
reliable object-top geometry plus a demonstrably clear staged path are
available, attach may stop **0.10–0.14 m above the measured object top**,
preferring **0.12 m**. This motion must remain centered or use only an offset
required by measured obstacle clearance; it must not choose the grasp side,
touch the object, or descend into the final approach. Otherwise call Pick from
the current robot state. Object-to-destination distance alone never authorizes
attach.

Separate transit clearance from the final pre-grasp endpoint. Record
`final_staging_z = measured_world_top_z + 0.12 m` (0.10–0.14 m clearance),
without extra safety-height additions or counting object half-height twice.
Infer top from center plus half-height only for world-vertical bounds, not an
untransformed local dimension of a tilted object. Higher transit waypoints
must be followed by a safe descent to the final endpoint; if unsafe or
unreachable, replan rather than declaring arrival at the transit height.
Offset XY only for an observed obstruction such as a protruding handle,
neighboring object, or completed placement, toward observed free space.
Never use a fixed left/right cup-rim offset to choose the grasp for Pick.

For no-progress recovery, first require the active profile's structured
verification gate. Pick, Push, Turn, Open, and Close require fresh evidence of
an empty gripper and a still-available target or mechanism. Place and Insert
instead require fresh evidence that the intended object remains securely held;
preserve its gripper closure throughout relocation. An uncertain grasp does not
authorize retreat, transport, opening, or release. Apply the profile's bounded
recovery once. Preserve gripper state by default and let the matching VLA skill
own contact and gripper changes. If the active profile
explicitly supports a short local Pick expert, it may instead require one
verified closed-empty reset before restaging; follow its strict open-and-verify
gate. Do not cycle repeated resets or use this recovery as authorization for
transport after a correct grasp; post-Pick transport requires a separately
armed profile staging route.

When an already-verified-held object is partly hidden by an **open-top**
receptacle during an armed Place or Insert recovery, distinguish missing visual
proof from positive danger. Occlusion of the lower object or rim gap alone is
not evidence of pinning. If current views establish an open top and show no
undercut, closed lid, deformation, fixture displacement, or other positive
snag/collision evidence, the profile may authorize a guarded vertical
extraction while preserving wrist orientation and gripper closure. This narrow
exception continues a recovery already triggered by fresh verified no progress;
it does not allow relocation from uncertainty alone.

The embodiment profile may define a narrower same-class instance
disambiguation exception. It applies only when multiple movable objects are
visually near-identical, exactly one is the current target, and its initial
support or spatial relation plus target-focused localization distinguishes it from the
distractors. In that case, attach may move the open, empty gripper through a
verified clear path to a coarse non-contact staging region roughly
**0.10–0.14 m above the measured target top**, preferring **0.12 m**. Use staged
clearance motion; do not diagonally sweep toward a low pose. Do not descend to
the object center, enter a vessel, select the grasp side, touch an object, or
close the gripper. Stop and
hand control to Pick with the original relation-bearing instruction.
Follow the profile's explicit required-target check and single focused
localization retry. Coordinates for a cabinet, plate, or distractor alone do
not authorize staging toward the intended object. Confirm actual arrival at
the measured high staging endpoint before handing off; do not use unresolved
instance ambiguity as permission for an unstaged Direct Pick fallback.
Distinguish missing measured geometry from uncertain visual identity. If the
profile's bounded localization retry lacks geometry but fresh verification
confirms target identity and its other Direct Pick fallback conditions, skip
attach and hand off to that one monitored initial Pick attempt. Mandatory
staging does not apply to this explicit exception; never invent coordinates
to satisfy it. It does not override verified wrong-object recovery.

Separately, when the profile authorizes verified wrong-object Pick recovery,
confirmed acquisition of any ineligible distractor (including a differently
colored object) requires a changed pre-grasp setup. First safely support and
release the wrong object and confirm an empty gripper. Jointly re-localize the
intended target and distractor, then complete one clear-space high staging
sequence **0.10–0.14 m above the measured target top**, preferring **0.12 m**,
before retrying Pick. Preserve completed placements. Uncertain identity alone
does not authorize release, and another eligible interchangeable target is not
a wrong pick. If target geometry or path clearance is unreliable, obtain new
observations; do not guess a waypoint or simply repeat Pick from the same
setup. Check actual arrival after each motion; a non-converged motion does not
establish staging completion. This exception never permits attach after a
verified intended-object Pick or during transport to Place.

### `move_to_pose`

Use only for coarse empty-gripper repositioning when the entire swept path is
demonstrably clear. `move_to_pose` is a goal-pose servo, not a collision-aware
motion planner: X, Y, and Z may change simultaneously while moving toward the
target pose.

Never use a single `move_to_pose` call to move directly from the current pose
to a low pre-grasp pose above a tabletop object. Even with an empty gripper,
this diagonal motion may strike the target or nearby objects.

For a tabletop pre-grasp approach, use separate `move_linear` calls:

1. Lift vertically to a safe transit height if necessary.
2. Translate in XY while keeping Z fixed at the transit height.
3. Descend vertically while keeping XY fixed.
4. Stop above the object and leave final alignment and contact to VLA.

Use `move_to_pose` only when the start-to-target region is verified to be clear,
for example when repositioning at an already safe clearance height.

```python
execute_robot_action(
    action_type="move_to_pose",
    parameters={
        "position_m": [x, y, z],
        "orientation_quat": [qx, qy, qz, qw],
        "steps": 40,
    },
    reasoning="Coarse positioning in clear space before the fine phase.",
)
```

### `move_linear`

Use when the path itself matters, especially for an empty-gripper vertical lift
or descent. Carrying an object with this primitive is exceptional and requires
the active embodiment profile's explicit safety authorization. When orientation
is omitted, the current wrist orientation is preserved.

One `move_linear` call should normally own one complete geometric leg through
verified open space. Do not mechanically split a route at a universal 0.08 m
or 0.06 m threshold and do not derive a call count from `ceil(D / L)`. A high,
collision-free empty-gripper approach may go directly to its measured
non-contact staging target. A held-object translation may use one complete
constant-height XY leg only when the active profile authorizes it and the full
object/finger/wrist swept volume and endpoint are verified clear and reachable.

Do not submit a distant endpoint through clutter, around a corner, into a
fixture, or across an unverified corridor. When clearance and transport both
change, split by geometry rather than arbitrary distance: use one vertical
clearance leg, one constant-height XY leg, and only an explicitly authorized
final short vertical adjustment. Near fixtures, obstacles, supports,
overhangs, contact, or final descent, obey the active profile's smaller
route-specific distance and cumulative limits.

Use about **25-40 path steps** and **10-15 settle steps** for an ordinary coarse
open-space leg. Use the active profile's larger careful-staging budget or
smaller contact-recovery budget where declared. After each commanded leg, read
the actual EEF pose and check useful displacement and retained grasp when
applicable. Full visual comparison belongs at route boundaries, after failed or
partial convergence, or when contact/clearance becomes uncertain; it is not
required solely because a clear leg crossed an arbitrary distance threshold.
On `did not converge`, inspect
the actual pose: accept a remaining error of at most **0.01-0.015 m** or an
already-satisfied staging relation; otherwise shorten and recompute after
useful partial motion. Negligible motion invalidates the route. Never retry the
same distant endpoint with a larger step budget.

```python
parameters={
    "position_m": [x, y, z],  # or "delta_m": [dx, dy, dz]
    "steps": 40,
    "settle_steps": 15,
}
```

### `set_gripper`

Use only when there is a clear reason to control the gripper independently.

```python
parameters={"command": "open", "steps": 30}  # or "close" / "opening_m"
```

A completed VLA phase is not by itself a reason to open the gripper. Release according to the destination type:

- For an open supporting surface, release when the object is visibly over the intended footprint and already supported or low enough to settle without a disruptive fall.
- For a basket, compartment, drawer, or other containment target, release only when the object is visibly inside the intended region, below or safely past the relevant rim, and no longer depends on the gripper to remain there.

Being near, above, or within the broad footprint of a containment target is not sufficient. If placement remains ambiguous, continue the fine VLA phase or reassess from a safer view instead of opening the gripper. Do not use an independent close as a substitute for visually guided grasp alignment when finger placement is uncertain.

Do not use `set_gripper(open)` as an unverified or repeated reset between
attempts on the same target. During an active pick or uncertain grasp, return
control to `skill: "pick"`; the pick expert owns any reopening and re-grasp
motion. A short-local-expert profile may explicitly authorize one independent
opening after fresh verification proves a closed-empty miss, the target remains
supported, and opening is contact-safe. Independent opening otherwise remains
reserved for releasing at a verified destination, disengaging a visibly wrong
object, or immediately relieving unsafe contact.

After VLA, re-read the environment. If the intended open or close is only
partial, use the matching `set_gripper` command for 5 steps. For close, first
confirm the object is between the fingers and allow its width to keep `qpos`
above zero; otherwise return to VLA. Do not add a separate lift test.

## Pose and Orientation

The commanded position is the end-effector target, not the object center. For coarse approach, aim for a nearby pre-manipulation pose rather than the final contact pose.

Preserve the current wrist orientation by default. `move_to_pose` requires an orientation, so reuse the current end-effector quaternion when available instead of inventing Euler angles. Change orientation only when the desired orientation is geometrically clear and does not belong to a view-sensitive fine manipulation phase. An explicit geometry-derived task-frame orientation required by the active embodiment profile, such as aligning the gripper opening axis with a drawer front before Close, is a valid exception; perform it only after fully disengaging from nearby contact geometry.

If approaching with attach would require guessing how the wrist or camera should face the target, leave that approach to VLA.

Thin, flat, toppled, or narrowly handled objects often require side access or a view-dependent grasp. Use attach only for a clearly useful pre-grasp region; let VLA establish the approach when choosing a reliable wrist posture would otherwise be guesswork.

## Confirming a Grasp Before Handoff

Before leaving Pick, visually confirm the object is between the fingers;
gripper position or contact alone is insufficient. A verified grasp normally
hands off directly to Place unless the profile armed a staging route before
Pick. A later profile-authorized relocation can occur only after Place has
already rolled out and structured verification proves no progress.
Relative-position staging preserves post-Pick Z. A rule-based clearance lift
is an exceptional safety motion, not a grasp test.

If the object does not follow, first determine whether the pick was merely
interrupted before closure or whether it genuinely missed. Do not open the
gripper solely because the VLA step budget ended. If the gripper remains
correctly aligned and the target is still between or immediately beneath the
fingers, preserve the current gripper state and continue the same pick phase.
After a confirmed miss or drop, re-anchor if necessary and retry the same local
pick through `skill: "pick"`. By default the Pick expert owns the gripper reset,
even when a materially different pre-grasp setup is required. If the active
profile explicitly enables a closed-empty reset for a short local expert,
execute that single open-and-verify step before restaging. Never apply it to an
uncertain grasp or while contact may remain. Use any other independent open
only to disengage a visibly wrong object or immediately relieve unsafe contact.

## Step Budget and Failed Motion Recovery

- Explicitly set `steps` for every motion action.
- Use about **20-30 steps** for coarse, collision-free motion and about **40-50 steps** for more careful geometric positioning.
- Do not request more than **100 steps** for one rule action.
- For `move_linear`, keep `steps + settle_steps <= 100` because both the path and final settling consume simulation steps.
- Do not impose a universal distance cap on a verified-clear open-space leg.
  Obey the active profile's smaller route-specific limits near fixtures,
  obstacles, contact, final descent, and recovery.
- If a target pose does not converge, do not repeat the same pose with a larger budget. Use a shorter waypoint, reduce the displacement, preserve the current orientation, or change to an appropriate `move_linear` segment.
- A failed motion does not establish that its requested target was reached. Inspect the resulting state, but do not use a failed descent as evidence that an object is seated, supported, or ready for release.

After an unsuccessful or no-progress VLA phase, do not generate speculative
`move_to_pose` or `move_linear` coordinates to re-anchor the robot. Rule-based
recovery is allowed only when a current reliable coordinate source supports the
new target and the path is clearly coarse and collision-free. The active
profile may explicitly authorize one high, non-contact relocation toward a
freshly localized cabinet, drawer, door, handle, stove control, or other fixed
mechanism after structured verification reports `not_achieved` with
`progress: none`. Such relocation must remain outside the mechanism and leave
all contact and actuation to VLA. Without that explicit profile authorization,
fixed-structure re-anchoring remains vision-guided VLA behavior. A separate
guarded final drawer-seating push may also be authorized by a profile after two
differently staged Close attempts; it requires a reliable current drawer task
frame, an empty unpinned gripper, an `almost_seated` drawer, exterior
orientation before contact, and the profile's bounded single `move_linear`
attempt.

## Approach and Transport Geometry

For any authorized attach pre-grasp, derive height from the measured object top:

`pregrasp_z = object_center_z + object_size_z / 2 + clearance`

Use approximately **0.10–0.14 m** of clearance and prefer **0.12 m**. Never
reduce clearance below **0.08 m** merely to make attach reachable; if a safe
high target is unreachable, skip attach and let VLA own the approach. For a
compact solid object, an optional horizontal backoff of roughly **0.02–0.05 m**
may be used only when measured free space supports its direction. Never choose
the backoff direction from an arbitrary world axis. Deep open bowls use the
centered high approach below instead of this generic horizontal-backoff
suggestion.

For a deep open bowl, derive clearance from the measured top of the object,
not merely from its center:

`pregrasp_z = object_center_z + object_size_z / 2 + 0.12`

Stage the end-effector at the measured bowl-center XY and approximately
**0.10–0.14 m above the bowl rim/top**, preferring **0.12 m**. Do not add a
fixed horizontal backoff for a deep bowl, and do not descend farther into the
bowl with attach. Leave the final lateral approach, rim selection, wrist adjustment, contact, and
closure to the pick expert. Use a lateral offset only when current measured
obstacle geometry clearly requires a side approach; derive its direction from
observed free space, never from an arbitrary fixed world axis. Always derive
the height from the current measured center and size rather than a remembered
absolute value from another scene.

When the active embodiment profile explicitly selects an outward-side
pre-grasp because the object will next be placed into an open drawer, that
geometry-derived shift is a valid exception to the centered bowl default. The
shift must be derived from the drawer-to-object direction and the measured
object extent, remain above the rim, and stop before contact. It is not a fixed
horizontal backoff; final rim contact and closure still belong to the Pick
expert.

If the target object is in a cluttered area, approach it by first reaching a
clear height, translating above the target, and then descending vertically to a
pre-grasp region; leave final contact to VLA.

Do not rely on a fixed absolute transit height for an explicitly authorized
safety recovery. Choose clearance from current measured geometry.

Only when the active embodiment profile has recorded a concrete safety
exception and explicitly authorized held-object rule motion, split it into
separately verified lift, horizontal translation, and lowering segments. This
is not the normal Pick-to-Place route.

For the profile's guarded open-top extraction, use position-only `move_linear`
segments in world vertical: **0.03-0.04 m per segment**, at most **2 segments**
and **0.08 m cumulative**. Preserve current XY, wrist orientation, and gripper
command. After every segment, re-read robot state and verify convergence,
retained opposing-finger capture, and whether visible clearance from the rim
improved. Continue only if there is no new positive collision, pinning,
deformation, fixture motion, or grasp-loss evidence. Once the carried object,
fingers, and wrist are visibly above/outside the rim, a separately verified
constant-height translation to the measured exact target or parent proxy is
allowed. Do not translate horizontally while the carried object may still
intersect the receptacle, and never lower with attach. A failed segment,
confirmed hazard, lost grasp, or exhausted two-segment limit without improved
clearance ends this extraction route; it does not license a guessed waypoint.

Other empty-gripper motion through demonstrably clear space may use a direct
pose target. However, tabletop pre-grasp approaches must use the staged
vertical-horizontal-vertical path above. The same lift-before-translate pattern is useful for retreating from a just-placed object without sweeping through it.

Treat objects already placed acceptably as obstacles to protect. Prefer lifting away before translating, and choose a path that does not sweep the gripper or carried object through an established task relation.

For the profile's relative-position placement route, the post-Pick constant-Z
requirement overrides the lift/translate/lower pattern above. After a verified
lift, cache current EEF Z and keep it for all `move_linear` XY transport
segments. Preserve orientation by omitting orientation parameters and keep the
gripper closed. Choose EEF destination XY from the measured reference-relative
region with clearance for the carried object's grasp offset and extent. Do not
copy an object landing coordinate as an EEF target or re-localize the held
object to compute repeated corrections. If the direct path is blocked, use a
measured same-height XY detour; if none is established, reassess without an
automatic height change. Complete one transport sequence, verify retained
grasp once, and hand off to Place for final alignment, descent, and release.
Stop if the environment reports success. This exception does not relax grasp,
reachability, non-convergence, or swept-path checks.

## Pick-to-Place Exclusion

Outside the profile's explicitly armed staging routes, after the intended
object passes the Pick verification gate, attach has no
normal role: update the PLAN pointer and call `vla_execute` with `skill:
"place"` immediately. Do not localize the destination or held object, derive a
destination waypoint, lift, translate, lower, or align with attach. Place owns
the complete continuation from the verified post-Pick state.

If the embodiment profile armed measured fixed-destination staging before
Pick, attach may perform exactly one staged held-object transport sequence to
the cached surface-above or fixture-exterior region. Preserve the gripper
command, account for the carried object's hanging extent, stop before contact,
and verify grasp preservation before immediate Place. For an exposed support,
establish measured vertical clearance before horizontal translation. For a
narrow rack or stand, prefer a staging pose outside the entry at the calibrated
post-Pick end-effector height only when that height lies in the calibrated
reachable transport band. Otherwise, at the source-side XY and through
verified free space, first use one vertical segment to lower an excessively
high wrist into that band or to lift a low wrist only enough for measured
clearance. Next translate horizontally at constant height to the cached
fixture-exterior staging region, stopping approximately **0.04–0.06 m outside**
the usable entry. Before Place, form a compact exterior pre-place pose: when
measured free space permits and the remaining height gap is excessive, make
one short vertical adjustment of approximately **0.03–0.06 m** at that exterior
XY. Keep the carried object's lowest point visibly clear of the fixture and
landing surface; retain the current height when that clearance is already
small. Then hand off immediately to Place. Do not combine height normalization
and horizontal transport into a diagonal sweep. For these rack/stand
`move_linear` segments, use **30–50 path steps** and **15–25 settle steps**. Do
not derive end-effector height from fixture-top height plus the object's full
hanging length, do not attempt to clear the entire fixture vertically, and do
not issue an extreme-height target outside the calibrated reachable workspace.
Never localize the held object, subtract a newly estimated held-object center
from a destination center, move to the fixture center, enter a narrow rack or
container, or release with attach.

When the active profile requires this route for a held bowl or wine bottle,
`fixed_destination_staging: required` counts as arming before Pick. Destination
geometry should be cached after preceding fixture-changing phases and before
Pick when possible; it may be freshly measured after verified Pick when the
fixed destination remains visible. For an exposed surface or open receptacle,
stage above its usable center at a verified-clear transport height, with EEF Z
at least `destination_top_z + 0.12 m`. A final vertical adjustment is permitted
only when the carried object's lowest point remains visibly **0.03-0.05 m**
above the landing surface or rim. For rack/stand placement, retain the exterior
entry rule above. In all cases use separate lift, constant-height translation,
and optional vertical-adjustment segments; never make a diagonal carried-object
sweep. Successful staging is mandatory before Place for these object classes.

For a required rack or stand route, successful fixture-exterior staging is a
precondition for invoking Place. If one segment does not converge, inspect the
actual resulting pose and use at most one materially different, bounded
exterior route supported by the cached fixture bounds. Do not replace failed or
unresolved staging with direct Place.

If the embodiment profile explicitly authorizes another held-object safety
exception, perform only the bounded motion it describes, re-read state
afterward, and hand off to Place once that exception's completion conditions
are met.

The LIBERO stalled-place recovery is one such bounded exception. Follow the
profile's local outward-retreat test after verified repeated no progress and
visible retained grasp. Partial support at the entrance does not negate a
verified opposing-finger capture. Do not demand a fully unsupported object,
but do not infer retention from contact or occlusion alone. Use measured local
entrance geometry or a documented clear approach segment validated in current
views. The post-Pick anchor is a candidate reference and may already be too
close to the entrance. Follow the profile's segment size, count, and cumulative
distance limits for position-only `move_linear`, preserving orientation and
gripper command. Inspect after each segment; continue only after convergence,
retained grasp, and visible clearance improvement, with a clear next segment.
Neither reaching the anchor nor opening a small gap completes recovery: require
the object, fingers, and wrist outside with enough free space to re-approach.
Continuing beyond a nearby anchor requires a grounded outward direction and
current path clearance within the same recovery allowance. If that space is
not established within the allowance, reassess; otherwise hand off to one
fresh Place attempt for alignment and insertion from exterior free space. Missing
whole-fixture segmentation does not block a grounded clear local exit, but
unknown exit geometry or visible collision does. For a dropped target and
blocked empty gripper, use only the profile's explicit disengagement branch
before Pick. Never repeat the recovery allowance for the same subgoal.

## Contact Recovery

Do not use attach as a pusher to nudge an ungrasped object into its final task relation. This includes pushing with an open gripper, a closed-but-empty gripper, or an unverified grasp. Such contact is especially risky near container rims, stove edges, and objects already placed correctly.

If an object is dropped, tipped, or released outside its target, re-anchor for a new visually guided grasp or placement attempt. After two attach motions fail to improve the same recovery state, stop constructing nearby contact waypoints and change the setup or action family.

## Key Principles

- Use attach to support VLA, not to replace fine visual manipulation.
- Preserve wrist orientation unless there is a clear geometric reason to change it.
- Stop at a useful pre-manipulation region rather than forcing a final contact pose.
- Confirm the intended object is visibly secured before handing off to Place.
- Set a moderate explicit step budget and change the motion plan after non-convergence.
- Use held-object rule motion only for an explicitly armed profile staging route
  or an explicitly authorized safety exception.
- Release on an open surface only when landing is controlled; release into a containment target only after the object is visibly inside and past the relevant rim.
- Do not recover final placement by pushing an ungrasped object with attach.
