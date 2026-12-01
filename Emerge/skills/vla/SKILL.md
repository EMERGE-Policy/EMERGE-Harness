---
name: vla
description: Use the pi0.5 Vision-Language-Action policy for visually guided, contact-rich manipulation when the target is visible and adaptive alignment, grasping, placing, insertion, or articulated interaction is needed.
metadata: {"Emerge":{"always":true}}
---

# vla — Vision-Guided Manipulation

Use `vla_execute` for fine manipulation that benefits from continuous visual correction. It may perform a local phase after attach has approached the target, or handle the approach itself when wrist pose, camera view, and contact direction must adapt together.

## Before Execution

Identify the current manipulation target and intended local change. Treat the
complete task only as context; do not use it as the current VLA instruction.
Preserve already acceptable task relations when continuing a multi-object task.

Use VLA when the target is visible and the next phase involves adaptive alignment or contact. If the end-effector is far from an ordinary object and no pose-sensitive interaction is required, use attach for the coarse approach first.

### Phase-Local Instructions

Every `vla_execute` instruction must describe exactly the next unfinished
visual-contact phase, even when the current PLAN subgoal combines grasp,
transport, and placement. Never copy the Mission, mention a later object, or
combine grasp and final placement in one instruction.

Every call must set `skill` to an adapter advertised by the loaded bank service
and mapped in the active EMBODIED.md `vla-skills` block. This field selects the
LoRA; the natural-language instruction does not select the adapter. The profile
block is authoritative for routing and local completion criteria; the existing
Pick/Place/Turn/Open/Close guidance below remains applicable to those skills.
`semantic_skill` controls the local completion criterion and defaults to
`skill`, so calls with matching semantic and bank names may omit it.

Keep it to one short imperative sentence: include only the current action,
active object, and destination when needed. Omit reasoning, observations,
coordinates, progress history, and later steps.

- Grasp phase: `grasp the second moka pot`.
- Placement phase: `place the second moka pot on the stove`.

For skill-specialized LIBERO placement, prefer the exact short grammar used by
the local training annotations:

- open container: `place <object> into <container>`
- supporting surface: `place <object> on <surface>`

Do not add `held`, visual attributes, recovery history, or approach geometry
unless that wording is part of the demonstrated local instruction. In
particular, for `put the cream cheese in the bowl`, send exactly
`place the cream cheese into the bowl` with `skill: "place"`.

### Semantic Skill Invariance

Derive the current action semantics from the original mission and the active
PLAN relation, never from the outcome of the previous attempt. Once the active
phase has been classified, retries may change the approach, pose, or execution
budget, but they must not silently change its verb or completion criterion.

- A failed or incomplete grasp remains a `pick` phase.
- A failed or incomplete placement remains a `place` phase with the same source
  object, destination, and requested relation.
- Instructions such as put, place, insert, or transfer an object into, onto,
  left of, or right of a destination require a verified grasp before the
  configured placement/insertion skill. Use a separate Insert skill when
  defined by the active profile; otherwise follow its existing Place route.
  Proximity to the same support surface does not turn these phases into pushing.
- Use `semantic_skill: "push"` or `semantic_skill: "slide"` only when the
  original task or active PLAN entry explicitly requests that surface-contact
  behavior. Never select it as a fallback because Pick or Place failed.
- Before every retry, compare `skill`, `semantic_skill`, the local instruction,
  target identity, and destination against the active PLAN entry. Reject and
  reconstruct the call if any of those fields changes the requested relation.

### Push and Slide Routing

Use the active profile's `bank_skill` mapping for these behaviors. A profile
for the legacy bank maps them to Pick; a profile for an independent Push expert
must map Push to `push`. Preserve their actual semantics in either case:

- Set `skill` to the configured bank name (legacy example: `"pick"`).
- Set `semantic_skill: "push"` or `semantic_skill: "slide"` so monitoring uses
  surface displacement rather than grasp-and-lift as its completion condition.
- Keep the local instruction as `push ...` or `slide ...`. Never rewrite it as
  `pick up ...` because the demonstrations use an open gripper and surface
  contact rather than a grasp.
- Do not enter this route as recovery for a Pick or Place phase. Surface
  displacement observed after a failed attempt is not permission to reinterpret
  the mission as Push or Slide.
- A completed push or slide returns control to the router. It does not create a
  held-object state and must not transition directly into transport or place.

A single continuous articulated phase may include its visual approach, contact,
and actuation, such as `open the top drawer`, but it must not absorb a later
object-manipulation phase.

For a later object in a multi-object task, omit every already completed movable
object from the VLA instruction. During grasping, name only the active movable
object and the local grasp intent. During placement, name only the held active
object, its current destination, and the release intent. Do not restate the
complete task to remind VLA of prior progress: each VLA call starts from the
current observation and may otherwise restart with the first named object.

## Step Budget

`step` is an execution budget, not an estimate that the requested semantic
action will be finished within that many steps. A `step_completed` result means
only that the budget was consumed; it does not establish semantic success.

### Pick Step Budgets

- After a useful high, non-contact attach pre-grasp approach, use about **50–70
  steps** for the initial `pick` call. Prefer **60 steps** for an ordinary
  grasp so Pick retains enough budget for final descent, alignment, closure,
  and lift.
- After every pick chunk, re-read the robot state and verify whether the target
  is visibly secured, unsupported, and lifted.
- If the gripper is correctly approaching or aligned with the intended object
  but the grasp has not yet reached closure and lift, continue the same `pick`
  phase for **20–30 additional steps** without reopening the gripper.
- `step_completed` only means that the execution budget was exhausted. It does
  not mean that the pick attempt failed.
- During an active, still-progressing pick phase, do not call
  `set_gripper(open)` merely because a pick call returned `step_completed` or
  because closure and lift are not yet complete. Preserve the current gripper
  state and continue the same phase when the target may still be engaged.
- After a **confirmed closed-empty miss**, follow the active embodiment
  profile. The default remains expert-owned reset: re-anchor if necessary and
  retry `skill: "pick"` with the same local target instruction. A profile for a
  short local Pick expert may explicitly authorize one independent
  `set_gripper(open)` before re-staging, because such an expert may have been
  trained only from an already-open local pre-grasp state. Use that exception
  only when fresh verification proves that the intended target is still
  supported, no object is held, the fingers are closed, and opening will not
  release, drag, pinch, or snag anything. Re-read robot state and verify the
  empty open gripper before moving to the new pre-grasp pose.
- Outside an explicit profile authorization, independent opening during pick
  recovery remains reserved for disengaging a visibly wrong object or
  immediately relieving unsafe contact. It is not a routine reset between
  attempts on the same target.
- If the intended object remains correctly located between or immediately
  beneath the fingers and visible progress is being made, preserve the current
  gripper state and continue the same local pick instruction.
- Do not issue repeated 30–70 step pick calls without verification and a
  materially changed reason.
- Do not repeatedly issue long pick calls after confirmed no progress. After
  high attach staging, a single 50–70 step continuous pick call is preferred
  over several short calls that repeatedly reset the approach.
- After two consecutive no-progress chunks, use fresh verification to
  distinguish an empty-gripper miss from an uncertain or completed grasp.
  Only a confirmed empty gripper and supported target permit the profile's
  one high restaging recovery. Do not retreat or open merely because grasp
  verification is uncertain. Preserve visible progress; a correct verified
  lift proceeds to Place. If the restaged retry fails, reassess rather than
  repeating the same reset cycle.
- As soon as the target is verified as securely grasped and lifted, stop using
  the Pick expert and enter the Place phase. Normally call Place immediately;
  if the embodiment profile armed relative-position or measured
  fixed-destination staging before Pick, execute that one bounded non-contact
  staging sequence first. Place
  always owns final destination approach, alignment, contact, and release.
- When the LIBERO seven-skill full-phase profile identifies the held object as
  a bowl or wine bottle, its fixed-destination stage is **required**, not
  optional. The Main Line must already contain the staging milestone. After the
  secure-lift gate, preserve wrist orientation and gripper closure, complete
  the profile's segmented measured attach route, verify retained grasp and
  non-contact arrival, then invoke Place with the unchanged atomic destination
  instruction. Do not call Place directly from the post-Pick pose and do not
  use attach for final descent, contact, or release.
- If a pick attempt misses, re-anchor or change the approach setup instead of
  allowing the pick expert to continue into unrelated scene-level motion.
- When the active embodiment profile selects relative-position placement
  staging, complete its high pre-Pick attach before invoking Pick, even for
  an affordance-sensitive target. After verified lift, complete its single
  constant-Z XY transport before Place. Preserve orientation and gripper
  closure; this route does not authorize a post-Pick lift or descent. Apply
  it only to the destination relation selected by the profile, not a source
  identity or a left/right receptacle name.
- When the active embodiment profile selects Direct Pick for an
  affordance-sensitive grasp or another visible target in the normal VLA
  workspace, Pick also owns the visual approach. Use about
  **50–70 steps** for that initial direct Pick call and prefer **60 steps**.
  Verify immediately afterward; only visible incomplete approach, alignment,
  closure, or lift progress authorizes the normal **20–30 step** continuation.
  Do not front-load a 90–100 step budget merely because Pick also owns the
  visual approach.
- A clearly visible and locally reachable vessel or handled object with an
  observed rim, opening, handle, side wall, or narrow edge is normally a Direct
  Pick target. With clear access and unambiguous identity, its first attempt
  goes directly to Pick even when center coordinates are available. High
  staging needs profile-authorized relative-position placement, disambiguation,
  obstruction, confirmed wrong-object, or confirmed no-progress trigger as well
  as reliable geometry.
  Never approach a low object-center target;
  Pick must still own grasp-side choice, final descent, contact, and closure.
- Select between Direct Pick and the profile's one authorized high staging
  motion independently of the later transport distance. Use high staging only
  from reliable measured object-top geometry and a demonstrably clear path.
  Use the profile's final top-relative clearance, normally 0.12 m; do not add
  transit-height margins or fixed rim offsets. Unresolved recovery geometry
  calls for new observation, not blind repetition of the same failed Pick.
  Never insert rule motion
  merely because the eventual destination is farther away.
- Apply the active embodiment profile's same-class disambiguation exception
  when multiple movable objects are near-identical and only their initial
  support or spatial relation identifies the current target. After reliable
  target-focused localization, attach may stage the empty gripper non-contact above the
  selected instance before Pick. Preserve the relation-bearing local
  instruction; Pick still owns final alignment, contact, closure, and lift.
  For this exception, require the grasp target explicitly with
  `required_targets` in `delegate_subagent`; reference-only localization is not
  target success. Follow the profile's single focused retry for a missing
  target and verify actual arrival when staging is used. Missing metric
  geometry is not necessarily unresolved visual identity: after the bounded
  localization retry, follow the profile's identity-confirmed fallback if
  fresh cross-view verification distinguishes the target, the gripper is empty,
  and the visible approach is suitable. That route allows one monitored Direct
  Pick without attach, initially 30–40 steps, with at most one 20–30 step
  continuation for verified intended-target progress. Do not stop solely for
  missing coordinates when those conditions hold. Do not fall back to Direct
  Pick while instance identity itself is unresolved, or bypass confirmed
  wrong-object recovery with this initial-attempt exception. Clear unambiguous
  targets and interchangeable eligible instances retain their normal route.
- If verification proves a wrong object was picked, including a distractor
  with different color or appearance, follow the profile's verified
  wrong-object recovery before retrying. Safely support and release the wrong
  object, confirm an empty gripper, jointly re-localize target and distractor,
  and complete the authorized high non-contact staging before Pick. Retain
  the original target description and change the physical setup. An uncertain
  identity, an incomplete lift, or selecting another eligible interchangeable
  target does not justify opening the gripper. If geometry or clearance cannot
  be established, obtain new observations instead of blindly repeating Pick.
  This wrong-object permission applies only before the retrying Pick and does
  not itself authorize attach between a verified intended-object Pick and
  Place. A separate active-profile relocation may do so only after a Place
  rollout receives structured no-progress verification.

### Place Step Budgets

- For the default Pick-to-Place handoff, call `place` immediately after the
  secure-lift gate with approximately **100–140 steps**. The active embodiment
  profile may instead authorize one relative-position or measured
  fixed-destination staging sequence planned before Pick. Follow the selected
  route's geometry and clearance gates; relative-position transport preserves
  the verified post-Pick EEF Z throughout. A profile may also authorize one
  verification-driven relocation after a Place rollout is proven stalled.
  Outside these routes, do not insert
  attach, localization, `move_to_pose`,
  `move_linear`, `set_gripper`, or another Pick call. Place owns final approach,
  alignment, contact, insertion if any, and release in both routes.
- For a narrow or pose-sensitive insertion, use approximately **120–160
  steps**. If the same Place behavior is visibly progressing but incomplete,
  allow one **20–40 step** continuation without attach or a gripper reset.
- Preserve the exact phase-local destination relation in the instruction and
  rely on the phase monitor to terminate early when it is achieved.
- Placement may include final visual alignment, controlled lowering, and
  release, but it must not begin unless the intended object is verified as held.
- Count consecutive Place calls that receive fresh `not_achieved` verification.
  If three calls show the held object at the same fixed obstruction with no
  meaningful geometric progress, do not issue a fourth identical Place call.
  Use the active embodiment profile's single stalled-place reset, then allow
  only one fresh full Place attempt. Compare previous/current views of the same
  target; repeated failure labels alone do not establish no progress. Do not
  trigger that reset while insertion advances or retained grasp is uncertain.
  During insertion, visible retained capture may coexist with fixture contact
  or partial support; the initial Pick unsupported-lift gate is not a retreat
  requirement. Contact alone is not retained capture.
- Once that reset is triggered, do not stop or substitute Pick merely because
  fixed-fixture segmentation or exact fixture extents are unavailable. Apply
  the embodiment profile's bounded local outward-retreat test. The post-Pick
  anchor is only a candidate reference: Pick may already have approached the
  fixture before successful grasp verification. Use it only with documented
  pre-contact exterior clearance, retained grasp, and unchanged fixture
  configuration. Follow the profile's checked short segments and cumulative
  limits; do not require vision to re-prove a calibrated vector's axis sign.
  Reaching the anchor or opening a small gap does not complete the reset:
  require the object, fingers, and wrist to be outside with room to re-approach.
  If the anchor is too close, the profile permits continuing outward with
  grounded geometry and a clear next segment. Keep closure and orientation
  during disengagement; retry Place only after this re-approach space is
  established, not merely because the retreat allowance has been reached.
  If the target dropped and the empty gripper is blocked, use the profile's
  empty-gripper disengagement branch before reacquisition, not repeated Pick
  against a fixture or arbitrary Open/Close calls.

### Articulated-Mechanism Step Budgets

An articulated-mechanism instruction must describe exactly one routed skill
phase, such as opening one drawer or closing one microwave door. The selected
LoRA adapter remains active for the entire `vla_execute` call, so do not use an
excessively long call that delays routing to the next skill.

- After the mechanism is visible and locally reachable, use about
  **60–100 steps** for the initial `open` or `close` call.
- After every call, verify the mechanism state before invoking the same expert
  again.
- Do not use a Close or Place LoRA as a generic empty-gripper retreat controller
  by changing its instruction to "withdraw", "move away", or "move higher".
  Use the active profile's bounded, geometry-grounded position-only
  `move_linear` egress/re-staging instead. Keep the expert instruction local to
  its trained manipulation skill. Before a re-staged Close retry, verify actual
  EEF displacement and fresh visual clearance; a completed command or elapsed
  step budget alone does not establish disengagement. Missing geometry or a
  blocked retreat must not be bypassed with a VLA withdrawal instruction.
- For a drawer close immediately following placement, do not call the close
  expert until the empty end effector and wrist have retreated outward through
  the opening and are visibly clear of the drawer front, handle, rim, and
  cabinet overhang. A blind vertical lift is not a valid egress while the arm
  remains under the fixture. After reaching free space, apply the
  drawer-relative pre-close alignment required by the active embodiment
  profile. Align the gripper opening axis with the drawer-front edge or handle
  long axis and keep the tool approach axis approximately normal to the
  drawer-bottom plane. Do not use a fixed world-frame Euler angle or carry an
  arbitrary post-placement wrist pose into drawer close.
- If a door or drawer is already engaged and moving but has not reached the
  required state, normally use a **30–60 step** continuation. For a drawer
  close following placement, allow at most one shorter **20–30 step** seating
  continuation, and only when the specifically requested drawer is currently
  almost seated and the gripper remains in visibly clear contact with that
  same drawer. Do not require temporal progress comparison when only the
  current observation is available.
- If the requested drawer remains substantially open, or the wrist, fingers,
  or forearm appear pinned against surrounding geometry, classify the contact
  pose as blocked. Do not repeat `close` from the same pose. Disengage outward
  through visible free space and choose a materially different exterior
  staging position before retrying one phase-local `close` call. Preserve the
  current wrist orientation by default and let the Close expert establish
  contact. Insert a separate orientation change only when current observations
  explicitly attribute the blockage to wrist orientation and a reliable
  current drawer task frame is available; never use a fixed Euler angle or
  invent an orientation after localization failed. Preserve an object already
  placed correctly inside the drawer, and never route this recovery through
  the Pick or Place expert.
- After exactly two differently staged `close` attempts, if the requested
  drawer is still only `almost_seated`, the active embodiment profile may
  authorize one guarded rule-based linear seating push. Follow all of that
  profile's identity, geometry, clearance, orientation, displacement, and
  single-attempt gates. This exception is forbidden for a substantially open
  drawer, uncertain drawer identity, pinned contact, or an occupied gripper.
- As soon as the drawer or door is visibly open or closed enough for the
  current phase, stop that expert and return control to the router.
- For a requested drawer close, a small but consistently visible opening gap,
  projecting front edge, or front-to-frame offset is `almost_seated`, not
  closed. If Place produced that state before the planned Close phase, route to
  `close` instead of Open: use **20–30 steps** when useful contact already
  exists, or **40–60 steps** from a clear drawer-relative exterior staging pose
  when the Close expert must first establish contact.
- If global task success remains false after the requested mechanism is
  visibly flush and closed, passively check the object-containment or other
  task relation. Occluded contents or an `uncertain` verification result alone
  must not trigger `skill: "open"` merely to obtain a better view. Reopen only
  with affirmative evidence that the requested relation failed and the object
  must be reacquired; never transfer the close attempt to an adjacent drawer or
  handle.
- Do not allow an `open` or `close` expert to continue into grasping,
  transporting, or placing an object.
- Do not use **220–300 steps in one uninterrupted call** unless a reliable
  phase-specific monitor is enabled and can terminate the call immediately
  when the requested mechanism state is reached.

`step_completed` means only that the requested budget was exhausted and control returned. It does not mean that the grasp, placement, insertion, or full task is complete. `goal_reached` is the explicit task-success result.

Execution stops when any of the following occurs:

- The step budget is exhausted.
- The environment ends.
- The task goal is reached earlier.

### Pick-to-Place Transition Gate

Treat grasp verification as a hard phase-transition gate. This gate applies
only when `semantic_skill` is `pick`; it does not apply to `push` or `slide`.

- Advance from `pick` to transport or `place` only when task verification
  returns `outcome: "achieved"` and the intended target object's identity is
  explicitly verified. The target must also be directly visible as secured by
  the gripper, unsupported by its source surface, and lifted with a clear gap.
- Determine required identity from the original mission. For interchangeable
  same-class targets sharing one destination, verify that the held object is
  an eligible unfinished target; do not add an initial front/rear provenance
  requirement. Preserve completed placements and count distinct objects.
  Instance-specific source or destination assignments still require strict
  identity verification. This exception does not relax the secure-lift gate.
- Fingers touching, surrounding, or closing around a target that still rests
  on its source establish only contact or alignment. They never complete the
  pick gate, even if a narrower contact-verification request returns
  `outcome: "achieved"`.
- `outcome: "uncertain"`, any required target-identity predicate with value
  `null`, an occluded target-to-support boundary, or visible evidence that the
  gripper is empty means the pick has not been established.
- In those cases, do not mark the pick subgoal complete, do not transport, and
  do not call `skill: "place"`. Re-anchor on the original target and continue
  or retry `skill: "pick"`. Do not independently open on uncertain holding or
  incomplete contact evidence. Only an active-profile closed-empty reset may
  open once after the strict verification gate above; otherwise the Pick expert
  owns any gripper reset needed for the retry.
- A completed VLA step budget is not evidence of grasp success.
- If the gripper remains nearly fully open and no target is visibly held,
  treat the grasp as unverified.

After every VLA chunk, reassess the visible state and choose one of these transitions:

1. **Continue VLA** only while the same local contact phase is still in progress and continuous visual correction remains useful. Do not continue VLA into a later clear-space phase merely because the preceding chunk made progress.
2. **Hand off to Place** when a Pick is securely verified. Normally call the
   Place expert immediately with the exact phase-local destination instruction.
   If and only if the active embodiment profile armed measured
   relative-position or measured fixed-destination staging before Pick,
   execute that one non-contact staging sequence, verify the grasp is preserved,
   and then call Place. After a Place rollout, the active profile's structured
   no-progress gate may separately authorize one destination relocation. Never
   localize the held object or let attach perform final alignment, contact,
   insertion, or release. A placement is not established merely because the
   object is near or above the destination.
3. **Stop and re-anchor** when VLA selects the wrong object, disturbs an already acceptable relation, loses the target, creates unsafe contact, or structured verification reports no meaningful progress. Follow the active profile's verified relocation branch, then retry the same semantic skill and atomic instruction.

Do not release an object merely because a VLA call returned `step_completed`. Do not treat a larger budget as recovery from wrong-target behavior or repeated no-progress behavior. After **two consecutive no-progress chunks** for the same target and intent, change the setup or action strategy rather than issuing the same call again.

For fixed articulated structures, recovery remains vision-guided by default.
Do not invent a contact target for `move_to_pose` or `move_linear` after an
unsuccessful VLA call. When the active profile explicitly authorizes
verification-driven relocation for the semantic skill, an
`outcome: not_achieved, progress: none` result may trigger one freshly measured
high exterior attach staging pose for the cabinet, drawer, door, handle, stove
control, or other mechanism. The rule motion must remain non-contact; the
`open`, `close`, or `turn` expert establishes all mechanism contact and
actuation. Without that exact gate, continue from a useful visible state with
VLA or stop when no safe useful action remains. The sole rule-contact exception
remains a guarded final drawer-seating push explicitly authorized by the active
profile after two differently staged Close attempts.

## Multi-Object and Long-Horizon Instructions

A full task may naturally require several VLA chunks, but each chunk remains
bound to the current PLAN subgoal. Returning at a budget boundary can occur in
the middle of one grasp or one final placement; it is not permission for one
VLA instruction to absorb later transport or next-object subgoals.

When the current object is completed, explicitly shift attention to the next target before continuing. Prefer an approach that avoids revisiting or colliding with objects already placed acceptably. If the VLA begins manipulating a completed object or a destination container instead of the intended movable object, stop and re-anchor rather than allowing a longer rollout to reinforce the mistake.

## Example

```python
execute_robot_action(
    action_type="vla_execute",
    parameters={
        "instruction": "pick up the red block",
        "skill": "pick",
        "step": 10
    },
    reasoning=(
        "The end effector is near the visible red block, and the grasp requires "
        "fine visual alignment."
    ),
)
```

For a surface-pushing task whose active profile explicitly maps Push to Pick,
the legacy shared-adapter example is below. For an independent Push bank,
replace `skill: "pick"` with the configured `skill: "push"`:

```python
execute_robot_action(
    action_type="vla_execute",
    parameters={
        "instruction": "push the plate to the front of the stove",
        "skill": "pick",
        "semantic_skill": "push",
        "step": 60,
    },
    reasoning="Use the shared pick adapter for the local surface-pushing phase.",
)
```

If this call returns `step_completed` while the correct red block remains
securely held and is still being purposefully aligned within the same Pick
phase, continue Pick. Once the grasp is securely verified, hand off directly to
Place with the phase-local destination instruction, unless the active
embodiment profile has armed relative-position or measured fixed-destination
staging; in that case, complete exactly that cached, non-contact staging sequence first and then call
Place. If another object is grasped instead, stop and re-anchor on the red
block.

When the active embodiment profile requires fixture-exterior staging for a
rack or stand, do not invoke the Place adapter until attach has completed that
staging and the grasp remains verified. Required staging consists of separate
height normalization when needed, constant-height horizontal transport to the
compact fixture-exterior pre-place region, and one short clearance-checked
exterior height adjustment when an excessive height gap remains; it is not one
diagonal move toward the fixture. A failed, unavailable, or merely uncertain
staging attempt is not permission to fall back to direct Place.
