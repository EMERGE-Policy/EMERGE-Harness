# LIBERO-Plus Seven-Skill Full-Phase MuJoCo Embodiment — Pick-Attach Recovery Variant

Driver: `libero_mujoco`

This profile is for the seven-expert LoRA bank trained from the no-gap,
full-phase LIBERO annotations. It must not be used with the older local-entry
experts. Each expert owns every control frame in its semantic phase, including
the coarse approach or transport that precedes contact. The nominal exceptions
are one optional measured high non-contact source-staging route
before Pick, one explicitly armed relative-position staging route, and required
measured post-Pick destination staging when the object being placed is a bowl
or wine bottle, except for the explicit open-drawer bowl direct-handoff route
below. A separate bounded recovery
exception applies to any skill only when structured task verification reports
that it is unfinished with no meaningful progress; it never rewinds or resets
the environment.

## Configurable VLA Skills

The loaded bank manifest determines which adapters exist. The definitions
below are the authoritative semantic-to-bank mapping. The `instruction` value
is a grammar example; replace its object and relation with the current task
while keeping the instruction atomic.

```vla-skills
{
  "version": 1,
  "skills": {
    "pick": {
      "bank_skill": "pick",
      "purpose": "Approach, grasp, and securely lift the intended movable object from the current episode or previous-phase state.",
      "preconditions": "The target identity is established, the gripper is empty, and the requested object is available to grasp. Direct Pick is valid from a normal clear entry. One measured high non-contact source-staging attach is also valid before a fresh Pick when target geometry is reliable, the gripper is verified empty and open, the route is clear, and the current EEF is not already in a useful local Pick entry.",
      "instruction": "pick up the target object",
      "completion": "The named object is securely held between the gripper fingers, is no longer supported by its original surface, and has visible lift clearance. Contact, dragging, or an empty closed gripper does not count.",
      "recovery": "Run Pick first for 60 steps and verify immediately. If the object is securely lifted, advance to the next phase without another Pick call. While fresh verification positively shows meaningful correct-target approach, engagement, gripper closure, or lift progress but the object is not yet securely lifted, continue Pick in 25-30 step chunks and verify after every chunk, up to 180 cumulative Pick steps for that attempt. When temporal progress is uncertain only because no matched pre-action view exists, the next chunk is allowed if the fresh current view positively shows the correct target, local gripper alignment or engagement, continued source support, and no wrong-object or hazardous contact. Verified progress none ends only the current Pick attempt; it does not end the Pick phase and does not authorize another Pick from the unchanged contact pose. Confirm a supported target and an empty, disengaged gripper, open the verified-empty gripper if needed, freshly localize, complete a materially changed high non-contact staging relocation, and begin another fresh 60-step Pick attempt. If the fingers remain at the supported target and empty-versus-held cannot be resolved, use the single vertical Pick deadlock escape defined below before deciding whether to open or retry. Repeat this attempt-reset-restage cycle until secure lift, an affirmative unrecoverable hazard, or the episode action/time budget. Never open or laterally relocate when holding or snag state is uncertain."
    },
    "place": {
      "bank_skill": "place",
      "purpose": "Transport the held object from the post-Pick state to an ordinary destination, align it, lower it, release it, and settle the phase.",
      "preconditions": "The intended object is securely held and the requested ordinary destination or spatial relation is identified.",
      "instruction": "place the target object in the destination",
      "completion": "The intended object has been released and is stably supported by, on, or inside the requested destination or relation. Hovering, an outside drop, or a still-held object does not count.",
      "recovery": "If verification reports meaningful placement progress, continue Place. When Place has reached a positively verified release-ready pose inside an open-top container but remains closed and still holds the intended object, use the single open-container release deadlock escape defined below. For verified no progress before a release-ready pose, use one bounded relocation-and-rerun cycle. At a front- or side-opening fixture, prefer the grounded outward-retreat recovery below; it does not require whole-fixture segmentation when a valid exterior anchor or documented approach direction exists."
    },
    "push": {
      "bank_skill": "push",
      "purpose": "Approach the plate from the current episode state, establish contact, and push it along its support to the requested relation.",
      "preconditions": "The task explicitly requests pushing the plate to the front of the flat stove and the gripper is empty. No local pre-push pose is required.",
      "instruction": "push the plate to the front of the flat stove",
      "completion": "The plate has moved along its support to the requested region in front of the flat stove. Grasping, lifting, or merely touching the plate does not count.",
      "recovery": "Continue Push only while verification reports meaningful progress. If it reports unfinished with no progress and confirms an empty gripper, freshly localize the plate, perform one high non-contact attach relocation, and rerun Push without changing semantics."
    },
    "insert": {
      "bank_skill": "insert",
      "purpose": "Transport the held book from the immediate post-Pick state to the caddy, align it with the requested narrow compartment, insert it, release it, and settle the phase.",
      "preconditions": "The intended book is securely held and the requested caddy compartment is identified. A local entrance pose is not required.",
      "instruction": "insert the black book into the back compartment of the desk caddy",
      "completion": "The book is released and stably seated inside the requested narrow caddy compartment. Hovering at the entrance, contact with the rim, an outside drop, or a still-held book does not count.",
      "recovery": "If verification reports meaningful insertion progress, continue Insert. For verified no progress, use one bounded relocation-and-rerun cycle; a stalled compartment entrance may use the grounded outward-retreat recovery below before a fresh Insert attempt."
    },
    "turn": {
      "bank_skill": "turn",
      "purpose": "Approach the correct stove control from the current episode state, engage it, turn the stove on, and release it.",
      "preconditions": "The task requests turning on the stove and the correct control is identified. A local pre-turn pose is not required.",
      "instruction": "turn on the stove",
      "completion": "The requested stove is visibly on or its control has visibly reached the requested state.",
      "recovery": "Continue Turn only while verification reports meaningful progress. If it reports unfinished with no progress and confirms an empty gripper, freshly localize the requested stove control, perform one high non-contact attach relocation, and rerun Turn without changing semantics."
    },
    "open": {
      "bank_skill": "open",
      "purpose": "Approach the requested drawer from the current episode state, engage it, open it, and finish the phase.",
      "preconditions": "Opening is requested and the exact top or middle drawer is identified. A local handle-entry pose is not required.",
      "instruction": "open the top drawer of the wooden cabinet",
      "completion": "The named drawer is visibly in the requested open state with usable access for the next phase.",
      "recovery": "Continue Open only while verification reports meaningful progress. If it reports unfinished with no progress and confirms an empty gripper, freshly localize the requested drawer mechanism, perform one high non-contact attach relocation, and rerun Open without changing semantics."
    },
    "close": {
      "bank_skill": "close",
      "purpose": "Approach the requested drawer or microwave from the immediate previous-phase state, close it, and finish the phase.",
      "preconditions": "The required contents have been placed, closure is requested, and the correct mechanism is identified. A local exterior contact pose is not required.",
      "instruction": "close the requested drawer or microwave",
      "completion": "The named mechanism is visibly closed with no meaningful remaining opening.",
      "recovery": "Continue Close only while verification reports meaningful progress. If it reports unfinished with no progress and confirms an empty gripper, freshly localize the requested drawer or microwave mechanism, perform one high non-contact attach relocation, and rerun Close without changing semantics."
    }
  }
}
```

The embodiment uses a Panda robot controlled by LIBERO / robosuite `OSC_POSE`
at 20 Hz. Poses use metres and world-frame XYZW quaternions.

## Main-Agent Visual Observation Scope

Do not call the main agent's `observe_scene` again for ordinary state reads,
PLAN progress-only updates, summaries of evidence already present in context,
or post-action checks of the official success value. Use the fresh
`ROBOT_STATE.md` for state and official-success checks, and reuse existing
evidence when the scene has not changed. This restriction does not replace the
planning skill's required observation before `new_mission` or `replan`, and it
does not restrict the independent observations owned by `object_location`,
`task_verification`, or the Visual Monitor.

## Training-Distribution Contract

The training annotation uses closed frame intervals with no unlabelled gaps:

- the first skill starts at frame `0`;
- every later skill starts at `previous.end_frame + 1`;
- the last skill ends at `total_frames - 1`;
- the whole episode is assigned to exactly one skill at every frame.

Consequently, a skill is not a contact-local controller. Initial Pick, Open,
Turn, and Push include the approach from the normal LIBERO reset state. Later
Pick starts exactly where Place, Open, or Turn ended. Place and Insert start
exactly where Pick ended and include the complete held-object transport. Close
starts exactly where Place ended.

Nominal execution must preserve these boundaries. Except for the optional
measured pre-Pick source-staging rule, the explicitly armed relative-position staging route,
the required bowl/wine-bottle destination staging rule, and the verified
no-progress recovery rules below, do not call `attach`,
`move_to_pose`, `move_linear`, or `set_gripper` before a skill or between two
skills. Such motion changes the expert's input distribution and invalidates the
demonstrated handoff. `object_location` and
`task_verification` may be used for observation and semantic checking because
they do not control the robot.

## Moka-Pot VLA-Only Override

For a mission whose movable targets are moka pots, including `put both moka
pots on the stove`, use only `vla_execute` for robot control. Observation-only
`object_location` and `task_verification` remain allowed. This override takes
priority over conditional pre-Pick staging, cross-skill staging, generic
verified-no-progress relocation, and the confirmed closed-empty reset: do not
call `attach`, `move_to_pose`, `move_linear`, or `set_gripper` during a moka-pot
phase.

A placement-only moka-pot mission contains one VLA-only `Pick -> Place` cycle
per unfinished pot. Do not infer a Turn phase merely because the destination is
a stove. After one pot is positively placed, protect it, select a distinct
unfinished pot, and begin the next Pick directly. The two pots are
interchangeable when both have the same stove destination; after a positive
secure lift, bind the active target to the physical pot actually held.

Moka Pick uses the global Pick schedule below: start with **60 steps**, then
use progress-backed **25-30 step** chunks with verification after every chunk,
up to **180 cumulative Pick steps per attempt**. Because this route is
VLA-only, `progress: none`, hazardous contact, or the exhausted per-attempt
limit never arms geometric recovery. Verified no progress ends the current
attempt but not the Pick phase. A fresh VLA-only Pick attempt is permitted when
fresh verification positively establishes that the active pot remains
source-supported and recoverable, the gripper holds no object and is not
snagged or pinned, and another eligible pot has not already become the active
held instance. Repeat bounded fresh attempts until secure lift, an affirmative
unrecoverable hazard, or the episode action/time budget. The Pick expert owns
any needed opening, re-approach, closure, and lift; do not call `set_gripper` or
any geometric action. Do not start a retry while held/empty state or contact
safety is uncertain.

For the initial Place attempt, call Place with **120 steps**. If placement is
unfinished but still making coherent progress, allow one **20-step**
continuation, for **140 cumulative initial Place steps per pot**. Transition to
the next pot only after the current pot is positively released and supported on
the stove.

### Moka VLA-Only Failure Recovery

Exhausting the initial 140 Place steps is not by itself permission to stop.
When official success remains false, obtain fresh current-state verification
and keep the active physical pot binding:

1. If the active pot remains positively retained between opposing fingers and
   there is no affirmative pinning, deformation, unrecoverable collision, or
   grasp loss, record one VLA-only Place recovery and call the same Place expert
   again for **120 steps** with the unchanged canonical local instruction. The
   Place expert owns withdrawal, obstacle avoidance, selection of an unoccupied
   stove region, renewed approach, release, and settling. Do not use attach or
   manually open the gripper. If that recovery is unfinished but shows
   meaningful progress, permit one final **20-step** continuation.
2. A previously placed pot is protected state. If it has tipped or moved but is
   still stove-supported, treat its current extent as an obstacle and require
   the recovery Place rollout to use the remaining free stove region. Do not
   mark it unfinished, re-pick it, or switch the active target while the second
   pot is still held.
3. If the active pot was released outside the goal and fresh verification shows
   it is recoverable, source-supported, and the gripper is empty and safely
   disengaged, run a fresh VLA-only `Pick -> Place` recovery cycle for that same
   physical pot. Its Pick phase follows the repeatable global Pick-attempt
   schedule until lift, hazard, or episode-budget exhaustion; the single-retry
   limit applies only to the recovered Place phase. Place receives its initial
   120+20 budget followed, if needed and safely authorized, by the one Place
   recovery attempt above.
4. If retention or contact safety is uncertain only because comparison views
   are missing, obtain fresh observation rather than stopping or opening the
   gripper. Stop only on affirmative unrecoverable hazard, exhausted overall
   action budget, or failure after the single bounded VLA-only **Place** recovery
   attempt; a Pick `progress: none` result alone is never this terminal case.

There is at most one fresh VLA-only Place recovery attempt per active pot. Its
budget is **120 + optional 20 steps**, separate from the initial 140-step Place
attempt. Evaluator feedback must resume this recorded recovery state rather
than treating the exhausted initial budget as a terminal condition.

The global Pick schedule applies unchanged to moka-pot targets: start with
**60 steps**, use only progress-backed **25-30 step** continuations, and cap
each attempt at **180 cumulative steps**. Only the **120-140 step moka Place
budget** remains route-specific.

## Geometry-Leg Rule-Based Linear Motion

Use the earlier high-success attach convention: one `move_linear` call owns one
complete, meaningful geometric leg through verified open space. Do **not**
mechanically subdivide every route at 0.08 m or 0.06 m, and do not derive a
segment count from `ceil(D / L)`.

- A high, collision-free empty-gripper approach may go directly to its measured
  non-contact staging target when the complete leg is verified clear and the
  endpoint is reachable.
- A held-object translation may use one complete constant-height XY leg when
  the complete object/finger/wrist swept volume and destination-exterior
  corridor are verified clear.
- When clearance and transport must both change, keep the old geometric
  decomposition: one vertical clearance leg, one constant-height XY leg, and
  only an explicitly authorized final short vertical adjustment. Never combine
  these into a long diagonal lift/translation/descent through clutter.
- Near a fixture, obstacle, support, overhang, contact, or final descent, obey
  the smaller route-specific distance and cumulative limits below. Those short
  limits are recovery/contact safeguards, not global attach limits.

For an ordinary coarse open-space leg, use about **25-40 path steps** and
**10-15 settle steps**. Use the route-specific **30-50 path / 15-25 settle**
budget for careful rack/stand staging and **20-30 path / 5-10 settle** for the
explicit short contact-recovery routes below. After each commanded leg, re-read
the actual EEF pose and verify useful displacement plus retained grasp when
applicable. Full visual comparison is required at a route boundary, on failed
or partial convergence, or when contact/clearance becomes uncertain; it need
not be inserted solely because an otherwise clear geometric leg crossed an
arbitrary distance threshold.

`did not converge` is not proof of zero motion: inspect the resulting EEF pose.
Accept functional arrival when the remaining position error is at most
**0.01-0.015 m** or the route's staging geometry is already satisfied. If
useful partial motion occurred, recompute the remaining leg. If negligible
motion occurred, invalidate that route and reassess geometry; never repeat the
same endpoint with a larger step budget.

## Staging for Relative-Position Placement

When a movable object must be placed on an open support to the left or right
of a named reference object, use this route for that object:

```text
localize source, reference, destination region, and obstacles
-> optionally stage above the source when the pre-Pick geometry gates hold
-> Pick -> verify secure lift
-> constant-Z position-only move_linear -> destination vertical approach
-> Place
```

This route does not apply merely because left/right identifies the source or a
named receptacle such as the left plate. It applies only when left/right is the
requested final spatial relation beside a reference object. When its source
attach is triggered, that route satisfies the conditional source-staging rule
below, including when this object's Pick follows an earlier Place; do not add a
second pre-Pick staging route. It never
authorizes attach for final alignment, descent, contact, or release.

Use one configured task frame throughout localization, motion, and
verification:

```text
task_right_world = [0, 1, 0]
task_left_world  = [0, -1, 0]
```

Thus task right means increasing world Y relative to the named reference and
task left means decreasing world Y. This supplies only the direction. Measure
the reference, support bounds, object extent, and nearby obstacles to select a
clear destination region; do not derive a landing point from camera left/right
or use a fixed offset magnitude.

Before Pick, record `relative_position_staging: armed` in PLAN together with
the requested relation, source top, reference and support geometry,
destination region, and relevant obstacles. If those measurements are not
reliable, keep the route pending and obtain fresh observations rather than
guessing a coordinate or silently reverting to direct transport.

1. Evaluate the optional Pick-staging rule below. At a normal initial state
   with a clear unambiguous target and a useful local EEF entry, omit source
   staging and call Pick directly. If staging is selected, verify the gripper empty and open, then
   use one high non-contact `move_linear` staging route above the source. Use a
   direct complete leg when the swept path is verified open; otherwise separate
   vertical clearance, constant-height translation, and final vertical approach
   only as geometry requires. Stop approximately **0.10-0.14 m** above the measured object top,
   preferring **0.12 m**. Keep source XY centered unless an observed obstacle
   requires an offset toward free space. Pick owns final approach, grasp
   alignment, closure, and lift.
2. Call Pick with the unchanged atomic instruction. Continue only after the
   intended object is positively verified between opposing fingers,
   unsupported, and lifted. Read the calibrated current EEF Z and store it as
   `relative_transport_z_m`. Do not change height before or during horizontal
   transport; the sole permitted post-transport height change is the measured
   destination vertical approach in step 5 below.
3. Choose a coarse destination EEF XY inside the measured relation region,
   accounting for the observed grasp offset and carried-object extent. Do not
   equate an object landing point with an EEF target or re-localize the held
   object to derive repeated corrections.
4. Use one position-only `move_linear` leg toward
   `[target_x, target_y, relative_transport_z_m]` when the complete
   constant-height corridor is verified clear. Omit orientation parameters,
   preserve gripper closure, and
   retain this same Z for every transport segment. Use a same-height detour
   only when measured geometry shows the direct corridor is obstructed. If no
   clear reachable same-height route is established, reassess instead of
   changing Z automatically.
5. After the destination XY is reached, approach the measured open support
   vertically at that fixed XY before calling Place. Derive the approach from
   the support top, the pre-Pick object extent, and the verified grasp offset;
   do not treat the EEF itself as the object's lower edge. Use downward
   position-only `move_linear` segments at or below **0.04 m**, preserving
   wrist orientation and gripper closure, until the carried object's lowest
   point is approximately **0.03-0.05 m above** the support. If it is already
   inside this band, omit the descent. Never contact the support, open the
   gripper, or descend below the clearance band with rule-based motion. Require
   the complete object/finger/wrist swept volume to remain clear of the named
   reference, previously completed objects, and nearby obstacles. If support
   height, grasp offset, retained capture, or vertical clearance is unresolved,
   keep destination staging pending rather than guessing a Z target.
6. Execute only one horizontal transport plus destination-approach sequence.
   After each segment, re-read robot state and check actual convergence,
   retained grasp, and clearance. Once the destination XY and approach-height
   conditions are verified, immediately call Place with the original relation
   instruction, such as `place <object> to the right of <reference>`. Place owns
   final visual alignment, the remaining short descent, release, and settling.

When the carried object is also a bowl or wine bottle, this relative-position
route satisfies its required destination-staging milestone. Do not execute a
second bowl/wine-bottle staging sequence.

## Optional High Non-Contact Source Staging Before Pick

Before each fresh Pick attempt, choose either Direct Pick or one coarse,
high, non-contact source-staging attach. Direct Pick remains preferred when
the EEF is already in a useful local entry or when reliable metric localization
is unavailable. Pre-Pick attach is permitted when all staging gates below are
satisfied and the measured move places the EEF in a materially better local
entry without performing final alignment or contact. Obtaining metric object
coordinates alone does not make attach mandatory.

The following conditions are strong reasons to choose the staging route:

1. Open or Turn just completed and the EEF remains visibly near that different
   fixture rather than in the movable target's local manipulation neighborhood;
2. the previous Pick is positively verified to have missed, with the target
   still supported and the gripper empty and safely disengaged;
3. the target moved or changed pose after a prior attempt, invalidating the
   previous Pick entry; or
4. outside a normal task-start state, metric state and current observations
   show that the EEF is clearly outside the target's local manipulation
   neighborhood.

These conditions are not an exclusive whitelist. In perturbed initial states,
one staging route may also be selected when metric state positively shows that
the current EEF is outside a useful local Pick entry and every gate below is
satisfied. Record the reason and measured staging target in PLAN before
rule-based motion.
A progress-backed **25-30 step** continuation within the same cumulative Pick
attempt is not a fresh Pick and must not repeat staging.

For a selected staging route, the following gates are required:

- the gripper is verified empty and open;
- the intended object identity is unambiguous;
- `object_location` supplies a reliable world-frame target center and object
  top height;
- current robot state supplies a reliable EEF position, and there is no
  affirmative evidence of contact, snagging, pinning, or an obstructing object
  on the next bounded segment.

Use one non-contact staging target. Reach it with one direct geometric leg when
the complete path is high, open, and reachable; otherwise use separate
vertical-clearance, constant-height XY, and final-vertical legs as needed:

```text
staging_x = target_center_x
staging_y = target_center_y
staging_z = object_top_z + 0.12 m
```

The permitted vertical clearance is **0.10-0.14 m**, with **0.12 m** as the
default. Preserve the current end-effector orientation and keep the gripper
open. `attach` must not descend toward the object center, select the final
grasp side, touch or disturb the object, close the gripper, or lift anything.
Final approach, wrist choice, alignment, contact, closure, and lift all belong
to Pick.

Visual uncertainty is not affirmative collision evidence and must not by
itself block an otherwise valid source-staging route. In particular, once the movable
target center/top and current EEF position are reliable, failure to segment a
previously manipulated fixture, its interior, or the complete pixel-visible
corridor does not invalidate the source target and does not authorize `stop`.
If the gripper is above or near the previous fixture and a direct diagonal
route is not established, first move vertically upward in one verified-clear
empty-gripper leg until the EEF is at least at the source-staging Z, then
translate in one verified-clear leg at that fixed height to the source XY. If
this protected transport height is above the requested staging Z, finish with bounded vertical
descent at the source XY to the exact non-contact staging target. Re-read robot
state after every commanded leg. Proceed while motion converges and no affirmative
contact, snag, pinning, or new obstacle is observed.

If target identity or metric center/top remains unresolved after one normal
localization and one focused appearance-corrected retry, do not guess a staging
coordinate; use Direct Pick only when the target remains visually unambiguous
and available from the current state. A submitted
or non-convergent segment must not be repeated unchanged: inspect actual EEF
motion, shorten or recompute the remaining route, and continue the same single
staging route when safe.

### Cross-Skill Handoff Into Pick

When Pick follows a completed skill whose manipulated target was not the
movable object now being picked (for example, Open on a drawer followed by Pick
of a bowl, or Turn on a control followed by Pick of a pot), re-read robot state
and freshly observe the movable target together with the changed fixture and
relevant obstacles. Prefer source staging when the EEF remains near the
previous fixture or is otherwise clearly outside the target's local
manipulation neighborhood. If the preceding skill already ended in clear free
space near the target, call Pick directly unless measured geometry shows that
one high non-contact entry would materially improve the fresh Pick start state.

When staging is selected, confirm the gripper empty and open, invalidate
free-space paths cached before the preceding manipulation, and perform the
measured high non-contact source-staging route above. Verify actual metric
arrival and the absence of affirmative contact before calling Pick; a fully
visible pixel gap along the entire route is not required. If a segment does not
converge or the reached pose
is not a valid local entry, use actual EEF state to shorten or repair the
remaining source-staging route rather than calling Pick from the preceding
fixture endpoint or stopping solely on visual uncertainty. This rule does not insert
motion between a verified Pick and Place or Insert, does not apply to a bounded
continuation of the same Pick, and does not authorize attach before Push,
Insert, Turn, Open, or Close. Final approach, wrist choice, contact, closure,
and first lift remain the Pick expert's responsibility.

## Open-Drawer Bowl Direct-Handoff Override

When the mission explicitly requires opening a drawer and then placing a bowl
inside that same drawer, use this route with priority over the generic
bowl/wine-bottle destination-staging rule:

```text
Open 90 -> verify open -> direct Pick 60 -> verify lift -> direct Place
```

1. Call Open for **90 steps**, then verify the named drawer immediately. If it
   is visibly open enough to receive the bowl, end Open at once. If it remains
   unfinished but is making coherent opening progress, continue Open only in
   **20-30 step** chunks, verifying after each chunk, up to the ordinary
   **160-step cumulative maximum**. Never continue Open merely to consume the
   maximum after usable access is already established.
2. After Open, verify the bowl identity, an empty gripper, and the current EEF
   relation to the bowl. When the bowl is unambiguous and accessible and the
   EEF is already in its local manipulation neighborhood, call Pick directly
   for **60 steps**. Do not stage merely because drawer or bowl coordinates are
   available. Use the conditional source-staging route only if the EEF remains
   near the drawer or another fixture, is clearly outside the bowl
   neighborhood, or the first Pick is positively verified to have missed.
3. Verify immediately after Pick. A secure unsupported lift advances directly
   to Place. If the correct bowl is visibly engaged and still making coherent
   grasp or lift progress, continue in **25-30 step** chunks under the global
   per-attempt Pick limit. If fresh verification reports `progress: none`, end
   only that attempt. Once the bowl is confirmed supported and the gripper is
   empty and safely disengaged, open the empty gripper if needed, freshly
   localize the bowl, complete a materially changed measured high non-contact
   source staging, and issue a fresh **60-step** Pick. This recovery may repeat;
   stop the Pick phase only after secure lift, affirmative unrecoverable hazard,
   or exhaustion of the episode action/time budget.
4. Once the bowl is securely lifted, call Place immediately with the atomic
   instruction `place the bowl inside the <named> drawer`. Do not localize a
   destination staging target and do not insert attach, `move_linear`, or any
   other rule-based motion between the verified Pick and Place. Place owns the
   complete transport, drawer-entry alignment, lowering, release, and settling.

The direct handoff is specific to an already opened, visibly usable drawer in
this Open -> Pick -> Place mission. It does not remove measured staging for a
bowl placed on another destination type or for a different task whose drawer
access has not been established.

## Required Destination Staging for Held Bowls and Wine Bottles

Except for the open-drawer bowl direct-handoff override above, when the
**object being placed** is a bowl or wine bottle, replace the default
`Pick -> Place` handoff with:

```text
Pick -> verify secure lift -> attach destination staging -> verify retained
grasp and staging arrival -> Place
```

This applies across tasks and destination types, including exposed surfaces,
plates, another bowl, trays, open drawers/containers, relative-position
regions, cabinet tops, stoves, and wine racks. It does not apply merely because
a bowl or bottle is the destination for some other held object.

If the final goal is an explicitly armed left/right relation, follow the
relative-position route above; that route already provides the required
pre-Pick and destination staging. Do not stack this generic bowl/wine-bottle
route on top of it.

Arm `fixed_destination_staging: required` in PLAN when the mission is first
decomposed, and include a coarse staging milestone between Pick and Place.
Measure the destination after any preceding Open/Close/Turn phase has changed
its geometry and preferably before Pick; observation-only localization for
this armed future handoff is allowed. A fresh post-Pick destination measurement
is also allowed if the destination remains visible and fixed. Never localize
the held bowl/bottle or use a new held-object center to construct the route.

Request the complete destination identity with `required_targets`:

- exposed support, stove, cabinet top, plate, bowl, or tray: usable landing
  surface/interior center, top/rim height, orientation, and full bounds;
- open drawer/container: current opening/interior center, rim/top, and bounds;
- relative placement: the reference plus the profile's declared task-frame
  relation region;
- wine rack/stand: whole fixture bounds and visible entry/exterior approach
  side. When the semantic entry normal is unresolved, use the source-facing
  nearest exterior face derived from the initial object-to-fixture direction.

### Constrained Fixed-Entry Place Contract

Apply this contract from geometry and expert scope, not from a task ID, object
name, or memorized world coordinate. It is required when the destination is a
fixed structure whose usable landing region is reached through a narrow,
elevated, recessed, or otherwise constrained exterior entry and the selected
Place expert is responsible for local final alignment rather than long-range
transport. Racks, stands, slots, and shelf compartments are examples. An open
surface without a constrained entry does not trigger this contract. A more
specific profile route, including the microwave, moka-pot, relative-position,
or open-drawer override, retains priority when it explicitly owns the same
handoff.

Record `constrained_entry_staging: required` before Pick. Place is forbidden
until a held-object motion completed after the secure-Pick revision has reached
and verified a fixture-exterior staging region. A view-clearing or source-side
motion made before Pick never satisfies this requirement. Missing a semantic
entry label or lip sub-mask does not authorize direct Place when reliable
oriented bounds for the complete fixed structure are available; use the parent
geometry proxy below.

For a constrained rack or stand whose selected Place expert requires a
near-entry handoff, use an exterior staging standoff of approximately
**0.02 m** (acceptable measured range **0.015-0.025 m**).
Interpret the desired camera appearance geometrically: in views looking across
the entry normal, the held bottle must be close to the rack entrance; in views
looking along the entry normal, it must align with the center of the usable
opening. Compute the staging XY as
`entry_center_xy + 0.020 * outward_normal_xy`. Do not use the current bottle
position to choose the tangential coordinate.

For a rack/stand, establish the metric exterior target **before Pick**, while
the fixture is unobstructed, and record its measured geometry, source-facing
entry plane/normal, usable lateral entry bounds, and
`fixed_destination_staging_target_m` in PLAN. The target must lie
**0.015-0.025 m outside** that entry plane and project inside the usable entry
footprint. Its signed tangential offset from the usable opening center must be
no more than **0.01 m**. Prefer the center of the exact usable entry; when only
a reliable parent proxy is available, use the center of the proxy face after
applying symmetric carried-object clearance margins. Cached pre-Pick geometry
remains valid only while the fixture has
not moved and its identity and bounds remain reliable. If neither current nor
valid cached geometry establishes this target, first keep destination staging
unresolved and use the bounded rack-geometry recovery below. Do not guess a
fixture coordinate or begin ordinary metric destination staging merely to
defer localization until the fixture is occluded.

### Rack Geometry Failure Before Any Robot Action

Failure to recover complete rack/stand geometry must not by itself terminate
an otherwise actionable episode with zero robot actions. After one normal
localization, one appearance-focused retry, and one enclosing-parent proxy
attempt have all failed:

1. If the target object is reliably localized, the gripper is verified empty
   and open, and the current gripper or wrist obscures the rack, execute one
   bounded **non-contact source-side view-clearing move**. Prefer the ordinary
   conditional pre-Pick staging point above the target object; otherwise move
   only within verified open exterior space. Preserve at least **0.10-0.14 m**
   clearance above the target top and do not approach, enter, or cross the
   unresolved rack footprint. Refresh observations and retry whole-rack
   localization once from the cleared view.
2. If the intended fixed structure is positively identified and reliable
   oriented parent bounds are available but a semantic entry, lip, or landing
   sub-mask remains unavailable, arm
   `fixed_destination_staging: parent_proxy_armed`. In the horizontal plane,
   transform the initial source-object-to-fixture vector into the fixture frame
   and select the oriented exterior face whose outward normal most strongly
   faces the source. Use that face as the entry plane, its in-face extent minus
   symmetric carried-object clearance margins as the usable lateral bounds,
   its remaining lateral midpoint as the entry center, and a point
   **0.015-0.025 m outside** it as `fixed_destination_staging_target_m`. This is
   geometry derived from the measured parent, not a guessed coordinate.
   Because the LIBERO wine rack is upright, reject a parent fit whose selected
   entry normal has `abs(normal_z) > 0.10`, or whose local vertical axis is not
   approximately aligned with world Z. Retry whole-rack localization instead
   of turning a tilted face into an entry target.
   A parent result marked
   `geometry_confidence: single_view_static_proxy` is acceptable here only
   when `object_location` also reports a complete-parent mask, a distinct
   corroborating view, a world-upright fit, and the restricted usage metadata.
   Use it only to derive the centered source-facing exterior face and the
   non-contact staging target in this paragraph. It does not establish a rack
   lip, landing point, contact point, descent, or release pose. A result based
   on a single shelf/component mask remains unavailable parent geometry.
3. If neither exact entry geometry nor reliable oriented parent bounds are
   available after the view-clearing retry, keep
   `fixed_destination_staging: required_pending`. Do not begin Pick merely to
   defer geometry until the structure is occluded, and never call Place from
   the source side. Record the missing identity/bounds/transform as the concrete
   blocker. The completed view-clearing motion prevents a zero-action exit but
   does not falsely complete destination staging.

Rack identity ambiguity, an affirmative source-grasp obstacle, an unconfirmed
empty gripper, or missing reliable exact and parent geometry are genuine
blockers. Mere absence of a semantic entry/lip label is not a blocker when the
parent proxy gates pass.

For either the exact-entry or `parent_proxy_armed` route, after Pick is
positively verified, preserve gripper closure and wrist orientation. Restore
the compact high-success rack handoff: use at most one source-side height
normalization when required, one constant-height horizontal transport to the
cached source-facing exterior target, and one optional short exterior vertical
adjustment before Place. Do not turn a clear route into repeated micro-motions
or use staging retries to perform final alignment. Use only position-only
`move_linear` motions:

1. At the source-side XY, lift vertically only if required to clear the source,
   intervening obstacles, and the destination top with the carried object's
   swept volume. For a rack/stand handoff, require the held object's measured
   or conservatively estimated lowest point to remain approximately
   **0.04-0.07 m above** the usable entry lip or requested landing height before
   the final horizontal approach. Compute the EEF height from the retained
   grasp and observed hanging extent rather than using a fixed world-Z value.
   If this minimum is not met, make one source-side vertical clearance lift.
   If the EEF is unnecessarily high, the same single source-side normalization
   may instead lower it through verified free space to a reachable transport
   height. Do not issue a second height-normalization leg.
2. Translate in XY at constant verified-clear height with one complete
   `move_linear` leg to the cached exterior target when the full swept corridor
   is clear. If the direct corridor is obstructed, replace it with one measured
   same-height detour route; do not alternate between repeated short horizontal
   corrections or relocalize the fixed rack during transport.
3. For an exposed surface or open receptacle, stop above the usable destination
   region with EEF Z at least `destination_top_z + 0.12 m` and no lower than the
   current verified-clear transport height. If that leaves an excessive gap,
   one final vertical adjustment is allowed only while the carried object's
   lowest point remains visibly **0.03-0.05 m** clear of the surface/rim.
4. For a rack/stand, stop **0.015-0.025 m outside** the usable entry at a
   reachable post-Pick transport height and within **0.01 m** tangentially of
   the usable opening center. Re-check that the held object's lowest
   point remains approximately **0.04-0.07 m above** the entry or landing
   height. If an excessive height gap remains after the horizontal leg, permit
   exactly one downward exterior adjustment of approximately **0.03-0.05 m**,
   clamped so that minimum clearance is preserved. Do not lift again at the
   exterior target, oscillate vertically, move to the fixture center, or enter
   the rack with attach. Once this compact exterior pose is verified, call
   Place immediately; final alignment, entry, contact, and release belong to
   Place.

At the secure-lift gate, record `pick_completed_revision`. At least one
held-object `move_linear` must then complete and record
`staging_motion_revision > pick_completed_revision`; an earlier empty-gripper
view-clearing motion cannot be reused. After checking the actual EEF pose,
retained grasp, signed entry-plane standoff, and lateral bounds, record
`staging_verified_revision >= staging_motion_revision`. Only this ordered
revision chain completes constrained-entry staging.

For rack/stand completion, geometry is authoritative for the staging relation:
the measured signed distance to the selected entry plane must be within
**0.015-0.025 m**, the target's lateral projection must remain inside the
usable entry footprint, and its signed tangential offset from the usable entry
center must be within **0.01 m**. Visual evidence that the held object is merely
outside, separated from the fixture, or in open space proves clearance only;
it does **not** prove destination staging. A short outward clearance move is a
recovery/transport segment, not staging completion. If rack geometry becomes
unresolved, keep `fixed_destination_staging` pending and do not call Place
through the ordinary metric route. There is no direct source-side Place
fallback for a constrained fixed entry. Recover exact or parent-proxy geometry
and complete a post-Pick exterior staging motion first.

Once this source-facing rack/stand staging target has been established, keep
its entry face, normal, lateral bounds, and target locked for the current
object until that object's placement is positively complete. An outward
retreat endpoint is a clearance state, never a replacement staging target. If
Place stalls and the object remains held, recovery must return through clear
fixture-exterior space to the same cached source-facing staging region before
Place is called again. Do not re-enter from the nearest face, an opposite face,
the fixture center, or the retreat endpoint. Recompute the target only when
fresh evidence shows that the fixture moved or the cached geometry is no
longer valid; uncertainty alone keeps staging pending rather than authorizing
a new face.

After Pick, ordinary visual occlusion, inability to see the complete wrist/rack
gap, or a later segmentation fit that conflicts with the locked pre-Pick
fixture geometry does not by itself invalidate that cache. Do not re-localize
or overwrite a fixed rack merely because the held object now occludes it.
Invalidate or replace the cache only on affirmative evidence that the fixture
moved, the original target identity was wrong, or the recorded geometry was
internally inconsistent before Pick. Coordinate transforms, entry-plane
distance, and segmented path endpoints are geometry-tool responsibilities.
Visual verification checks retained grasp, visible contact or pinning, and
affirmative obstacles; it must not be asked to prove an exact world-coordinate
standoff or certify every point of a metric swept path from pixels alone. With
retained grasp, locked consistent geometry, and no affirmative blocking or
pinning evidence, execute the first complete verified-clear vertical or
horizontal staging leg and re-check the actual state afterward instead of
stopping on visual uncertainty.

Follow the open-space geometric-leg contract above; do not split a clear
held-object leg solely because it exceeds 0.06 m. Re-read robot state after
every commanded leg. Verify
actual displacement, retained opposing-finger capture, destination identity,
and non-contact clearance before continuing. Attach must not lower into a
container, align for final contact, open the gripper, release the object, or
claim placement. For the normal rack route, completing the compact sequence
above exhausts staging: do not add another attach correction, destination
localization, or view-clearing move before Place. Once staging is verified,
invoke the same Place expert with
the original atomic destination instruction; Place owns final visual alignment,
descent, contact, release, and settling. For a rack or stand, use one continuous
initial Place call of approximately **140-150 steps** and rely on the phase
monitor to stop early after verified release or task success. Do not replace
the normal initial call with a shorter call followed by several restarted
continuations; continuation is recovery for visible unfinished progress.

For this required route, unavailable exact subtarget segmentation invokes one
focused retry and then the parent-geometry proxy when its gates are satisfied.
Before issuing Place, require all of: secure retained grasp,
`staging_motion_revision > pick_completed_revision`, a verified exterior
standoff/lateral projection, and no affirmative blocking or pinning evidence.
Do not silently bypass required staging with direct Place. A failed or unsafe
segment keeps the staging milestone active and requires a materially different
measured route; it does not authorize release or a guessed waypoint.

## Verification-Driven Relocation and Rollout

After every skill rollout, request `task_verification` for both the current
completion criterion and previous/current progress. Use its structured result
directly:

- `outcome: achieved`: update PLAN and advance; do not relocate or rerun;
- `outcome: not_achieved, progress: meaningful`: record PLAN progress and allow
  one bounded continuation of the same skill. For Pick, start with **60 steps**
  and use this only while correct-target approach, engagement, gripper closure,
  or lift is positively progressing but the target is not yet securely lifted.
  Continue in **25-30 step** chunks, verify after every chunk, and never exceed
  **180 cumulative Pick steps** in one attempt. A securely lifted target
  advances immediately to the next phase and never receives another Pick
  chunk;
- `outcome: uncertain` or `progress: uncertain/not_assessed`: obtain fresh
  evidence; uncertainty does not normally arm a new relocation. The bounded
  vertical Pick deadlock escape below is the sole diagnostic-motion exception.
  A separate Pick-only continuation exception
  permits the next **25-30 step** chunk, while the cumulative Pick budget is
  below 180 steps, when temporal progress is uncertain solely because no
  matched pre-action view is available and the
  fresh current view positively establishes all of: the intended target is
  correct, the gripper is locally aligned with or engaged at that target, the
  target remains supported at its source, and there is no wrong-object contact,
  pinning, deformation, or other hazardous contact. Record the cumulative Pick
  steps and re-verify after the chunk; current-state evidence may authorize a
  later chunk only if those gates still hold, but it must never exceed the
  180-step limit or be treated as verified temporal progress. If lift remains
  false after progress stops or the budget is exhausted, a fresh full Pick
  attempt is allowed only after the gripper is confirmed empty and safely
  disengaged and a materially different measured staging relocation has
  completed. If PLAN already records
  a fresh verified no-progress trigger, retain that recovery across evaluator
  continuation turns and finish its current-state gates instead of demanding a
  new temporal comparison from the unchanged scene;
- `outcome: not_achieved, progress: none`: for Place, prohibit another
  unchanged Place rollout, increment the active PLAN retry, and push one
  bounded relocation branch before rerunning Place. For Pick, end only the
  current attempt, establish an empty disengaged gripper and supported target,
  perform a materially changed source staging, and begin a fresh bounded Pick
  attempt. Pick may repeat this recovery cycle until lift, affirmative
  unrecoverable hazard, or the episode action/time budget. For other skills,
  use their explicit recovery rule rather than treating Pick's retry semantics
  as a global stop condition.

### Confirmed Closed-Empty Pick Reset

After an unsuccessful Pick, distinguish uncertain holding from a confirmed
closed-empty miss. The reset is authorized only when fresh verification
positively establishes all of the following: the intended target remains
supported, no object is held between the fingers, the gripper is safely
disengaged from the target and nearby fixtures, and there is no pinning, snag,
deformation, or hazardous contact. If the gripper is already open, omit the
reset. If it is closed, execute exactly one `set_gripper` action with
`{"command": "open"}` and verify that it is empty and open.

After that reset, freshly localize the target, complete one materially changed
high non-contact source-staging route, and begin one fresh Pick attempt. The
open, restage, and Pick together are one bounded recovery. Do not open again in
the same recovery. If that fresh attempt also returns verified no progress,
start a new recovery cycle from the actual current state after re-establishing
all reset gates; repeated cycles are allowed until lift, affirmative
unrecoverable hazard, or the episode action/time budget. Never use this reset
while holding, contact, snag, or disengagement remains uncertain.

### Supported-Target Pick Deadlock Escape

Do not stop solely because a post-Pick view cannot distinguish a closed-empty
gripper from a marginal capture while the intended target is still visibly
supported. After at least one Pick rollout, allow exactly one diagnostic
position-only vertical retreat in that Pick attempt when all of these gates
hold:

- the intended target identity is unchanged and the target has not visibly
  lifted from its source support;
- the fingers are at or inside the target's local grasp region, and no other
  object is between them;
- there is no affirmative evidence of wrong-object contact, pinning,
  deformation, fixture motion, or another hazardous contact; and
- current EEF pose is reliable and the vertical corridor immediately above it
  has no known obstruction.

Preserve wrist orientation and the current gripper command. Use one vertical
`move_linear` segment of **0.04-0.06 m** at the current XY; never translate
horizontally or descend during this diagnostic escape. Re-read robot state and
obtain fresh verification immediately afterward:

- if the intended target moves coherently upward and becomes unsupported,
  treat this as retained capture and continue to the next learned phase;
- if the target stays supported while the gripper becomes visibly empty and
  disengaged, open it once if closed, optionally perform the measured high
  non-contact pre-Pick attach, and begin a fresh Pick attempt; or
- if motion fails or new pinning, deformation, wrong-object contact, fixture
  motion, or obstruction appears, stop the diagnostic motion and reassess from
  the actual state. Do not repeat the vertical escape in that Pick attempt.

This is a state-disambiguation escape, not transport, grasping, or a substitute
for Pick. It does not authorize release on uncertain holding and does not
relax any non-Pick recovery gate.

### Verified Open-Container Release Deadlock Escape

Do not repeat Place solely because the expert reached a safe final release
pose but left the gripper closed. After at least one Place rollout, allow
exactly one independent `set_gripper` release in that Place attempt only when
fresh evidence positively establishes all of the following:

- the intended active object, not a distractor, remains held between the
  fingers;
- the requested destination is an open-top basket or other open-top container
  with reliable identity, inner bounds, rim height, and interior support;
- the object's lateral footprint lies inside the measured usable interior with
  clearance from every rim, and its lower portion is already safely below the
  rim;
- the object's lowest point is visibly supported or no more than **0.02-0.04
  m** above the verified interior support, so opening cannot cause a disruptive
  fall; and
- there is no affirmative rim contact, obstruction, pinning, deformation,
  wrong-container evidence, or unsafe contact involving the fingers or wrist.

Being merely above the container, overlapping its broad exterior footprint,
or lacking reliable interior/floor geometry is not release-ready. This escape
does not apply to a rack or stand, drawer, microwave, side-opening fixture,
narrow compartment, Insert phase, or the moka-pot VLA-only route.

When every gate holds, preserve the EEF pose and execute exactly one
`set_gripper` action with `{"command": "open", "steps": 30}`. Do not translate,
descend, rotate, or withdraw before or during opening. Then allow the object to
settle and immediately verify that the gripper is empty and the intended object
is stably contained by the requested destination. If release fails or the
result remains uncertain, do not repeat `set_gripper`; reassess from the actual
state. If the object is positively released outside the destination, return to
Pick recovery when it remains safely recoverable and budget permits.

This is only the final release act of an otherwise completed Place. It does
not authorize rule-based transport, alignment, insertion, or a guessed drop.

`success=false`, `step_completed`, elapsed budget, or agent exit alone never
means no progress. A failed verifier also cannot trigger relocation. Continue
from the **actual current physical state**; never reload an earlier MuJoCo
state, reset the episode, undo contact, or reset PLAN retries.

For verified no progress, choose the relocation target from the unchanged
semantic skill:

| Skill | Fresh localization target | State that must be verified first |
|---|---|---|
| Pick | intended movable object | gripper empty; object still supported |
| Place | requested destination or relation region | intended object still held |
| Insert | back compartment opening | black book still held |
| Push | intended plate | gripper empty |
| Turn | requested stove control | gripper empty and safely disengaged |
| Open | requested drawer front/handle mechanism | gripper empty and safely disengaged |
| Close | requested drawer or microwave exterior mechanism | gripper empty and safely disengaged |

The stalled front- or side-opening recovery below is the sole narrow exception
to the Place/Insert held-state cell: its first short outward clearance test may
run while current capture is occluded under that section's prior verified-hold,
unchanged-gripper, no-release/no-pinning, and grounded-reverse-corridor gates.
One second short segment may use the same occlusion fallback only when the first
segment converged and fresh matched views show the object and gripper moving
coherently outward with increased entrance clearance and no release, drop,
pinning, deformation, or new obstacle evidence. Every later segment again
requires a freshly established held or safely empty state.

Ask `object_location` for current measured world-frame center, top, and bounds
of that target. Do not use remembered coordinates or another instance. For a
relation region, derive a target only when the reference geometry and requested
task-frame relation define it reliably; otherwise progress is operationally
uncertain and attach is prohibited. Choose one high non-contact endpoint:

```text
staging_x = active_target_center_x
staging_y = active_target_center_y
staging_z = active_target_top_z + 0.12 m
```

### Parent-Geometry Proxy When the Exact Target Is Unresolved

Failure to segment an opening, slot, handle, control, or interior region does
not by itself end recovery. After one normal localization and one focused retry
for the exact target, a reliably localized enclosing parent may provide a
coarse proxy:

- compartment, slot, or interior -> containing caddy, drawer, bowl, cabinet,
  or other receptacle;
- handle or control -> owning drawer front, door, microwave, or stove body;
- relative placement region -> reliably localized reference object or support.

Let `p_parent`, `R_parent`, and `size_parent` be the measured world center,
orientation, and full dimensions. Start from the parent-local upper center. If
and only if a semantic front/back/left/right direction is tied to a verified
parent-local axis, use a local offset no larger than one quarter of the full
parent size along that axis. Transform the point with `R_parent`; compute top Z
from the world-oriented bounds rather than assuming local Z is world vertical.
If that axis is not established, use the upper-center proxy without lateral
offset. Never use camera left/right or an arbitrary world-axis sign.

Stage at **0.12 m above the proxy top** within the same **0.10-0.14 m** range.
This point represents only a broad region above the parent. It must not be
reported as the exact missing subtarget and must never be used for contact,
descent into the parent, release, or mechanism actuation. After arrival, the
same VLA expert uses current vision to find the exact slot, handle, control, or
relation and owns the complete final interaction.

For Place or Insert, preserve the held object and include its swept volume. Use
an EEF height no lower than the current EEF height or the proxy clearance
height. Never lower with attach. Do not translate horizontally while the
carried object may still intersect a receptacle. If lower clearance is unknown
only because a verified-held object is partly occluded inside an open-top
receptacle, use the guarded extraction below before deciding whether
constant-height translation is safe. At a front- or side-opening fixture, use
the separate grounded outward-retreat rule below; do not substitute a vertical
lift beneath a roof or overhang.
For other skills, require a safely empty gripper. Parent geometry is unusable
when its identity, pose, bounds, or reachability is uncertain. Its horizontal
path must also be verified clear. The sole carried-object exception is that
lower-edge occlusion at an open-top receptacle may first be resolved with the
guarded vertical extraction below, while a stalled front-opening interaction
may use only the documented reverse corridor below. Neither exception
authorizes an arbitrary horizontal path.

### Guarded Open-Top Extraction for Place and Insert

This is a narrow first segment of an already-armed no-progress relocation, not
a new recovery triggered by uncertainty. It is permitted only when:

- a fresh earlier verification for this physical state established
  `not_achieved` with `progress: none`;
- the intended object was positively verified between opposing fingers and the
  gripper remains commanded closed;
- the destination is visibly open at the top; and
- there is no positive evidence of an undercut, closed lid, pinning,
  deformation, displaced fixture, or another collision/snag condition.

The lower object edge or rim gap being occluded is **unknown**, not positive
hazard evidence. Under the gates above, use `move_linear` vertically upward at
the current XY, preserving wrist orientation and gripper state. Move only
**0.03-0.04 m per segment**, at most **2 segments / 0.08 m cumulative**. After
each segment, re-read `ROBOT_STATE.md` and verify motion convergence, retained
capture, and improved rim clearance. Stop the extraction on a failed motion,
lost grasp, new positive hazard, or no clearance improvement. Once the object,
fingers, and wrist are visibly outside/above the rim, translate at constant
height through verified free space to the exact staging target or the
parent-geometry proxy. Never descend into the receptacle or release with
attach; rerun the same Place or Insert expert for final interaction.

Do not stop merely because static views cannot expose the hidden lower edge
before this bounded test. Conversely, this rule never treats absence of visible
damage as proof that an arbitrary diagonal or horizontal path is clear.

The permitted clearance is **0.10-0.14 m**, preferring **0.12 m**. Preserve
the current wrist orientation. Preserve gripper closure for Place or Insert;
for every other skill require a verified safely empty gripper and preserve its
state. Check the swept volume of the robot and any held object. Use only the
minimum clear staged motion needed to reach this high pose. Attach must not
touch the target, enter a container or mechanism, actuate a fixture, release an
object, or perform the final skill interaction.

After verifying arrival, pop the relocation branch and rerun the **same skill**
with the **same atomic instruction** and its normal full-phase step budget.
That VLA expert owns final approach, contact, actuation, alignment, release,
and completion. This is one relocation-and-rollout cycle per verified
no-progress decision. If localization or swept-path clearance is unreliable,
do not guess a waypoint. Verify again after the rerun before selecting any
further recovery.

### Stalled Place or Insert Recovery at a Fixture Entrance

Use this recovery for a front- or side-opening fixture such as a microwave,
drawer, rack, or caddy. It is separate from open-top extraction: never lift
blindly into a solid roof or overhang.

After each Place or Insert call at an entrance, ask `task_verification` to
compare previous and current observations of the same object and opening.
Record observation revisions, visible progress, gripper command, retained
capture evidence, release evidence, and contact location in PLAN. A static
view, `success=false`, or one unfinished rollout does not establish stalling.

Immediately before each Place or Insert call at a front- or side-opening
fixture, record the calibrated EEF position as
`pre_fixture_skill_position_m`, the observation revision, the verified held
state, and any measured entrance-approach direction. If that call moves the
object toward the entrance and no intervening robot action or fixture-state
change occurs, the current-to-recorded-start vector is a documented reverse
direction for the **first short clearance test only**. It does not prove that
the recorded endpoint or any longer extrapolated path is clear.

The default stall trigger remains three freshly verified calls that leave the
same object at the same entrance with `progress: none` while the requested
relation remains false. For a fixture with a solid roof or overhang, such as a
microwave, drawer, rack, or caddy, arm the first short outward clearance test
after the **first** fresh `outcome: not_achieved, progress: none` result when
all of the following hold:

- the intended object was positively verified held before the current Place or
  Insert phase;
- no action commanded the gripper open and there is no affirmative evidence of
  release, drop, wrong-object contact, deformation, or mechanical pinning;
- a pre-contact exterior anchor or a measured entrance-outward direction was
  recorded before the interaction, or the immediately preceding Place/Insert
  call provides the documented reverse vector defined above; and
- current observations show no obstacle crossing the short reverse corridor.

Prefer current positive evidence that the object is still between opposing
fingers. If that contact is occluded, the gates above are sufficient for this
single initial test; do not wait for two additional no-progress calls, repeat
an unchanged Place/Insert, or stop merely because current capture cannot be
seen. This early trigger always authorizes the first **0.03-0.04 m** reverse
segment. It may authorize one second **0.03-0.04 m** segment under the stricter
post-motion co-movement gates in step 3 below; it never authorizes a third
segment while the held/empty state remains occluded.

This exception is safe for either unresolved branch: if the object remains
held, the closed gripper withdraws it; if it was released, the gripper retreats
without reacquiring it. Occlusion alone does not justify a fourth unchanged
skill call or an immediate stop, but it also does not authorize a guessed
direction, diagonal sweep, rotation, or gripper actuation.

1. Read the current calibrated EEF pose. Determine the outward direction from
   measured entrance geometry or the last documented clear approach segment.
   When the early solid-roof trigger is used, the reverse of the immediately
   preceding documented Place/Insert entry vector is also grounded for the
   first short clearance test.
   `post_pick_recovery_position_m` is only a candidate: use its
   current-to-anchor vector when that pose was recorded outside and before
   fixture contact and the fixture or door state has not materially changed.
   Whole-fixture segmentation is not mandatory for this validated reverse
   path. Move away from the opening, never deeper into it.
2. Preserve current EEF Z, wrist orientation, and gripper command. Use
   position-only `move_linear` in **0.03-0.04 m** outward segments with about
   **20-30 path steps** and **5-10 settle steps** per segment. Permit at most
   **five segments / 0.18 m cumulative commanded path** in the single recovery
   sequence. These are ceilings, not required travel.
3. After every segment, re-read robot state and verify actual displacement,
   increasing entrance clearance, and the current held/empty state. When the
   first segment converged but capture remains occluded, permit exactly one
   second segment under the fallback only if fresh matched views establish all
   of the following: the visible object and gripper translated coherently in
   the grounded outward direction; entrance clearance increased; the gripper
   command remained closed; there is no affirmative release, drop, pinning,
   deformation, or new obstacle evidence; and the next short continuation of
   the same corridor is not visibly blocked. Use the actual first-segment
   displacement and current observations to ground this continuation rather
   than blindly extrapolating the old anchor vector. Keep the two fallback
   segments at or below **0.08 m cumulative commanded distance**. After the
   second segment, or before any third segment, require fresh evidence of either
   retained capture or an empty gripper with no snag. A non-convergent motion
   is not arrival; do not repeat it, increase its budget, or continue blindly.
4. Finish retreat only when the object if held, fingers, and wrist are outside
   and separated from the entrance with room for a fresh approach. When
   geometry supports it, approximately **0.08-0.12 m** object-to-entrance
   clearance is a useful reference, not a fixed EEF displacement. Reaching the
   saved anchor alone is insufficient if it is still near the opening.
5. Branch from the verified post-retreat state:
   - object retained: when the current phase has an armed, previously verified
     `fixed_destination_staging` for a rack/stand, first return to that same
     cached source-facing exterior staging region. Treat the retreat endpoint
     only as clearance. Use a visibly clear fixture-exterior route, preserve
     wrist orientation and gripper closure, use one complete geometric leg for
     each verified-clear vertical or horizontal portion, and do not cross the
     fixture interior or change to a nearer/opposite entry face. Re-read state
     after every commanded leg. Require
     retained capture, exterior clearance, the cached entry-plane signed
     distance, and lateral-footprint bounds to be verified again. If the
     original route is no longer valid, obtain fresh fixture geometry; do not
     call Place from the retreat endpoint or invent a replacement face. For all
     fixture entrances, once any required source-facing return is complete,
     compare current EEF height with the last verified pre-contact exterior
     anchor for this entrance. If the retreat left the held object noticeably
     higher than that valid entry state (approximately **0.02 m or more**), and
     the complete object/finger/wrist assembly is already outside the fixture
     with a visibly clear vertical swept volume, use one position-only vertical
     `move_linear` at the verified exterior staging XY to normalize toward the
     saved exterior-anchor height. Clamp this downward adjustment to
     approximately **0.02-0.03 m**, preserve wrist orientation and gripper
     closure, and never descend below the saved exterior-anchor height. Keep
     the carried object's lowest point visibly clear of the open door, sill,
     tabletop, and fixture body. Do not perform this descent while any part of
     the assembly remains beneath a roof or overhang, when retained capture is
     uncertain, when the current height is already at or below the valid
     exterior entry height, or merely because a lower pose appears convenient.
     Re-read state and verify actual descent, retained capture, exterior
     separation, and renewed approach room. Then allow one fresh Place or
     Insert call with the original atomic instruction and normal full-phase
     budget;
   - gripper empty and object positively supported in the requested goal:
     complete the phase and advance;
   - gripper empty and object visibly outside the goal but recoverable: return
     to the matching atomic Pick phase from the actual state;
   - support, identity, or clearance still uncertain: obtain fresh evidence;
     do not Close, reopen, or actuate the gripper merely to inspect.

Consume this allowance once per verified stall; evaluator feedback turns do
not reset it. Do not use Open or Close as generic unjamming actions while the
gripper or target occupies the door path. If neither a grounded reverse path
nor the initial clearance-test gates are available, record the concrete missing
evidence instead of issuing another unchanged Place or Insert call.

## Success Check

After every `execute_robot_action`, re-read `ROBOT_STATE.md`. If the fresh
`robots.libero_mujoco.success` value is `true`, stop immediately. Otherwise
verify the current phase before advancing. Exhausting a step budget is not
semantic success.

## Skill Routing

Split a multi-phase task into atomic phases and call exactly one matching bank
expert at a time:

- grasp or lift a movable object: `skill: "pick"`;
- transport, set down, or release at an ordinary open destination: `skill: "place"`;
- push the plate to the front of the stove: `skill: "push"`;
- put the black book into the back caddy compartment: `skill: "insert"`;
- open the requested top or middle drawer: `skill: "open"`;
- close the requested bottom drawer or microwave: `skill: "close"`;
- turn on the stove: `skill: "turn"`.

Never send the complete multi-phase mission to one adapter. Preserve the object
identity and requested relation, but phrase only the current phase.

Canonical routes include:

- ordinary object task: `Pick -> verify lift -> Place`;
- bowl or wine-bottle placement: `Pick -> verified attach destination stage -> Place`,
  except `Open -> Pick -> direct Place` for the open-drawer bowl override;
- two-object task: `Pick -> Place -> Pick -> Place`;
- drawer access task: `Open -> Pick -> Place`;
- place-and-close task: `Pick -> Place -> Close`;
- explicit stove-control task: `Turn`; moka-pot placement task:
  `Pick -> Place` per unfinished pot, with the bounded VLA-only recovery above;
- caddy task: `Pick -> Insert`;
- plate-push task: `Push`.

Use Insert only for the trained black-book/back-compartment task. Use Place for
the microwave, drawers, baskets, bowls, plates, stove, wine rack, cabinet top,
and relative left/right placements. The word "in" alone does not imply Insert.

## Exact Handoff Rules

On the nominal path, after a phase completes, advance directly to the next
phase without any robot motion in between:

- after Pick, retain the grasp and call Insert immediately. For Place, call it
  immediately for ordinary held objects unless relative-position staging was
  armed. A held bowl or wine bottle must first complete the required measured
  destination-staging milestone above, except that a bowl securely lifted in
  the open-drawer bowl override transitions directly to Place;
- at secure-lift verification, read the current calibrated EEF position and
  cache it as `post_pick_recovery_position_m`. Record whether this pose, the
  object, fingers, and wrist are visibly outside any destination entrance with
  room to re-approach. This is a candidate outward-recovery anchor only; it
  does not authorize nominal motion before Place or Insert;
- after Place, leave the robot and gripper state unchanged before Close. Before
  a later Pick of a different object, use the cross-skill Pick handoff above;
- after Open or Turn, use the cross-skill Pick handoff above before calling the
  next Pick;
- after the first Place in a two-object task is positively verified complete,
  mark that locked instance complete, clear its active-target lock, select a
  distinct unfinished instance, evaluate the conditional source-staging
  triggers, and then call Pick;
- after Insert, Push, or a terminal Place/Open/Turn, stop when success is true.

Verification may occur at a handoff, but verification must not actuate the
robot. Only armed relative-position staging, required bowl/wine-bottle
destination staging, or explicitly bounded verification-driven recovery may
convert fresh geometry into post-Pick non-contact motion.

## Atomic Instruction Grammar

Use the short task text represented in training. Do not add coordinates,
staging history, recovery history, speculative appearance, or later phases.

- Pick: `pick up <object>`; retain a source relation when it distinguishes
  same-class instances, such as `pick up the black bowl on the stove`.
- Place: `place <object> in <container>`, `place <object> on <surface>`, or
  `place <object> to the right/left of <reference>`.
- Push: `push the plate to the front of the flat stove`.
- Insert: `insert the black book into the back compartment of the desk caddy`.
- Turn: `turn on the stove`.
- Open: `open the top drawer of the wooden cabinet` or the corresponding middle
  drawer instruction.
- Close: `close the bottom drawer of the cabinet` or `close the microwave`.

Do not rewrite `place` as `insert` for ordinary containers. Do not rewrite
Push or Turn as Pick. Do not include `held` unless it is literally part of the
trained task text.

## Step Budgets

The values below are maximum rollout budgets matched to the no-gap full-phase
experts. Semantic monitoring should stop an expert as soon as its completion
condition is verified.

- Pick: for **every target object**, whether the attempt is direct or staged,
  start with **60 steps** and verify immediately. A securely lifted target
  transitions directly to Place or Insert. While fresh verification positively
  shows meaningful correct-target approach, engagement, gripper closure, or
  lift progress, continue in **25-30 step** chunks and verify after every
  chunk, up to **180 cumulative Pick steps** for that attempt. The narrow
  missing-comparison/current-local-engagement fallback above may authorize the
  next chunk under the same cumulative limit. Stop the current attempt on
  verified lift, `progress: none`, hazardous contact, or the 180-step limit.
  Verified `progress: none` is not terminal for the Pick phase. If the target
  is still not securely lifted, do not issue another Pick from that unchanged
  pose: confirm the target remains supported and the gripper is empty and
  disengaged, withdraw, complete a materially changed measured staging
  recovery, and begin a new **60-step** attempt. Repeat bounded attempts until
  lift, affirmative unrecoverable hazard, or the episode action/time budget.
- Place: about **100 steps** for ordinary destinations; moka-pot and rack/stand
  Place use their route-specific budgets above.
- Insert: about **160 steps**.
- Push: about **210 steps**.
- Turn: about **120 steps**.
- Open: for the open-drawer bowl route, start with **90 steps**, verify, and use
  only progress-backed **20-30 step** continuations up to **160 cumulative
  steps**. Other Open phases use about **160 steps**.
- Close: about **150 steps**.

If a non-Pick phase is visibly unfinished but still making coherent progress
at the budget boundary, allow one short continuation of the same expert. Pick
always uses the global **60 + progress-backed 25-30 step chunks, maximum 180**
schedule above. Do not use a continuation after semantic completion, and do
not fill time merely to match a training-segment length.

## Completion and Recovery

At each boundary, check the phase-specific completion condition and the global
environment success flag. Advance only on positive evidence. Visual
uncertainty is a reason to observe or verify, not a reason to arm a new robot
motion. Guarded open-top extraction and fixture-entrance outward retreat are
allowed only as continuation of recovery already armed by verified no progress
under their explicit gates. The open-container release deadlock escape is
allowed only from its positively verified release-ready state; uncertainty
never satisfies its gates.

For a failed or stalled phase:

1. obtain fresh state and visual evidence;
2. if the same semantic phase remains valid and motion is coherently
   progressing, permit one bounded continuation with the same expert; for Pick,
   use the next **25-30 step** chunk after the initial 60 steps, re-verify after
   each chunk, and cap the attempt at **180 cumulative steps**. The narrow
   missing-comparison/current-local-engagement fallback above may authorize a
   next chunk only while its gates remain true and the cumulative limit has not
   been reached. If lift remains false when progress stops or the budget is
   exhausted, another Pick from the unchanged pose is prohibited until the
   empty, disengaged gripper has withdrawn and a materially different measured
   staging relocation has completed. Use the confirmed closed-empty reset above
   when the empty gripper is closed. After that reset, begin a fresh bounded
   Pick attempt; repeat as needed until lift, affirmative unrecoverable hazard,
   or the episode action/time budget;
3. if structured verification reports `not_achieved` with `progress: none`,
   apply the skill-specific rule: a release-ready open-container Place may use
   its single verified gripper-open escape; every other Place must relocate
   before another Place rollout, while Pick ends only the current attempt and
   enters the repeatable reset-restage-fresh-attempt cycle above;
4. if an object was visibly dropped and remains recoverable, preserve that
   active physical identity, perform the confirmed empty-gripper reset when
   needed, and use one freshly measured staging relocation before the new
   atomic Pick because the target pose has changed;
5. outside the armed relative-position route, required bowl/wine-bottle
   nominal staging route, optional measured source staging, confirmed
   closed-empty Pick reset, or verified no-progress recovery, do not perform
   geometric staging, manual gripper actuation, or a sequence of rule-based
   recovery motions;
6. record unrecoverable or clearly out-of-distribution states rather than
   hiding them with a controller outside the trained policy.

This restriction is intentional: the evaluation should measure the new
full-phase experts, not a hybrid controller that changes their starting state.

## Target Identity

Bind every movable target using the full task description and its initial
support or spatial relation. Preserve discriminating relations such as
`on the stove`, `on the wooden cabinet`, `next to the cookie box`,
`between the plate and the ramekin`, or `in the top drawer` in the Pick prompt.
Do not silently switch to a nearer same-class object.

For a task that requests multiple interchangeable objects of the same class,
create a provisional `active_target_id` when acting on an unfinished physical
instance. Bind it using the best available observation history, initial/source
relation, appearance, and current support. Before secure capture, use this ID
to keep staging and verification consistent; do not switch merely because
another instance is easier or nearer.

If Pick positively succeeds on a different unfinished but task-interchangeable
instance, rebind `active_target_id` to the physical instance actually held and
continue to place it. Do not reject a valid grasp solely because it differs
from the provisional ordering. This rebind is allowed only after opposing-
finger capture and unsupported lift are positively verified, and only when the
task gives all candidate instances the same destination relation. It is not
authorized by approach, overlap, uncertain contact, or a failed Pick.

After secure capture, keep the resulting lock through positive placement
completion. A drop, release outside the goal, stalled Place, relocation, or
temporary occlusion does not clear that confirmed lock. Recovery and repeated
atomic instructions must continue to name and ground the same held-or-dropped
physical instance.

Only after task verification positively confirms that the active instance now
satisfies its destination relation may PLAN mark it complete, protect it from
further manipulation, clear the lock, and select a distinct unfinished
instance. In an interchangeable `both objects` task, words such as `first`,
`second`, or `remaining` denote completion order. They permit the one
post-capture rebind above, but never authorize reassigning a dropped confirmed
instance. If identity becomes uncertain after capture, jointly relocalize the
active instance and the other candidates using the cached history and
exclusions; keep the lock pending rather than switching by default.

This interchangeable-instance rule does not weaken identity-specific tasks.
When the mission binds an object by color, initial support, left/right role, or
a particular object-to-destination mapping, preserve that semantic identity
and mapping throughout; it overrides completion-order interchangeability.

For task-level left/right relations, use the configured LIBERO task frame:
`task_right_world = [0, 1, 0]` and `task_left_world = [0, -1, 0]`. Preserve the
verbal relation in the Place instruction. This convention identifies the goal
direction; only the explicitly armed relative-position route may turn fresh
reference/support geometry into one rule-based transport sequence.

The `object_location` specialist does not inherit this profile. Make each
request self-contained with the target's full identity, original relation, and
relevant exclusions. Pass the same identity to `task_verification`.

## Tool Responsibilities

- `vla_execute`: the only normal robot-control tool for these seven experts;
  it receives one atomic instruction and one matching `skill`.
- `object_location`: optional observation-only grounding of identities and
  destinations. Its output may define one optional measured high source
  staging pose before Pick, the armed relative-position source and destination stages,
  the required bowl/wine-bottle destination stage, or one fresh skill-target
  pose after verified no progress, but must not drive any other rule-based
  motion.
- `task_verification`: authoritative observation-only input for completion and
  progress-driven PLAN transitions; `uncertain` does not arm ordinary
  relocation, but may enter the single vertical Pick deadlock escape when all
  of its current-state gates hold, and does not erase a recovery previously
  armed by fresh verified no progress.
- For moka-pot missions, the VLA-only override permits no robot-control tool
  other than `vla_execute`; the remaining tool permissions below do not apply.
- `attach`: permitted once for an optional measured high non-contact source
  staging motion before Pick, for the armed relative-position route, for the required
  segmented bowl/wine-bottle destination stage, and once for any skill after
  all verified no-progress gates above are satisfied. It is otherwise
  prohibited between learned phases and for recovery.
- `move_to_pose` and `move_linear`: prohibited on the nominal path and between
  learned phases except as position-only primitives for the explicit routes
  above, including the single vertical Pick deadlock escape and the bounded
  open-top or fixture-entrance recovery.
  `set_gripper` remains prohibited for every staging and retreat route except
  for the single confirmed closed-empty Pick reset and the single verified
  open-container Place release defined above.
