---
name: planning
description: Inspect current scene images, combine visual evidence with the task instruction, then plan coarse subgoals and execute them reactively using a branch stack for recovery.
always: true
---

# Planning

For any multi-step embodied task, track progress in `PLAN.md`. It holds the whole state; you drive the transitions. Update it only with `update_plan`; `write_file`, `edit_file`, and `exec` must not modify `PLAN.md`.

## Observe Before Planning

Before creating a new mission plan or rewriting the Main Line, call `observe_scene` and inspect every returned CURRENT camera image. The tool discovers image paths from the workspace observation manifest; no camera filenames are needed in this skill.

Combine the original task instruction with those current images to identify the intended targets, reference objects, visible states, spatial relations, and access constraints. Preserve the user's requested goal and target identity. Choose the Main Line, Active Targets, Intended Changes, and Done Criteria from both the instruction and the observed scene.

Include only phases still needed in the current scene. For example, if the requested drawer is already open enough to use, plan the remaining manipulation directly. If a target or prerequisite is occluded or ambiguous, keep the relevant step conditional and obtain the needed observation or specialist evidence before acting. Use calibrated localization when coordinates are needed.

Receive actual images before calling `update_plan` with `new_mission` or `replan`. If observation fails or no usable images are available, resolve the observation problem or report the blocker before committing a scene-dependent plan.

## Planning Model

- **Main Line**: an ordered list of coarse subgoals (milestones). Do not pre-expand them into concrete robot actions; choose the primitive and action count when executing the current phase.
- **Active Target**: the specific object or mechanism the current subgoal intends to affect. Keep it explicit so motion of a different object is not mistaken for progress.
- **Intended Change**: the task-level change expected from the current subgoal, such as a bowl being lifted or a drawer becoming open enough to use.
- **Done Criterion**: a practical, observable condition showing that the intended change has been established.
- **Pointer**: the one main-line subgoal currently in progress.
- **Branch Stack** (LIFO): temporary recovery subgoals pushed when the main-line approach fails or the scene regresses. An empty stack means execution is on the Main Line.

## Execution Loop

1. **Observe and plan** — on a new task, first call `observe_scene`, inspect the current images, and combine them with the original task instruction. Then call `update_plan` with `update_kind="new_mission"`, the Mission, and a short Main Line of coarse milestones grounded in that scene.
2. **Recover context** — read `PLAN.md` first every turn and identify the current focus: the Branch Stack top when non-empty, otherwise the Pointer subgoal.
3. **Bind the target** — keep the current Active Target and Intended Change in mind before choosing an action.
4. **Act** — work only on the current focus. Choose rule actions or the active model-policy action at execution time according to the embodiment guidance and the needs of the current phase.
   A `vla_execute` instruction or WAM `phase_instruction` must name only the
   current focus and must not include future subgoals. The evaluator supplies
   WAM's complete task instruction separately.
5. **Refresh robot state** — immediately after every `execute_robot_action` result, use `read_file` to read the current `ROBOT_STATE.md`. The copy in the original context is stale once the controller has executed an action. Perform this refresh before any PLAN update, visual verification, subagent call, or next robot action.
6. **Check terminal state** — apply any environment-specific terminal-success rule first. A confirmed full-mission success ends the execution loop immediately; do not continue reasoning about subgoals or call another tool.
7. **Reassess** — only when the full mission is not complete, compare the observed change with the current Done Criterion.
8. **Update** — advance or pop when the subgoal is done; otherwise update Retries and recovery state before acting again.

When the active embodiment profile requires nominal destination staging for a
held-object class, include it as a coarse Main-Line milestone between Pick and
Place at `new_mission` time. In the LIBERO seven-skill full-phase profile this
means every bowl or wine-bottle placement uses `Pick -> Stage held object near
destination -> Place`. Arming the milestone before Pick authorizes the
profile's observation-only destination measurement and its single segmented
post-Pick attach route; it does not authorize contact or release outside Place.

## Verification-Driven Replanning

After every model-policy rollout, refresh `ROBOT_STATE.md`, then delegate one
focused `task_verification` request for the active PLAN focus. Supply its Active
Target, Intended Change, Done Criterion, semantic skill, and local instruction.
Request both the current completion predicates and a previous/current progress
comparison. Treat the returned structured `output.outcome` and
`output.progress` as the transition input; do not replace them with intuition
from the action result or exhausted step budget.

- `outcome: achieved`: mark the current focus done, pop its branch or advance
  the Pointer, and do not relocate or repeat the completed skill.
- `outcome: uncertain` or `progress: uncertain`: keep the focus active, acquire
  fresh evidence, and verify again. Do not increment Retries and do not start a
  new relocation from uncertainty alone. If a relocation branch was already
  armed by an earlier fresh `progress: none` result, do not discard or re-prove
  that trigger after an evaluator continuation. Continue its current-state
  safety gates. For a verified-held object partly occluded by an open-top
  receptacle, those gates may authorize the attach skill's guarded vertical
  extraction; this is continuation of the existing recovery, not motion
  authorized by uncertainty.
- `outcome: not_achieved` with `progress: meaningful`: keep the focus active,
  record the evidence with `update_kind="progress"`, and allow one bounded
  continuation of the same semantic skill. Do not relocate while useful motion
  is visible.
- `outcome: not_achieved` with `progress: none`: increment the active main-line
  subgoal's Retries using `update_kind="progress"`, then push one relocation
  recovery branch for that same semantic skill. Its subgoal must state
  `Re-localize and safely stage for <skill>` and its Done Criterion must require
  a freshly measured, collision-free, non-contact staging pose. Work only on
  that branch: call `object_location` for the active target, use the profile's
  single attach relocation, verify arrival, pop the branch, and rerun the same
  semantic skill with the same atomic instruction. If the exact subtarget has
  no reliable coordinates but its enclosing parent or relation reference has a
  reliable measured pose and bounds, use the profile's parent-geometry proxy
  rule instead of treating segmentation failure as immediate termination.
- a failed verification call, missing structured output, `not_assessed`, or
  stale/reused comparison is not evidence of no progress. Reacquire evidence;
  never relocate from a verifier failure.

Apply this mapping to every configured semantic skill. Relocation changes the
physical setup, not the task semantics: it must not rename the main-line
subgoal, reset Retries, skip the Done Criterion, or switch to another LoRA
expert. Only one relocation-and-rollout cycle is allowed for one verified
no-progress decision; verify again before any further recovery.

### Parent-Geometry Proxy for Missing Subtarget Coordinates

Use this fallback only after one normal localization and its bounded focused
retry fail to produce the exact active subtarget. The localization result must
still provide a semantically verified enclosing parent, support, destination,
or relation reference with finite world-frame center, orientation, and full
size. Examples include a caddy for an unsegmented compartment, a drawer front
for an unsegmented handle, a stove body for an unsegmented control, or a bowl
for an unresolved interior region.

Derive a conservative proxy in the measured parent-local frame. Default to the
center of its upper footprint. If the requested front/back/left/right subregion
and the corresponding parent-local axis are explicitly established, offset
from the center by at most `0.25 * parent_size` along that axis, toward the
semantic side. Transform this local point through the measured parent pose and
use the world-vertical top of the oriented bounds. Never infer a semantic side
from image left/right, an arbitrary world axis, or the parent's longest axis.

The proxy is a coarse observation/staging region, not the missing subtarget's
claimed pose. Attach may move only to a high non-contact point above it under
the profile's clearance rule. If the semantic axis is unresolved, use the
parent's upper-center proxy without a lateral guess and let the same VLA skill
select the subtarget visually. If the parent pose, extent, reachability, or
required gripper state is unreliable, keep the recovery branch active and do
not move. For a held object partly inside an open-top receptacle, hidden lower
clearance alone is not positive collision evidence: use the profile's guarded
vertical-extraction test before deciding whether horizontal staging is safe.
Explicit pinning, an undercut/closed top, deformation, fixture displacement,
lost grasp, or a failed/non-convergent extraction remains a hard stop.

Do not terminate a live evaluation solely because the target or contact is
occluded while a previously armed bounded recovery has not been attempted and
the action budget remains. Finish that recovery decision: execute its permitted
guarded action, or record the specific positive hazard or exhausted recovery
limit that makes every permitted action unsafe.

## Practical Completion Judgment

An action reported as completed only means that its execution ended; it does not automatically complete the current subgoal.

Judge completion at the task level rather than demanding perfect geometry. Mark a subgoal done when the intended target and relation are clearly established and there is no obvious contradictory outcome. Small offsets, imperfect centering, or a non-ideal pose should not trigger extra correction when the result is already functionally adequate. Avoid disturbing an acceptable result merely to make it look perfect.

Keep the subgoal active when the intended effect is clearly absent. Motion of the wrong object is regression, not progress. When the result is genuinely ambiguous, prefer a brief reassessment or a low-risk verification action before committing to a more disruptive next phase.

Examples of practical completion include a bowl remaining on a plate without being perfectly centered, a bottle resting securely on a cabinet without being perfectly upright, or a drawer being open far enough for the next manipulation without being fully extended.

## Retry and Recovery

- Increase `Retries` when an action fails, completes without meaningful progress toward the Intended Change, or affects the wrong target.
- `Retries` never decreases for a retained semantic subgoal. Do not rename a subgoal or use replan merely to reset its counter.
- Once a subgoal reaches **`Retries >= 2`**, do not repeat the same approach. Change the action strategy, push a useful recovery subgoal, or rewrite the Main Line.
- If the Branch Stack grows deeper than 2, simplify the recovery plan or report that intervention is needed rather than adding more nested recovery steps.
- While the Branch Stack is non-empty, work only on its top. When its Done Criterion is met, pop it and leave the main-line Pointer where it was. Reassess the interrupted main-line subgoal before continuing.
- Once a model-policy call starts a contact-sensitive subgoal, keep policy control until the Done Criterion is met, the target is confirmed lost, or a safety retreat is required. Do not insert a speculative target-directed rule move.
- Use `move_to_pose` or `move_linear` only for a coarse pre-position, verified-held-object transit through clear space, or a safety clearance retreat. A recovery branch does not reset this move budget.
- Before every rule move, record its purpose as pre-position, transit, or clearance and give it an observable Done Criterion.

## Plan Update Rules

Every `update_plan` call supplies the complete desired state:

- Use `progress` for normal status, Pointer, Retries, push, and pop changes. It cannot rewrite the Main Line.
- Use `replan` only when intentionally rewriting the Main Line. First call `observe_scene` and combine the fresh images with the original Mission to choose the revised remaining subgoals.
- Use `new_mission` only for a different task, or to restart the same task after its previous plan completed.
- Keep `branch_stack` in bottom-to-top order; the final item is the active top.
- A completed plan uses `Pointer = len(Main Line) + 1`.

## Hybrid Task Example

For "open the drawer and put the bowl inside", if the current images show a closed drawer and the bowl resting outside it, a coarse Main Line may be:

1. **Open the drawer** — Active Target: drawer handle; Intended Change: the drawer becomes open enough to use. A pose-sensitive approach and opening phase may be handled by the active model policy.
2. **Grasp the bowl** — Active Target: bowl; Intended Change: the bowl is carried with the gripper. Attach may perform the coarse approach and the active model policy the fine grasp.
3. **Move the bowl near the drawer** — Active Target: open drawer; Intended Change: the grasped bowl reaches a useful pre-placement region. Attach may perform the clear-space transport.
4. **Place the bowl inside** — Active Target: bowl and drawer interior; Intended Change: the bowl remains inside the drawer. The active model policy may perform the fine placement; a functionally adequate placement is sufficient.

The action examples are selected only when each phase becomes active; they are not a fixed action script embedded in the Main Line.
