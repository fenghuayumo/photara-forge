---
name: photara-scene-workflow
description: Reconstruct a Blender scene from reference photos and text using Photara Forge perception, per-object modeling, constrained layout, materials, lighting and recorded acceptance. Use for scene reconstruction, rather than character sculpting.
---

# Photo-conditioned scene workflow

Use the repository's `photara_forge.workflow` state machine. Read
[the protocol](../../../docs/serial_workflow.md) before creating a config or
answering a workflow request. Run commands from the repository root.

Start with the reference image, description and individually identified textual
requirements. Initialize `python -m photara_forge workflow --config <config>
--out <new-run>`. Without `agent_command`, the tool stops at `awaiting_agent` and
returns exact request/response paths. Read the request, inspect its referenced
images and evidence, write the JSON response, then run the same command with
`--resume`. A request is an agent handoff, not a permission request. With an
external backend, it must actually forward the images and instructions to its
vision model; merely reading filenames is insufficient.

Perform the workflow serially:

1. Identify objects, including modeled floor/walls. Give stable object and surface
   IDs, segmentation prompts, material hypotheses, confidence, alternatives,
   evidence and support morphology. Distinguish observations from assumptions.
2. Execute SAM3/MoGe and inspect every selected mask. Check the scale and camera
   frame: image-up is not a recovered ground plane. A wrong mask or frame needs
   correction before fitting. Never call SAM scores material confidence.
3. Build each object with separate surface parts, shared assembly planes and real
   thickness. Use the supplied operation catalog. Inspect metric feedback and
   all views after edits. `done` requires an edit-free review and passing numeric
   tolerances. Occluded/hidden shapes remain uncertain; do not distort complete
   objects solely to imitate a visible fragment.
4. Declare complete rigid assembly groups, each module-to-support and support-to-
   floor link, upright room geometry and rear-face wall contacts. Include room
   surfaces in layout. The layout solver preserves internal assembly transforms.
5. Inspect evaluated Blender vertices, internal feature masks and the actual top
   render. Support coverage checks only the declared inventory. Review whether
   feet/frame/plinth/wall suspension matches the photograph, and whether every
   required support has been identified.
6. Initialize per-surface material categories and refine materials with fixed
   geometry. Then refine lights/world/exposure from the material-stage blend.
   Keep structural mismatches out of appearance explanations.
7. Compare the final image to the reference and check every textual requirement,
   geometry receipts and visual quality. Failed or unknown checks remain failed.

Inspect `workflow.json` and the current stage's report when a stage stops. Use
`--resume --retry-from <stage>` to repair an earlier interpretation, representation
or layout; downstream stages are invalidated and historical assets retained.
Changed task inputs/tolerances require a new run. Do not edit passed checkpoints.
Do not claim success from render execution, search improvement or budget exhaustion.

The runtime's bounded operation catalog does not support arbitrary sculpting or
Boolean editing. Describe unsupported geometry and retain `needs_review`; do not
silently substitute a coarse blockout. Read `docs/material_appearance.md` and
`docs/layout_optimization.md` for material and spatial contracts when relevant.

For robot-video grasp tasks, run the `video-sim` alignment stage before any new
contact solve (see `docs/video_simulation.md`). Identify each grasp region and
both jaw pads in synchronized visible views. Check the current metric geometry,
base/URDF pose, table support and projected landmarks. Include contact-only
grasps in the inventory. Record occluded or unresolved views. After a geometry,
camera, trajectory or capture-time change, recheck against the updated inputs.
For custom backends invoke the same preflight before stepping physics, then
recheck acquisition against the actual moving prop. Report preflight and
dynamic hold/deposit outcomes independently.
