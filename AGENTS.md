# Agent workflow for Photara Forge

This repository provides tools that the agent orchestrates. A single end-to-end
CLI is not required for the agent to execute the workflow.

For a photo-conditioned modeling request, inspect the current code and use:
SAM3 instance/part segmentation -> MoGe geometry/camera reference -> component
modeling -> constrained scene layout -> typed material initialization ->
appearance refinement -> geometry and visual acceptance.

Do not substitute a hand-written Blender blockout for these stages and report
the task complete. Retain the input image, selected masks, perception evidence,
parameterized components, optimization decisions and actual acceptance status.
Keep checkpoint mesh assets immutable; do not overwrite assets referenced by
historical scene checkpoints.

At reference interpretation time, use visual reasoning to record each part's
object label and per-surface material hypothesis, evidence, confidence and
alternatives. SAM scores are not material confidence. Bind mixed-material
objects as separate glazing, frame, hardware and other surface objects. Follow
docs/material_appearance.md and use material_assessments or material_priors in
appearance-align to initialize the material category before refining it.

Before appearance fitting, check shared assembly planes, actual nonzero solid
thickness and support/contact relationships. Individually projected polygons
and water-tightness alone do not establish a coherent physical assembly.
Recheck constraints after layout changes. Do not hide geometry defects by
changing albedo, glass opacity, lighting or the scoring regions.

Include the room in placement contracts: upright walls, a shared ground plane,
cabinet rear faces parallel and close to their walls, and cabinet bases supported
by the floor. Do not independently push walls away to avoid occlusion. Fit room
and furniture jointly, preserve internal assembly transforms, and verify actual
evaluated Blender vertices after layout. Provide a top inspection view for wall
contacts when the reference-camera image hides the gap.

A render succeeding, a search exhausting its budget, or one image metric passing
does not establish overall completion. Report remaining failed checks plainly.
