# Reference-conditioned scene layout optimization

`layout-align` optimizes object placement against an existing reference bundle.
It keeps the camera and each object's local mesh/shape parameters fixed. It
jointly searches explicitly permitted translation, Euler rotation and scale axes.
It does not extract objects, camera calibration or spatial relationships from a
raw photograph; prepare the reference bundle and initial scene first.

## Research basis and implementation scope

Relevant approaches separate object reconstruction from layout refinement:

- [End-to-End Optimization of Scene Layout (CVPR 2020)](https://arxiv.org/abs/2007.11744)
  represents relations with scene graphs and refines layouts against depth and
  semantic projections.
- [PSDR-Room (2023)](https://arxiv.org/abs/2307.03244) optimizes scene parameters,
  including object poses, to match a reference photograph using differentiable
  rendering.
- [REPARO (ICCV 2025)](https://openaccess.thecvf.com/content/ICCV2025/papers/Han_REPARO_Compositional_3D_Assets_Generation_with_Differentiable_3D_Layout_Alignment_ICCV_2025_paper.pdf)
  reconstructs individual objects and then aligns their translation, rotation
  and scale using differentiable layout optimization.
- [Holistic 3D Scene Understanding (CVPR 2021)](https://arxiv.org/abs/2103.06422)
  combines object/layout estimation with a physical violation loss to discourage
  intersections.

This implementation is a small derivative-free baseline built around the
existing software rasterizer, not a reproduction of these learned or
differentiable methods. It minimizes

`1 - reference_score + spatial_weight * spatial_penalty`.

The existing reference score includes silhouette, part masks and boundary
agreement, with learned geometry priors included when the reference declares
them. Spatial distance violations are normalized by the initial scene bounds
diagonal; angle and footprint-coverage violations have separate normalized
terms. The weighted objective guides search, but never replaces hard acceptance.
Powell search uses normalized bounded variables and a fixed evaluation budget.
It is a local method; large pose errors, rasterization plateaus and occlusion can
require better initialization, more evaluations or a later global/multistart
solver. Shape refinement and appearance fitting remain separate stages.

## Scene declaration

Declare `metadata.required_supports` in a SceneGraph, or `required_supports` in
an appearance configuration, as the list of objects that must have an explicit
`supported_by_plane` constraint. Missing declarations fail the support coverage
check; declared but failing contacts also fail the spatial gate. Declare both
carcass-to-plinth and plinth-to-floor links. An omitted inventory remains
`unverified` for support coverage even if the supplied contact checks pass.

Room furniture can be initialized with the explicit upright wall placement
helper in `photara_forge.scene.placement.place_against_wall`. It returns one
rigid/uniform-scale transform for an assembly, preserving its internal geometry
while aligning its declared rear normal, rear clearance and floor support.
Supply measured/inferred wall and floor hypotheses explicitly; this helper does
not infer them. Validate the resulting evaluated Blender geometry with
`flush_to_plane` and `supported_by_plane`. Rectangular target faces may be
rotated in world space; the footprint frame follows their actual edges.

Declare relations at the top level of the SceneGraph JSON, using stable part IDs:

```json
{
  "spatial_constraints": [
    {
      "name": "object_on_table",
      "type": "supported_by_plane",
      "source": "object",
      "target": "table",
      "source_normal_local": [0, 0, -1],
      "target_normal_local": [0, 0, 1],
      "distance_tolerance": 0.002,
      "angle_tolerance_deg": 1,
      "min_contact_coverage": 0.95
    },
    {
      "name": "right_object_clearance",
      "type": "clearance_along_axis",
      "source": "right_object",
      "target": "object",
      "axis_world": [1, 0, 0],
      "min_clearance": 0.01
    }
  ]
}
```

Each movable part must list its permitted scalar transform axes and bounds:

```json
{
  "modifiable_parameters": [
    "transform.position.x", "transform.position.z",
    "transform.rotation_euler_deg.z"
  ],
  "parameter_bounds": {
    "transform.position.x": [-0.5, 0.5],
    "transform.position.z": [0.0, 1.0],
    "transform.rotation_euler_deg.z": [-45, 45]
  }
}
```

Unlisted axes and protected parameters stay fixed. Scale bounds must be positive.
Normals declared in local coordinates follow the candidate's rotation and
inverse-transpose scale transform. World normals remain fixed directions; use
local normals to identify rotating object faces. Direct Blender appearance
configs currently require world normals because they do not carry SceneGraph
part transforms.

`supported_by_plane` selects outward extreme faces (`max`), checks opposing
normals, face parallelism, distance, footprint coverage and that the whole source
body remains on the outward side of the target plane. This is geometric support,
not gravity simulation or a stability/strength certificate.

`clearance_along_axis` requires the source's minimum projection along the given
world axis to exceed the target's maximum projection by `min_clearance`. It can
express directed spacing/ordering and certifies separation along that axis.
It is not a general closest-surface distance or arbitrary collision test.

The original `flush_to_plane` and `parallel_to_plane` relations remain available.
Planar checks use extreme vertices and rectangular projected footprints. They
cannot certify true contact area on holes, concave faces or curved surfaces.
Complete collision detection needs mesh topology and a dedicated narrow phase;
it is not implemented here. Tolerances and clearances use scene world units;
single-photo metric scale requires an external scale anchor. Relations are
explicit hypotheses supplied with the scene, not facts inferred from a photo.

## Alternating shape and layout refinement

Use `alternating-align` when a part's shape and its placement need to change
together:

```powershell
python -m photara_forge alternating-align --scene scene.json --reference reference/bundle.json --out runs/alternating --rounds 4 --layout-evaluations 60 --shape-evaluations 60 --patience 2
```

Each round first proposes a layout update with fixed shapes, then a shape
update with fixed transforms. Shape variables are bounded editable scalar
parameters outside `transform.*`; layout variables are bounded editable
transform axes. Original edit permissions, bounds, protected parameters,
camera calibration, relation declarations and part IDs remain intact.

A shape change may temporarily break support or contact. When layout variables
are available, the shape proposal temporarily defers the spatial penalty;
it is followed by layout repair before scene-level acceptance. Layout search
also evaluates analytic translation seeds from planar distance/clearance
residuals, using only permitted position axes and respecting their bounds.
This avoids relying on pixel-error line searches to discover a narrow contact
tolerance. Seeds receive the same geometry and image checks as all other
candidates; a correction is never committed just because it is analytic.

Both stages use the existing rasterized scene evaluator. A transaction must
satisfy hard mesh/spatial checks, score improvement and reference regression
guards before it replaces the current scene. If the initial scene violates
hard constraints, restoring validity may spend at most 0.01 image score by
default, while retaining the reference regression guards. Once absolute final
acceptance has been achieved, later transactions cannot lose it. Regression
guards also compare against the initial fit to limit cumulative drift.

Rejected proposals and failed repairs never seed the next stage or round.
Only committed states appear in top-level `scene.json`/`report.json` and
`checkpoints/`; all proposals and repair outputs stay under their round
directories for diagnosis. `alternating_result.json` records stage decisions,
scores, spatial reports, evaluation counts, settings and termination reason.
The initial scene is retained when no proposal is accepted. A successful final
status requires the same absolute acceptance checks as geometry refinement;
exhausting rounds or failing to improve does not make an invalid scene pass.

The loop stops after the round limit, the configured number of full rounds
without accepted changes, or a perfect accepted reference score. If only one
parameter group is editable, it runs only that group. Empty edit policies,
invalid settings and mismatched scene/reference units or world-up conventions
are rejected. All optimization uses the supplied reference bundle; it does
not run raw-image perception or optimize the camera, materials or lights.

Each shape transaction can run two searches (shape, then layout repair), in
addition to the round's first layout search. Thus the search budget is at most
`rounds * (2 * layout_evaluations + shape_evaluations)` plus initial and
transaction-verification evaluations. These budgets bound search effort,
not convergence or success. Strong occlusion and rasterization plateaus still
limit this local optimization baseline. General mesh collision detection and
physical stability remain outside its acceptance scope.

## Running layout alone and inspecting results

```powershell
python -m photara_forge layout-align --scene scene.json --reference reference/bundle.json --out runs/layout --max-evaluations 100 --spatial-weight 10
```

The output directory must be new or empty. Outputs include `scene.json`,
`report.json` and `layout_result.json` with the evaluation history, objective
terms, spatial status and acceptance failures. The saved scene is the
highest-image-score candidate that passes final acceptance. If none passes,
the best search candidate is saved for diagnosis with `status=failed` and a
nonzero CLI exit code. A valid initial candidate remains eligible throughout
search. The input scene and camera are never modified in place.

Spatial reports also participate in ordinary geometry controller candidate
rejection and final acceptance. Declared relations that fail, remain unresolved,
or lack evaluation evidence block acceptance. With no relations declared,
spatial status is `unverified`; visual agreement alone does not certify layout.
The ordinary coordinate-repair controller does not automatically invoke this
joint layout solver. Use `alternating-align` for the combined loop, or run
`layout-align` separately before subsequent shape refinement.
