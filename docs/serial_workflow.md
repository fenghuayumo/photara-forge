# Serial photo-to-scene workflow

`workflow` connects scene interpretation, SAM3/MoGe perception, per-object
modeling/refinement, rigid assembly layout, evaluated Blender geometry review,
typed materials, lighting and final acceptance. The default is a file handoff
to the current agent; an external vision-model command can automate handoffs.
The workflow does not bundle a model SDK or claim arbitrary-image convergence.

## Run and recover

Copy `examples/workflow/scene.json`, supply `reference.png`, model checkpoints
and optionally `blender` (or set `BLENDER_BIN`). All input paths resolve relative
to the config. Use a new output directory:

```powershell
python -m photara_forge workflow --config examples/workflow/scene.json --out runs/scene_workflow
python -m photara_forge workflow --config examples/workflow/scene.json --out runs/scene_workflow --resume
```

Exit code 0 means all configured gates passed; 2 means `awaiting_agent`; 1 means
failure or `needs_review`. A handoff returns a request path and response path.
Inspect the request and its images, write the response JSON, then resume. This
is continuation of already authorized modeling, not a user approval barrier.
For unattended execution set `agent_command` to an argv array, e.g.
`["python", "D:/tools/my_vision_backend.py"]`. The backend receives request and
response paths as its final arguments. It must inspect images, not merely assert
that they exist. Agent timeout defaults to 300 seconds.

`workflow.json` records ordered stages, attempts, outputs, hashes and current
status. A passed stage is never rerun on normal resume. A pending stage resumes
the same request; a failed stage starts a new attempt. Native substage caches
avoid repeating completed object models or Blender exports while awaiting review.
Passed artifacts are hashed and verified before resume. Changed image/config
inputs require a new run. Do not edit a passed checkpoint.

To revisit a mask, shape or layout decision:

```powershell
python -m photara_forge workflow --config examples/workflow/scene.json --out runs/scene_workflow --resume --retry-from components
```

That stage and every downstream result are invalidated. Attempts and historical
mesh/blend assets remain intact. Changing thresholds or segmentation indices in
the config requires a new run; it cannot retroactively make an old run pass.

## Agent protocol

Every request includes `protocol`, `task`, the retained input `image`, the full
`description`, `requirements` and numeric tolerances. Paths are absolute.
Responses are data, never generated Python. Each request also includes relevant
scene files, images, metrics or stage results. The following response fields are
the executable contract.

### interpret_scene

Return `inventory`:

```json
{
  "inventory": {
    "assumptions": ["Absolute size is unknown without a scale anchor"],
    "objects": [{
      "id": "cabinet",
      "label": "glass-front cabinet",
      "prompt": "glass-front cabinet",
      "evidence": ["Two framed doors and shelves visible in reference"],
      "requires_support": true,
      "support_morphology": "Four narrow feet visible below the carcass",
      "surfaces": [{
        "id": "cabinet_glazing",
        "object_label": "transparent door panes",
        "category": "glass",
        "confidence": 0.8,
        "evidence": ["Shelves visible through panes"],
        "alternatives": ["transparent_plastic"]
      }]
    }]
  }
}
```

Include every modeled object and room surface, and all material surfaces of each
object. The abbreviated example is not a complete cabinet inventory. IDs use
1..64 ASCII letters/digits/underscores/hyphens and remain stable. Surface IDs are
globally unique. Supported material categories and optional `initial`/`refine`
fields follow [material appearance](material_appearance.md).

Perception uses `part_union` by default: SAM segments each inventory prompt;
selected object masks are merged into the target mask. The `perception` config
can supply `part_instance_indices` to select verified instance indices. Individual
selected masks, selection scores and geometry evidence remain in the bundle.
Missing/empty objects fail rather than disappearing silently. SAM instance
selection must be reviewed; union mode does not solve instance ambiguity.

### review_perception

Return `approved` and `checks`, keyed by `mask:<object_id>` for every object and
`camera_scale_frame`. Each check is `{"passed": true, "evidence": ["..."]}`.
Open the selected masks, RGB and perception metadata. MoGe's image-up frame is
not a recovered room ground plane, and metric predictions are not measurements.
If these assumptions cannot support the intended room reconstruction, stop and
correct perception/calibration rather than claiming the frame is valid.

### model_object and refine_object

`model_object` returns `scene`, a complete SceneGraph JSON for that object in the
shared reference world frame. Use globally unique component IDs, Z-up/metres,
separate surface parts, bounded scalar edit permissions and supported geometry
families. Record local assembly constraints. Cross-object floor/wall constraints
belong to assembly. Do not reuse component IDs between objects.

`refine_object` uses the existing modeling operation protocol: `diagnosis`,
boolean `done`, and bounded scalar `actions` OR `operations` with
`plan: {stage, rationale, evidence}` with stage `proportions`,
`parts_and_connections` or `detail`. The runtime supplies the executable modeling skill
and family catalog. Candidate mesh/regression gates and serialized replay run
before commit. A done response cannot modify geometry and must also meet numeric
acceptance. Budget exhaustion always remains `needs_review`.

The numeric tolerances are `min_view_iou`, `min_geometry_overlap`,
`max_final_depth_error`, `max_final_normal_error`, `max_final_point_error`.
Depth/point errors use existing evaluator normalization, angles use degrees.
They apply to available evidence, not hidden geometry. Current isolated-object
fitting has no amodal occlusion inference: heavily occluded objects may fail;
do not remove unseen geometry or change scoring regions to manufacture a pass.

When an edit-free review identifies unresolved evidence and no justified bounded
edit, return `done: false`, `needs_review: true`, `diagnosis`, and a nonempty
`unresolved_evidence` list, without actions or operations. This stops components
at `needs_review`, retains the current scene and actual numeric acceptance, and
does not advance to materials or declare modeling complete.

### assemble_scene

Return these fields:

- `groups`: exactly one `{id, parts, bounds}` per inventory object, including
  floor/walls. `parts` must be the entire modeled component. `bounds` permits
  world translation deltas `x/y/z` and `yaw_deg`; each `[low, high]` must contain
  zero. Empty bounds make an assembly fixed. Shape, scale, pitch/roll and internal
  transforms remain fixed during joint Powell layout search.
- `spatial_constraints`: scene-level relation declarations using actual component
  IDs. Local constraints are retained. Include room, wall contacts and support
  relationships; see [layout contracts](layout_optimization.md).
- `required_supports`: unique component IDs, including every module-to-foot/
  frame/plinth and each support-to-floor link. Each support-requiring inventory
  object must have at least one entry; this mechanical check is supplemented by
  agent review of support completeness. Do not use arbitrary gap-filling blocks.
- `surface_bindings`: map each surface hypothesis ID to nonempty component IDs
  belonging to its object. Every component receives exactly one material
  hypothesis. Split mixed-material geometry before this stage.
- `parts`: one mapped-part config per inventory object, with `name`, complete
  `objects`, and `structural_features` for evidenced openings/dividers or
  `no_internal_features: [evidence]` where no internal feature check applies.
  The workflow sets reference masks and geometry IoU thresholds. Feature polygons
  are reference annotations, not polygons derived from the generated model.
- `material_parameters`: optional material-only bounded search declarations.
  Category defaults provide candidates when omitted. Material names default to
  `PF_<surface_id>` unless a hypothesis specifies `material_name`.
- `lights`: initial AREA/POINT/SUN definitions, each with unique `name`, `type`,
  `location`, `rotation_euler` (radians), `color` (linear RGB), `energy`, optional
  positive `size`. Initial world illumination is neutral with strength .3.
- `lighting_parameters`: nonempty bounded `light`/`world`/`scene` search
  declarations. Named lights must exist. These run after materials, using the
  exact winning material-stage blend.

Layout scores both the scene and semantic object masks in a shared z-buffer.
All numeric image/spatial gates must pass. It is a bounded local solver and may
need a better initial pose or a new component hypothesis.

### review_geometry

The runtime exports and opens Blender, prepares a Cycles scene, renders an actual
top inspection view and checks mapped object masks and spatial relations using
evaluated Blender vertices. All numerical failures block appearance stages.
Return `approved` and evidence-bearing checks for `solid_thickness`,
`shared_assembly_planes`, `support_morphology`, `support_inventory_complete`,
`room_contacts_top_view`, `internal_structure`. A claim in JSON does not prove
that a model looked at images; the backend/current agent must perform the review.

### Materials, lighting and review_final_scene

Native `appearance-align` first initializes typed material hypotheses and fits
only material parameters. Then a separate run fits only lights/world/exposure
without reinitializing materials. Both retain fixed-geometry fingerprints and
spatial/structural checks. `improved`/`unchanged` are search outcomes; final
acceptance is still pending. Nonempty mapped interiors are required for fitting.

After fitting, Blender masks/spatial checks run again. `review_final_scene`
returns `approved` and evidence-bearing checks for `whole_scene_likeness`,
`materials`, `lighting`, `geometry_preserved`, and `requirement:<id>` for each
configured text requirement. Failed/unknown checks stop at `needs_review`.
The final blend/render paths and acceptance scope are retained in the manifest.

The workflow is serial with explicit repair/retry points. It does not automatically
replan after every failure, infer all physical supports, optimize camera pose,
certify stability/collisions or reconstruct hidden geometry. Those limitations
remain explicit even when all configured checks pass.

### Prepared multi-view references

A workflow config may specify `reference_bundle` (relative to its config file).
This replaces single-photo inference with an existing `ReferenceBundle`; it does
not bypass `perception_review`. All referenced assets are hashed as run inputs
and copied into the perception checkpoint, including per-object masks. Every
view must include every inventory mask (empty masks can represent absence).
Camera conventions, units, distortion correction, world-up, scale provenance and
object identities still require explicit review before component fitting. Use a
new run if the bundle or any source asset changes. An isolated furniture run may
be used for partial delivery; it does not certify full room layout or contacts.
