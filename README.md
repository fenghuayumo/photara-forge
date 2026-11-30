# Photara Forge

## Video-reference robot simulation

`python -m photara_forge video-sim --config <demo.json> --out <new-run>`
orchestrates synchronized reference frames, URDF replay/bounded IK, StiffGIPC
contact simulation, coherent Blender animation baking, declared physical checks,
multi-camera MP4 rendering and explicit visual acceptance. Supports resume and
stage retries. See [the Chinese workflow guide](docs/video_simulation.md) and
[configuration examples](examples/video_sim/template.json). New recordings need
reviewed scene/camera/metric registration and measured joints or prepared motion;
this is not an arbitrary RGB-to-robot-motion estimator.

## Serial scene workflow

Use `python -m photara_forge workflow --config examples/workflow/scene.json --out runs/scene_workflow`
for interpretation → SAM3/MoGe → per-object refinement → rigid assembly layout →
Blender geometry review → materials → lighting → final acceptance. It supports
current-agent file handoffs, external vision commands, resume, immutable passed
checkpoints and explicit failed gates. See [the workflow protocol](docs/serial_workflow.md)
and the repository skill `.agents/skills/photara-scene-workflow/SKILL.md`.

Reference-conditioned 3D modeling agent with a **closed-loop geometric
verification** MVP for Blender-oriented workflows.

The implementation follows `design.md`: LLM/heuristic planning proposes
structured parameter changes, deterministic geometry code executes them,
the evaluator measures 2D/2.5D/3D/mesh quality, and the controller accepts an
improvement or rolls back to the historical best scene.

> Current stage: initial runnable version (P0--P3 of the design roadmap).
> The synthetic mug fixture is intentionally small but exercises the complete
> loop: reference analysis, parametric geometry, rendering, scoring,
> component-level diagnosis, measured repair, candidate comparison, versioning,
> rollback, and export.

## Quick start

```powershell
python -m pip install -e .
photara-forge demo --out runs/mug_demo --iterations 12 --resolution 128
```

The demo:

1. generates a synthetic mug reference bundle from three calibrated views
   (silhouette, camera-space depth, camera-space normals, per-part masks);
2. starts from a deliberately wrong mug (wrong body width/height and handle
   dimensions/placement);
3. evaluates candidates with a deterministic software rasterizer;
4. proposes measured repairs, accepts only non-regressing improvements, and
   rolls back rejected candidates;
5. writes the best scene, meshes, renders, reports, thumbnails, and history.

Typical result at 128 px, 12 iteration budget:

| metric | initial | final |
| --- | ---: | ---: |
| silhouette IoU | ~0.78 | ~0.98 |
| part IoU mean | ~0.57 | ~0.96 |
| normalized depth MAE | ~0.033 | ~0.0016 |
| surface coverage | ~0.21 | 1.00 |
| mesh watertight | yes | yes |

The internal ranking score is only a controller convenience. The report keeps
raw metrics and per-part/per-view diagnostics, as required by the design.

## Commands

```powershell
# Closed-loop synthetic demo
photara-forge demo --out runs/mug_demo --iterations 12 --resolution 128

# Evaluate an existing scene against a reference bundle
photara-forge evaluate `
  --scene runs/mug_demo/final/final_scene.json `
  --reference runs/mug_demo/reference/bundle.json `
  --out runs/mug_demo/recheck

# Controlled perturbation benchmark: does the metric notice known errors?
photara-forge benchmark --out runs/sensitivity_benchmark --resolution 96

# Optimize on named views only, then report generalization on held-out views
photara-forge optimize `
  --scene runs/mug_demo/final/final_scene.json `
  --reference runs/mug_demo/reference/bundle.json `
  --out runs/heldout_mug `
  --held-out-views side `
  --iterations 8 --max-candidates 6 --target-score 0.95 --patience 2 `
  --surface-samples 2000

# Camera-perturbation sensitivity benchmark (software renderer, no Blender)
photara-forge camera-benchmark `
  --out runs/camera_benchmark `
  --resolution 96 `
  --surface-samples 1200

# Export OBJ assets + a generated Blender script
photara-forge export-blender `
  --scene runs/mug_demo/final/final_scene.json `
  --reference runs/mug_demo/reference/bundle.json `
  --out runs/mug_blender

# Execute the generated script in background Blender
photara-forge export-blender ... --run --blender "C:\Path\To\blender.exe"
```

Blender is **not required** for the demo, evaluator, closed loop, or tests. The
software renderer exists so geometric verification is reproducible on machines
without Blender.

## Held-out view validation

`photara-forge optimize` splits the loaded reference views by **explicit
held-out camera names**, runs the existing controller on the remaining
optimization views only, and then reports both splits. The split preserves the
bundle's view order and never mutates cameras, masks, or depth/normal maps.
Unknown or duplicate names, an empty reference, an empty held-out set, or an
empty optimization set are rejected before any artifact is written.

Supported optimization scenes are the parameterized families built by
`scene/geometry.py`:

| semantic type | geometry |
| --- | --- |
| `lathe` | hollow or profiled surface of revolution |
| `torus_arc` | swept circular-arc handle |
| `tube`, `curve_sweep` | polyline/swept tube |
| `box`, `cylinder`, `sphere` | primitive parts with structured transforms |

Scenes containing `mesh` / `imported_mesh` parts are evaluable but rejected by
`optimize`, because the current controller cannot repair their parameters. The
scene's declared modifiable parameters and validation rules are checked before
the run starts, including the current values of every bounded modifiable
scalar: a value outside its declared `parameter_bounds` is rejected. The
command also requires one shared Z-up world frame: `scene.units` must equal the
reference bundle's `units`, `scene.up_axis` must be `Z`, and `bundle.world_up`
must point along `[0, 0, 1]`. Mismatches are rejected before the output
directory is created; geometry and cameras are never silently rescaled or
reoriented.

**Leakage guards.** The controller receives only the optimization views. It is
never given a reference surface mesh, reference part meshes, held-out views, or
held-out diagnostics, so held-out data cannot influence candidate selection,
scores, or stopping. The four reports (initial/final × optimization/held-out)
use identical view-only evaluator settings with `reference_surface_mesh=None`
and `reference_part_meshes=None`. Cameras remain fixed.

**Artifacts** in the new/empty `--out` directory:

```text
runs/heldout_mug/
  initial/
    scene.json
    optimization/{report.json,renders/<view>/,diagnostics/<view>/}
    held_out/{report.json,renders/<view>/,diagnostics/<view>/}
  final/
    optimization/{report.json,renders/<view>/,diagnostics/<view>/}
    held_out/{report.json,renders/<view>/,diagnostics/<view>/}
    scene/{scene.json,<part>.obj,<part>.ply,scene.obj}
  versions/, candidates/, history.json, index.json, best.json,
  controller_result.json
  experiment.json
  summary.md
```

`experiment.json` records the exact held-out and optimization view IDs, full
configuration, metric version, raw before/after metrics for both splits,
direction-aware improvements, and the generalization gap. It also records the
validated units/world-up values and a self-contained camera snapshot for each
split: every camera's full `to_dict()` fields plus its 3x3 `K` and 4x4
world-to-camera matrix. The snapshots keep the fixed-camera report auditable
even if the source bundle is later modified; they are report metadata only and
are never passed to the controller (held-out cameras in particular never reach
it).

```text
generalization_gap = optimization silhouette_iou_mean - held_out silhouette_iou_mean
```

For IoU/coverage metrics, improvement is `after - before`; for distances,
errors, and mesh-defect counts it is `before - after` (positive is better).
`mesh_connected_components` has no direction: multiple semantic parts may
legitimately produce multiple components, so only the raw `delta`
(`after - before`) is reported, with `direction`, `improvement`, and
`relative_improvement` set to `null`. Missing metrics are stored as `null`,
never as zero. A larger final gap means the optimization split improved without
matching held-out improvement; it is a diagnostic, not proof of overfitting.

The output directory must be new or empty. Existing runs, stale history, and
input bundle/scene files are never overwritten.

## Camera perturbation benchmark

`photara-forge camera-benchmark` renders a fixed synthetic mug reference with
three calibrated cameras, then evaluates the **same ground-truth mesh** through
deep copies of the views with deliberately wrong cameras. Every case applies to
all views:

- calibrated baseline;
- focal scaling ±10% (principal point fixed);
- camera-centre translation ±15 mm along world X;
- camera rotation ±4° about its local Y axis.

Detection is deterministic and uses a meaningful threshold: a case is detected
when the silhouette IoU drops by at least **0.005** or the normalized boundary
p95 increases by at least **0.002** of the image diagonal. The baseline is
rendered by the same deterministic software rasterizer and scores IoU 1.0.

`camera_benchmark.json` contains raw 2D/2.5D metrics, baseline deltas, per-view
details, detection results, thresholds, perturbation settings, and the actual
camera intrinsics/extrinsics (3×3 `K`, rotation, translation, and the 4×4
world-to-camera matrix) for every case. `camera_benchmark.csv` has one row per
case plus a compact `cameras_json` column, and `summary.md` is a readable
report.

Original cameras and reference views are never mutated; each case works on
deep copies. Blender is not used. This is a **camera-perturbation sensitivity
benchmark**, not an LLM Baseline A/B/C experiment, and it makes no claims about
LLM baselines. The synthetic fixture also does not validate real-image
calibration or sensor noise.

## Verified with Blender 5.3

The generated backend was executed and validated with **Blender 5.3.0 Alpha**
(build `c654ff9c1512`):

```powershell
photara-forge export-blender `
  --scene runs/final_demo/final/final_scene.json `
  --reference runs/final_demo/reference/bundle.json `
  --out runs/blender_verify5 `
  --blender "D:\ProgramTool\blender-5.3.0-alpha+main.c654ff9c1512-windows.amd64-release\blender.exe" `
  --run
```

Validation compares Blender's silhouette alpha, depth pass and normal pass
against the reference bundle:

| check | result |
| --- | ---: |
| silhouette IoU mean | **0.9801** |
| silhouette IoU min | **0.9736** |
| depth MAE | **0.000638 m** |
| normal angular error mean | **1.73°** |
| normal angular error p95 | **8.15°** |
| validation status | **passed** |

Artifacts: `blender_out/scene.blend`, `silhouette/*.png`, `passes/<view>/{depth,normal}.exr`,
`neutral/*.png`, and `validation/blender_validation.json`.

Blender 5.3 changed the compositor API (`Scene.compositing_node_group` instead
of `Scene.node_tree`, and a new file-output-item API). The exporter handles both
the legacy and 5.3+ APIs. Depth/normal validation requires the optional
`OpenEXR` Python package:

```powershell
python -m pip install -e ".[validation]"
```

## COLMAP multi-view reconstruction test

`photara-forge colmap-test` imports a COLMAP text model, object masks, sparse
points and an optional reconstructed mesh, then renders the mesh from the
COLMAP cameras with Blender and validates the result.

```powershell
photara-forge colmap-test `
  --colmap "D:\ScanVideo\ori_img\sparse\0" `
  --images "D:\ScanVideo\ori_img\images" `
  --masks "D:\ScanVideo\ori_img\masks" `
  --mesh "D:\ScanVideo\ori_img\mesh.ply" `
  --out runs/colmap_test_all `
  --views 76 `
  --resolution 400 `
  --decimate-faces 120000 `
  --blender "D:\ProgramTool\blender-5.3.0-alpha+main.c654ff9c1512-windows.amd64-release\blender.exe"
```

Verified result on the provided `statue_alex` sequence
(76 views, 400 px, 120k-face evaluation mesh):

| check | result |
| --- | ---: |
| COLMAP reprojection median | **0.455 px** |
| COLMAP reprojection p95 | **2.21 px** |
| Blender silhouette IoU mean | **0.9607** |
| Blender silhouette IoU min | **0.9054** |
| filtered sparse points | 34,375 |
| point-to-mesh median distance | **0.00894 scene units** |
| point-to-mesh p95 distance | **0.0306 scene units** |
| point coverage (0.0717 scene-unit threshold) | **99.94%** |
| validation status | **passed** |

Sparse points are filtered by (1) mesh bounds, (2) proximity to the dense mesh
surface and (3) projection into at least two object masks. The worst view is
reported together with a mask overlay so mesh holes/artifacts can be inspected
instead of being hidden by the aggregate score.

Artifacts: `reference/bundle.json`, `reference/points3D_filtered.ply`,
`evaluation_mesh.ply`, `scene.json`, `blender/blender_out/` and
`colmap_test_result.json`.

## What is implemented

- **Reference Bundle** (`photara_forge/reference/`): text spec, one or more
  views, calibrated cameras, masks, depth/normal maps, confidence maps,
  per-part masks, optional point cloud / reference mesh paths.
- **COLMAP importer** (`reference/colmap.py`): PINHOLE/SIMPLE_PINHOLE/OPENCV
  intrinsics, `(qw,qx,qy,qz)` world-to-camera poses, reprojection diagnostics,
  mask-aware view selection, and sparse-point filtering.
- **Camera convention** (`camera.py`): one explicit OpenCV-style convention,
  including projection, unprojection, look-at construction, serialization, and
  tests.
- **Scene Graph** (`photara_forge/scene/`): stable part IDs, semantic types,
  parameters, transforms, constraints, evidence, modifiable/protected
  parameters, bounds, metric snapshots, JSON serialization.
- **Parametric geometry**: hollow lathe body, circular-arc swept handle,
  generic polyline tube, box, cylinder, sphere, imported mesh parts, structured
  transforms.
- **Deterministic renderer** (`renderer/software.py`): silhouette, camera-space
  depth, camera-space normals, part ID/mask buffers.
- **Evaluator** (`evaluator/`): silhouette IoU, bidirectional boundary
  Chamfer/median/p95, signed distance field, depth MAE/RMSE/p95, normal angular
  error, surface Chamfer/coverage, optional voxel IoU, mesh-quality checks.
- **Diagnostics**: per-view disagreement regions, per-part metrics and ranks,
  worst view/part, error types, width/height ratio and centroid-offset hints.
- **Repair policy**: chooses which part/parameter to change from measured
  errors, estimates scale targets from mask ratios and position targets from
  centroid offsets, and adds bounded local search values.
- **Controller**: evaluates candidates from the historical best, applies hard
  mesh/parameter gates, rejects metric regressions, accepts only meaningful
  improvements, and writes full candidate logs.
- **Versioning** (`run_store.py`): accepted versions, rejected candidate
  reports, `best.json`, scene/report snapshots, meshes, render passes,
  diagnostics, and history.
- **Held-out validation** (`reference/view_split.py`, `experiments.py`):
  deterministic explicit-name split, leakage-guarded optimization, four
  view-only split reports with renders/diagnostics, direction-aware
  improvements, generalization gap, and audit metadata.
- **Camera perturbation benchmark** (`experiments.py`): calibrated baseline,
  ±focal, ±translation, and ±rotation cases on deep-copied views, deterministic
  detection thresholds, JSON/CSV/summary artifacts, and camera immutability.
- **Blender backend** (`blender_backend/`): exports world-space Z-up OBJ parts,
  generates a standalone `build_scene.py`, converts camera extrinsics to
  Blender's camera convention, preserves OBJ axes on import, renders
  silhouette/depth/normal passes and neutral Workbench views, saves `.blend`,
  invokes background Blender, and validates the passes against the reference.

## Artifact layout

```text
runs/mug_demo/
  reference/
    bundle.json
    scene.obj
    parts/body.obj, parts/handle.obj
    views/front/{mask.png,depth.npy,normal.npy,rgb.png,part_*.png}
  versions/v0000/ ... vNNNN/
    scene.json
    report.json
    version.json
    meshes/{body,handle}.{obj,ply}
    renders/<view>/{mask.png,depth.npy,normal.npy,part_ids.npy}
    diagnostics/<view>/{mask_overlay,boundary,depth_residual,normal_error}.png
  candidates/<candidate_id>/{candidate.json,scene.json,report.json}
  history.json
  best.json
  controller_result.json
  final/final_scene.json
  final/final_report.json
  final/geometry/
  summary.md
  result.json
```

## Conventions

- World up is **+Z**, units are metres in fixtures.
- Camera: `X_cam = R @ X_world + t`; +X right, +Y down, +Z forward.
- Projection: `u = fx*x/z + cx`, `v = fy*y/z + cy`; pixel centres at integer
  coordinates; principal point `((w-1)/2, (h-1)/2)`.
- Depth means camera-space Z, not Euclidean ray distance.
- Normals are camera-space and oriented toward the camera.
- A monocular depth/point map is a **visible-surface prior**, never complete 3D
  truth; the bundle records source and confidence.

## Tests

```powershell
python -m pytest
```

Current coverage includes camera conventions, geometry watertightness and
parameter edits, silhouette/boundary/depth/normal/surface/mesh metrics,
reproducibility, metric sensitivity to controlled perturbations, closed-loop
improvement and version history, Blender script generation, deterministic
held-out splitting and error cases, world-frame agreement and initial
parameter-bounds preflight, self-contained per-split camera snapshots,
controller/report leakage isolation, end-to-end optimize artifacts and CLI
integration, and camera-benchmark detection, determinism, and
camera/reference immutability.

## Deliberately deferred

- Learned monocular geometry (MoGe et al.): interface exists in
  `reference/monocular_geometry.py`; no model is bundled.
- Open-domain mesh editing, arbitrary topology, and high-fidelity hidden-side
  reconstruction.
- Multi-view triangulation and point-cloud registration beyond the reference
  bundle schema.
- Gradients/differentiable rendering and CMA-ES; the MVP uses measured targets
  plus bounded coordinate search.
- Material/lighting/appearance optimization. The Blender backend emits neutral
  shading passes only.
- End-to-end LLM planning. `agent/planner.py` defines the plan structure and a
  deterministic mug recipe; an LLM can replace that planner without changing
  geometry execution or evaluation.

## Design mapping

| Design priority | MVP status |
| --- | --- |
| Reproducible geometry benchmark + fixed cameras | Implemented (synthetic fixtures, sensitivity benchmark, software renderer) |
| Parametric parts + structured operations | Implemented for the mug family |
| Error report mapped to parts and tunable parameters | Implemented (per-part masks, ratios, centroid offsets, diagnoses) |
| Optimizer, candidate comparison, best/rollback | Implemented (measured targets + coordinate search) |
| Monocular geometry, multi-view point cloud, uncertainty | Interfaces/schema only |
| Appearance stage | Neutral render only |

## Next steps

### Editable quad loop fitting

`fit-loops` provides an explicit editable cage → multi-view fit → topology/shape
gates → quad delivery workflow. Start with `examples/loop_cage.json`; it is a
simple ring cage example, **not** a statue template or an automatic RGB-to-topology
model. Author separate semantic parts and rings for the intended object.

```powershell
photara-forge fit-loops --model examples/loop_cage.json `
  --reference path/to/bundle.json --out runs/loop_fit `
  --iterations 8 --max-candidates 200 --held-out-views side `
  --run-blender --blender "C:\Path\To\blender.exe"
```

The reference must use the same world coordinates and explicit units as the
cage. Ring `center` coordinates are world coordinates; `frame` columns specify
two orthonormal section axes and a longitudinal axis. Centers must progress
along that axis. `sides` is a multiple of four (at least eight); both ends use
shared-vertex quad grid caps. Only scalar parameters listed in `bounds` are
editable (`i.radius_x`, `i.radius_y`, `i.center_x/y/z`). `parameter_groups` moves
several declared parameters together; all others remain protected.

The optimizer keeps fixed topology/cameras, tests bounded local and grouped
changes, regularizes ring smoothness, rejects topology defects or individual
view/part IoU regressions, and retains accepted versions. Geometry is rasterized
with the deterministic renderer, never RGB pixel difference. Reference bundle
surface meshes are never loaded. Optional `--sparse-points` accepts an explicit
finite Nx3 NPY and `--sparse-weight` adds a normalized nearest-vertex proxy loss;
this is not surface Chamfer. Sparse provenance must be supplied correctly by the
caller. Shared sparse priors are rejected in held-out mode to prevent leakage.

Two independent gates are reported: topology (closed manifold edges, winding,
degeneracy, corner angles, edge ratios, quad warp) and shape (each view IoU at
least 0.93, available part IoUs at least 0.93, mean normalized boundary p95 at
most 0.03 with default `FitConfig`). Improved but failing outputs remain
`needs_refinement` and CLI exit code 1. Held-out metrics are post-hoc only and
reported separately; they do not select or stop the optimizer.

Outputs include editable `model.json`, accepted `versions/`, candidate
`history.json`, before/after masks and overlays, `report.json` with input hashes
and camera snapshots, and `base_cage.obj` with original quad faces. Evaluation
triangles are never substituted for the delivery cage. `build_blend.py` builds
the scene directly from quads; `--run-blender` also writes `editable_cage.blend`
with disabled optional subdivision and one calibrated scene per camera.
Without that flag only the reproducible Blender build script is produced.
Output must be new/empty. Dense mesh comparison is absent from this workflow.

Limitations: independent capped ring parts do not yet support branching/joined
patch topology; arbitrary anatomical edge flow, inter-part intersections and
self-intersections are not certified. RGB landmark/edge fitting is not yet
implemented. This workflow is a tested foundation, not a claim that a complex
statue has been reconstructed to production quality.

1. Add more object families and geometry tools (extrude, boolean, bevel,
   curve sweep control points).
2. Optionally use Blender render passes as the evaluation backend in CI,
   keeping the software path as a fast deterministic baseline.
3. Extend camera validation to real calibration datasets, per-view camera
   uncertainty, and non-synthetic sensor noise.
4. Plug in MoGe outputs with confidence weighting and visible-surface-only
   depth loss.
5. Add appearance optimization after geometry gates stabilize.

## SAM 3 and MoGe-3 photo references

Install the official model packages in a compatible inference environment:
https://github.com/facebookresearch/sam3 and https://github.com/microsoft/MoGe.
SAM checkpoint access may require accepting Meta's model terms and authenticating
with Hugging Face. Model weights are not bundled. MoGe-3 uses FlexGEMM/Triton;
use an environment supported by those packages (Linux/CUDA recommended).
Install this project in that environment too. Core evaluation needs neither model.
An alternate Python executable can be supplied with `--inference-python`.

```powershell
photara-forge prepare-photo --image photo.jpg --prompt "dropper" --moge-checkpoint Ruicheng/moge-3-vitl --out runs/photo_reference
photara-forge align-reference --scene initial_scene.json --reference runs/photo_reference/bundle.json --out runs/photo_alignment
photara-forge export-blender --scene runs/photo_alignment/final/final_scene.json --reference runs/photo_reference/bundle.json --out runs/photo_blender --run
```

Optional `--part-prompts` takes a JSON mapping of scene part IDs to SAM text
prompts. The highest-scoring target instance is selected unless
`--instance-index` is supplied. Part masks are restricted to that target.
`--scale-anchor x1 y1 x2 y2 --known-distance-m 0.25` calibrates scale using
EXIF-oriented original-image pixel coordinates. Otherwise scale is the model's
metric prediction, not a measurement.

The bundle stores target segmentation separately from geometry validity,
masked depth/normal/point maps, visible world-space points, dimensions and
provenance. There is no fabricated pixel confidence. Dimensions describe only
the predicted visible surface. World +Z is image-up, +X image-right and +Y
camera-forward; the visible cloud is centred horizontally and its minimum Z
is zero. This chosen frame is not an estimated object pose or ground plane.
Author the initial parameterized scene in this frame using perception.json's
bounds. Hidden surfaces and transparent materials require additional priors.
Learned-reference ranking includes depth, normals and visible point residuals;
legacy synthetic scoring remains unchanged. Single-view alignment is not a
held-out validation experiment. The Blender backend remains a final export and
validation stage rather than a per-candidate editing backend.

## Multiview visual agent iteration

`visual-align` adds active visual review around the deterministic evaluator.
It requires a vision backend executable, supplied as a JSON argv array:

```powershell
photara-forge visual-align --scene initial_scene.json --reference runs/photo_reference/bundle.json --out runs/visual_alignment --rounds 6 --vision-command '["python", "my_vision_backend.py"]'
```

The command is invoked as `python my_vision_backend.py REQUEST_JSON RESPONSE_JSON`
without a shell. The backend must read the request and actually load its image
files into a vision-capable model. No provider SDK or model credentials are
bundled; an existing agent can implement this small adapter. A successful
process exit must produce a JSON response at RESPONSE_JSON:

```json
{
  "diagnosis": "The bulb is too wide in the reference view; the side views show a continuous volume.",
  "done": false,
  "actions": [{"part_id": "body", "parameter": "outer_radius", "value": 0.045}]
}
```

Parameter names/values above are illustrative: use the request's actual scene,
modifiable parameters and bounds. In scalar mode, 1–8 finite bounded scalar changes are
allowed per candidate, applied atomically to a clone. Protected parameters,
unknown operations and generated Python are rejected. To finish, return
`done: true` and an empty actions list after reviewing the current model.
Visual approval and the independent numerical acceptance gates must both pass;
exhausting the round budget alone is not success.

Each round includes the current scene, quantitative report, original photos
when present, target masks, reference-camera renders, and six shaded inspection
renders (front/right/back/left/top/oblique). Inspection cameras remain fixed
throughout a run so framing cannot hide shape changes. Stage hints progress
from proportions to parts/connections to details. A decision and image packet
are persisted for each candidate; failures continue with the previous best.
Final deliverables include final_scene.json, final_report.json, final_views/
and visual_result.json. The engine uses deterministic software shaded views;
Blender export is available through the existing export-blender command.

The loop starts from an existing parameterized model and can add or replace
parameterized parts through construction plans. It does not automatically
certify inter-part attachment.
Non-reference inspection views provide plausibility evidence, not ground truth.
A visual improvement with no measurable reference-score improvement currently
remains rejected: numerical rollback gates are deliberately retained.

## Visual proposal inner search and audit evidence

`visual-align` now runs a deterministic local backtracking search for each
visual proposal (`--search-budget 5`, range 1..16). It evaluates the requested
parameter step and successively halves it, always starting from the same best
scene. The best candidate must pass the existing mesh and metric-regression
gates. Invalid or failing candidates are recorded in `round_*/search.json`.
Duplicate actions on the same parameter are rejected. Set the budget to 1 to
evaluate just the original proposal.

Before committing a winner, the loop saves and reloads its scene, rebuilds the
geometry, and repeats evaluation and acceptance checks. This verifies recipe
replay through the existing evaluator; it is not an independent renderer check.
The last edit still requires a subsequent visual review before the run passes.
Observation packets include image SHA-256, foreground pixel count, and a frame
edge contact flag. Cameras stay fixed, so framing changes cannot conceal shape
regressions; edge contact is diagnostic rather than proof of clipping.

Mesh reports now retain each connected shell's signed volume and winding
consistency, plus loose vertex and empty-part counts. Inconsistent winding,
loose vertices and empty geometry fail hard gates. Signed volumes are evidence,
not automatic outward-normal certification: nested cavity shells can legitimately
have negative orientation. Self intersections and assembly attachment are not
certified by these additions.

These mechanisms were inspired by the public DSH Blender projects:
[plugin](https://github.com/sixtysevenlf/dsh-blender-plugin) and
[modeling workflow](https://github.com/sixtysevenlf/dsh-skill-blender-modeling).
The implementation uses Photara Forge's scene graph, renderer and controller;
it introduces no DSH runtime dependency and copies no upstream source code.

## Skill-guided construction plans

Every `visual-align` request now includes `modeling_skill`: the bundled
`photara_forge/skills/modeling/SKILL.md`, its SHA-256, family catalog, operation
contract and response format. `modeling_skill.json` saves that exact context for
replay/audit. The external vision backend must forward this context and images
to its model; loading instructions alone does not guarantee model compliance.
The skill guides representation choice, proportions-first modeling, reference
evidence and uncertainty. It does not install DSH or execute arbitrary code.

Existing bounded scalar `actions` remain supported with backtracking. For
construction the backend can instead return:

```json
{
  "diagnosis": "Reference front view shows a missing curved connection",
  "done": false,
  "plan": {
    "stage": "parts_and_connections",
    "rationale": "Add the visible bent tube as a semantic part",
    "evidence": ["front: connection visible beside body"]
  },
  "operations": [{
    "operation": "add_part",
    "part": {
      "id": "connection",
      "semantic_type": "tube",
      "parameters": {"path": [[0,0,0],[0,0,0.08],[0.03,0,0.1]], "radius": 0.004}
    }
  }]
}
```

Operations are `add_part`, `replace_part` (part_id, semantic_type, parameters),
and `set_parameter` (part_id, parameter, value). Plans execute atomically on a
clone. Replacement preserves the stable ID, transform, constraints and editing
policy; replacement parameters must remain compatible with existing editable
keys and bounds. Parts with protected parameters or IDs listed in scene
`metadata.protected_parts` cannot be replaced. New parts receive no scalar edit
permissions; subsequent shape revisions use replacement plans. Family-specific
parameter allowlists exclude imported paths and code. Finite values, resolution,
point counts, part counts and resulting face counts are bounded.

Supported construction families are box, cylinder, sphere, lathe (including
explicit radius/Z profiles), torus_arc, tube and curve_sweep (explicit XYZ paths).
This expands the agent action space to creating parts and changing a part's
representation using existing builders. It does not add Boolean operations,
arbitrary mesh sculpting, or independently certify attachment. Each construction
plan is one candidate, subject to existing mesh/regression gates and serialized
replay verification. Scalar backtracking does not interpolate topology plans.

## Fixed-geometry appearance iteration

Agent-authored material hypotheses can now initialize per-surface PBR categories
before bounded appearance refinement. See [material assessment and refinement](docs/material_appearance.md)
for glass/metal/coating presets, visual evidence, object bindings, category guards
and execution order. SAM masks localize surfaces; the agent supplies material hypotheses.

`appearance-align` optimizes an existing Blender scene against a same-resolution
reference photo. It modifies only declared material inputs, exposure, world
background and lights. Every trial reopens the source blend and applies the full
accepted state, so rejected candidates never affect later trials.

```powershell
photara-forge appearance-align --config examples/studio1/appearance.json `
  --out outputs/studio1_appearance --blender 'C:\path\to\blender.exe'
```

The studio example expects the scene generated by `examples/studio1` and an
original-sized `outputs/studio1_scene/reference_photo.png`. Copy the original
studio1 photo to that path before running. Input paths in the JSON resolve
relative to the config file; output must be new or empty.

The JSON declares:

- `blend`, `reference`: input blend and same-resolution RGB reference.
- `regions`: unique `name`, pixel-coordinate `polygon`, optional `erode` (default
  3 pixels) and positive `weight` (default 1). Choose corresponding interior
  surfaces in both images and exclude occlusions and geometry mismatches.
- `parameters`: `kind`, optional object/material `name`, `property`, numeric
  `bounds: [low, high]`, and explicit candidate `values`. Color values are linear
  Blender RGB/RGBA, not display-space sRGB.
- `rounds` (1..8), `samples`, `max_candidates`, `min_improvement`, and
  `max_region_regression` control render budget and acceptance.

Supported inputs: material `Base Color` (RGBA), `Roughness`, `Metallic`, and
`Specular IOR Level`; scene `exposure`; world `Color` (RGBA) and `Strength`;
light `energy`, `color` (RGB), `size`, `location` (XYZ), and `rotation_euler`
(XYZ radians). Linked material sockets are rejected, preserving node networks.
This version searches the declared candidates deterministically, not via an LLM.

Region loss is 45% median Lab-color distance, 25% luminance-quantile difference
(p10/p50/p90/p98), and 30% blurred Lab-image error. Mask-normalized filtering
prevents neighboring materials from contaminating the regional spatial score.
The total is the weighted regional mean. A candidate must improve the total by
`min_improvement`; each region must stay within `max_region_regression` of both
the initial and current-best regional loss, preventing cumulative degradation.
These are image-space appearance diagnostics, not calibrated perceptual scores,
material-identification confidence, or proof of photorealism. No automatic
roughness/light-source disentanglement or independent visual-model review is
claimed. Single-view material and lighting remain ambiguous; unmeasured regions
and other viewpoints still require review.

The Blender worker hashes evaluated mesh positions/topology, non-light object
transforms/visibility, active camera and projection, resolution, and fixed color
management before/after edits and rendering. It rejects changed fingerprints;
cycles uses a fixed seed and sample count. Source-file hashes protect against
changes during a run. Light movement is permitted but moving a light-parented
mesh fails the geometry guard.

Outputs include `initial/`, each `candidate_*/` render, blend, request, receipt,
report and decision, `history.json`, `best.json`, `result.json`, `inputs.json`,
`reference.png`, `final.blend`, `final.png`, `comparison.png`, and `region_*.png`.
The final scene/image are copied from the exact winning candidate. `improved`
means lower loss in the configured regions; it is not a whole-scene pass gate.
The source blend is not overwritten.

## Reference masks mapped to Blender parts

`evaluate-parts` compares named reference masks with unions of actual Blender
objects. One semantic part may map to several objects. Paths resolve relative
to the mapping JSON; masks and photos must have exactly the render dimensions.
Masks are thresholded grayscale images, not alpha cutouts, and never resized
implicitly.

```powershell
photara-forge evaluate-parts --config examples/studio1/parts.json `
  --out outputs/studio1_parts --blender 'C:\path\to\blender.exe'
```

A config supplies `blend`, `reference`, optional `samples`, and `parts`:

```json
{
  "blend": "scene.blend",
  "reference": "photo.png",
  "parts": [{
    "name": "cabinet",
    "reference_mask": "cabinet_mask.png",
    "objects": ["cabinet_body", "cabinet_door"],
    "edge_margin": 3,
    "min_interior_fraction": 0.1,
    "mask_source": "SAM3 instance, visually checked"
  }]
}
```

Object names must exist exactly in Blender; unknown names fail instead of being
silently dropped. A diagnostic Workbench render encodes object identities with
flat colors, with shadows, specular highlights, antialiasing and dithering off.
It retains the scene's camera, geometry and opaque occlusions. The actual beauty
render is saved first; diagnostic shading and colors do not enter saved candidate
blends. PNG palette and receipt map encoded IDs back to object names. Unknown
pixels are reported; blended palette colors are not assigned to another object.
This is an opaque visibility mask, not a Cycles Cryptomatte/transparent-object
coverage pass. Transparency, depth of field and motion blur are not matched.

For each part, the report separates:

- Geometry: visible silhouette IoU, false positive/negative pixels, bidirectional
  boundary distances in pixels and normalized distances.
- Shape disagreement: reference-only and render-only masks, counted separately.
- Boundary exclusion: overlapping pixels near either silhouette boundary.
- Appearance: color/brightness metrics computed only on the intersection of both
  eroded masks. Positive signed luminance means the render is brighter.

If fewer than 16 reliable pixels remain or overlap covers less than the configured
fraction of the eroded reference, appearance is `null` with status
`insufficient_interior_overlap`, never a perfect zero score. Shape mismatch is
not included in appearance loss. The shared pixel mask prevents broad silhouette
errors being mistaken for material error, but does not prove internal feature
alignment within a multi-object group; use finer semantic masks where needed.

Each `part_XX/` contains a report, reference and rendered masks, reliable interior,
shape-mismatch and boundary-band masks, a masked Lab color-error heatmap (0..50
Lab units mapped to the color ramp), and a local comparison strip. White in the
shape overlay means overlap, red means reference-only, blue means render-only.
These reports assess visible image agreement, not exact dimensions, physical
material identification or unseen geometry. SAM masks must be inspected: the
highest-confidence instance may correspond to a different object.

The same `parts` list can replace `regions` in `appearance-align` configs, as in
`examples/studio1/appearance_parts.json`. Optimization uses only reliable interior
appearance losses and retains the regional regression guards. Missing reliable
interiors reject the candidate (and prevent starting from an unscorable baseline).
Geometry metrics and masks remain in every candidate report, with final diagnostics
copied to `final_parts/`. Polygon-region and mapped-part modes cannot be combined
in one config, and their loss scales are not directly comparable.

## Internal-structure geometry checks

An outer silhouette is only a coarse shape measurement. A high group IoU cannot
certify door spacing, frame widths, window openings, holes, shelves, or other
internal features. Unannotated part reports now explicitly state
`unverified_internal_structure` instead of implying a full geometry pass.

A part mapping may declare `structural_features`, each containing a unique
`name`, exact Blender `objects`, a full-image pixel `reference_polygon`,
`min_iou` (default .75), and optional `reference_source`. Predictions use the
visible object-ID masks, independent of render color. For each feature the report
includes IoU, bidirectional boundary distances, bounding boxes, width/height
ratios, centroid offset, missing objects, and a pass/fail result. Missing required
feature objects count as failures. Existing feature objects must belong to the
parent part mapping; misspelling an expected object can therefore produce a
missing-feature failure and must be checked during annotation review.

When structural features are present, all feature gates and parent
`min_geometry_iou` (default .90) must pass. Otherwise geometry is `failed`,
appearance is `null`, and `appearance_status` is `blocked_by_geometry`.
Appearance optimization refuses an unscorable initial scene and rejects an
unscorable candidate. Feature mismatch regions, dilated by the edge margin,
are also excluded from appearance interiors. Passing is limited to the explicit
annotations, not full 3D validation or automatic feature discovery.

The studio1 cupboard example now checks four individually annotated glass
openings and four visible horizontal dividers. The approximate reference polygons
were manually marked from the original photograph; they are not model-derived
truth or precision measurements. Its outer IoU is about .896, but opening IoUs
are only .176/.274/.394/.672, and four required divider objects are absent.
It therefore fails structure validation and no longer receives a material score.
This exposes a representation/proportion problem that the former group mask hid.
`structural_overlay.png`, `structure_XX.png` and `structural_mismatch.png` show
these diagnostics separately from shading. Fine surface grooves, reflection
edges and texture are not automatically certified as geometry by these checks.

## Spatial placement contracts

For joint reference-conditioned object placement, use `layout-align`; see
[layout optimization](docs/layout_optimization.md) for the research basis,
SceneGraph relation schema, bounded transform variables, and acceptance scope.
Use `alternating-align` to alternate part shape refinement and layout repair
with shared scene-level acceptance, rollback and per-round checkpoints.

Image agreement does not certify assembly or room placement. Declare
`spatial_constraints` in `evaluate-parts` or `appearance-align` configs to audit
actual evaluated Blender world-space geometry. No spatial declarations are
reported as `unverified`, not passed. Missing objects or unsupported faces are
`unresolved` and prevent the declared constraint set from passing.

```json
{
  "spatial_constraints": [{
    "name": "counter_against_wall",
    "type": "flush_to_plane",
    "source": "wall_counter_body",
    "target": "left_wall",
    "source_normal_world": [-1, 0, 0],
    "target_normal_world": [1, 0, 0],
    "source_side": "max",
    "target_side": "max",
    "distance_tolerance": 0.005,
    "angle_tolerance_deg": 1,
    "min_contact_coverage": 0.95
  }]
}
```

The normals identify support faces in world space; `min`/`max` select the extreme
face along each normal. Normals must describe the actual candidate face, not an
image-plane direction. Non-planar or degenerate support faces remain unresolved.
`flush_to_plane` checks parallelism, every selected source-face vertex's absolute
signed distance to the target plane, and projected footprint coverage within the
finite rectangular target patch. Negative and positive separation are both
limited, catching penetration as well as gaps. Coverage is a projected bounding
rectangle fraction, not a measured physical contact area. The target rectangle
must have actual corner support, so this does not silently extend a finite wall
into an infinite plane. `parallel_to_plane` checks only orientation. This version
supports planar support faces/rectangular target patches, not arbitrary curved or
concave contacts, physical strength, or complete mesh collision analysis.

Distances are in blend world units; choose tolerances using the scene's declared
scale. The studio1 example uses an assumed metre scale, not a measured scale.
The current counter example fails distance and parallelism checks, as expected.
It records about 27.27 degrees of misalignment and 2.30 scene units maximum
separation. No transform is changed by validation. In `appearance-align`, failed
or unresolved declared spatial contracts stop the run before candidate search,
in both mapped-part and polygon-region modes. In `evaluate-parts`, `spatial`
retains the individual checks and `geometry_status=failed_spatial_constraints`
marks the whole scene placement failure separately from local part appearance.
