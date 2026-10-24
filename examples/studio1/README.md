# Studio1 scene reproduction

This example records the agent-directed single-image laboratory reconstruction.
It is specific to the 991 x 736 studio1 photo; it is not a general scene planner.
Supply the photo yourself. Model weights and generated assets are not committed.

From the repository root in PowerShell:

```powershell
$env:PHOTARA_REFERENCE_IMAGE = 'C:\path\to\studio1.png'
$env:PHOTARA_SCENE_OUT = 'outputs/studio1_scene'
$env:PHOTARA_REFERENCE_DIR = 'outputs/studio1_moge2_reference'

python -m photara_forge prepare-photo --image $env:PHOTARA_REFERENCE_IMAGE `
  --prompt 'laboratory island workbench' --moge-version 2 `
  --sam-checkpoint 'C:\models\sam3.pt' --moge-checkpoint 'C:\models\moge2-model.pt' `
  --out $env:PHOTARA_REFERENCE_DIR --max-side 768 --resolution-level 6

python examples/studio1/fit_camera.py
python examples/studio1/build_recipe.py
& 'C:\path\to\blender.exe' -b --factory-startup --python-exit-code 1 `
  --python examples/studio1/build_blender.py
python examples/studio1/validate_scene.py
& 'C:\path\to\blender.exe' -b --factory-startup --python-exit-code 1 `
  --python examples/studio1/check_delivery.py
```

The output contains `laboratory.blend`, furniture-only `laboratory.glb`, full
geometry `laboratory.obj`, `scene.json`, reference and overview renders, mesh
audits and validation reports. The reference image is packed into the blend.
Regeneration replaces files in the selected output folder; use a new folder to
preserve earlier versions. Validation expects the 768 x 570 processed reference.

Recorded result: 205 parts, 15,472 base triangles; main island visible silhouette
IoU 0.784, six manually chosen corner reprojection RMSE 1.56 pixels. Individual
meshes pass closed-boundary, manifold, degenerate-face and winding checks.
The blend reopened and furniture GLB reimported with 169 mesh objects.

Known limitations and next corrections:

- Overall scene is close in layout but remains an approximation. Material and
  lighting, shelf dimensions/supports, exhaust hood orientation, stool visibility
  and local fixture shapes need further reference comparison.
- Island IoU does not meet the strict 0.90 gate; report status is `needs_review`.
  Only the island has a SAM mask, so this is not a whole-scene score.
- The 2.4 m island front width is an arbitrary scale assumption. Camera fitting
  uses manually selected corners and a MoGe-derived focal prior; fitted corners
  are not held-out validation. No exact metric recovery is claimed.
- Hidden surfaces and room layout are inferred. Mesh integrity does not certify
  inter-part intersections, attachment or structural strength.
- This run was directed by the current agent, using exported meshes and Blender
  inspection. It does not demonstrate an autonomous external vision backend.

## Appearance pass

Copy the original-sized studio1 photo to
`outputs/studio1_scene/reference_photo.png`, then run:

```powershell
photara-forge appearance-align --config examples/studio1/appearance.json `
  --out outputs/studio1_appearance --blender 'C:\path\to\blender.exe'
```

The supplied config selects manually matched cabinet, countertop, wall and red
elbow interior regions. These are fixed image regions, not automatically matched
semantic masks. Geometry, camera and resolution remain fixed. The config tests
exposure, cabinet/worktop/red base colors, worktop roughness, environment strength
and window-fill energy. It preserves the input blend and writes a new winning
scene and regional diagnostics. The search is an image-matching appearance pass;
review the whole scene and an alternate view before accepting the materials.

## Mapped-part diagnostics

Generate reference masks for this specific photo (SAM3 Python package required):

```powershell
$env:PHOTARA_REFERENCE_IMAGE = 'C:\path\to\studio1.png'
$env:PHOTARA_SAM_CHECKPOINT = 'C:\models\sam3.pt'
python examples/studio1/segment_parts.py
photara-forge evaluate-parts --config examples/studio1/parts.json `
  --out outputs/studio1_parts --blender 'C:\path\to\blender.exe'
```

The mapping expects the winning blend from the preceding appearance example and
the original-sized `reference_photo.png`. Inspect generated masks before using
them on another image. In studio1, the highest-confidence countertop instance
belongs to the left wall counter, so the example explicitly selects the verified
central-island instance (candidate 0). Mapping is at semantic-group granularity:
island, cupboard, exhaust arm, countertop. It does not establish separate
pixel-level correspondence for every door frame or joint inside those groups.

`appearance_parts.json` demonstrates a two-candidate red-material search using
these masks. It runs through `appearance-align` and scores common eroded interiors
while retaining separate geometry diagnostics and excluding shape mismatch.

The cupboard mapping in `parts.json` additionally includes manually annotated
internal opening/divider checks. The current model intentionally fails these
checks; use its reports to correct geometry before material fitting. A high
outer IoU does not pass the internal structure gate. These annotations are
specific approximate measurements from studio1, not an automatic geometry oracle.

The example additionally declares the wall-counter-to-left-wall spatial contract.
It currently fails parallelism and gap tolerances. Both that layout defect and
the cupboard internal-feature defect must be addressed before the strict mapped
appearance example can proceed. Validation only reports these errors; it does
not move the wall or counter to make the image appear aligned.
