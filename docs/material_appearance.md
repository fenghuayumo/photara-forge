# Agent material assessment and constrained appearance refinement

For reference-driven modeling, the agent orchestrates the stages. SAM3 localizes
instances from text prompts; it does not identify physical materials. After
reviewing the original photo and the selected SAM masks, the agent records a
material hypothesis for each surface, including the semantic part, Blender
object binding, evidence, confidence, and plausible alternative categories.

A multi-material object such as a cabinet must have separate glazing, painted
frame and metal hardware bindings. Do not assign the entire cabinet to glass.
The current initializer requires each bound Blender object to have at most one
material slot; split mixed-material objects into explicit surface objects first.

## Assessment artifact

Save the agent's assessment beside the perception/modeling artifacts:

```json
{
  "assessments": [{
    "id": "cabinet_glazing",
    "part_id": "cabinet",
    "object_label": "transparent cabinet door panes",
    "objects": ["cabinet_glass_left", "cabinet_glass_right"],
    "category": "glass",
    "confidence": 0.9,
    "source": "agent_visual_assessment",
    "evidence": [
      "photo and selected SAM cabinet mask: shelf lines are visible through the panes",
      "narrow reflected highlights at the pane edges"
    ],
    "alternatives": ["transparent_plastic"],
    "initial": {
      "Roughness": 0.12,
      "IOR": 1.45
    },
    "refine": {
      "Roughness": {"bounds": [0.04, 0.3], "values": [0.06, 0.12, 0.22]}
    }
  }]
}
```

Confidence describes the agent's material hypothesis, not the SAM detection
score. Alternatives are recorded for later agent review; the optimizer does
not automatically classify materials or switch between these categories.

Supported categories are glass, transparent_plastic, metal, painted_metal,
plastic, laminate, stone, ceramic, wood, rubber, concrete, plaster and fabric.
Fabric initializes an opaque, rough dielectric; loop pile, weave geometry and
sheen remain asset-specific and are not recovered by the category preset.
Initial input colors and candidate colors are linear Blender RGBA. A dark
pixel behind glass is not evidence of dark glass albedo: lighting, reflection
and the interior also affect that pixel.

## Appearance configuration

Use the existing appearance-align entry point with a material assessment file:

```json
{
  "blend": "scene.blend",
  "reference": "reference/rgb.png",
  "material_assessments": "reference/material_assessments.json",
  "parts": [{
    "name": "cabinet_glazing",
    "reference_mask": "reference/glazing_mask.png",
    "objects": ["cabinet_glass_left", "cabinet_glass_right"],
    "edge_margin": 3
  }],
  "parameters": [{
    "kind": "world",
    "property": "Strength",
    "bounds": [0, 2],
    "values": [0.3, 0.6]
  }],
  "rounds": 1,
  "max_candidates": 32,
  "samples": 32
}
```

Inline material_priors is also supported; do not supply it together with
material_assessments. Parts or legacy polygon regions remain mutually exclusive.
Use selected SAM object masks together with explicit surface annotations when
the SAM instance contains several materials. Do not label manually annotated
surface masks as SAM material predictions.

The engine validates every assessment and object binding, creates a Principled
BSDF preset for its category, and assigns it to the declared surface objects.
It saves both the original appearance report and the initialized baseline, then
refines from that initialized baseline. Search candidates are generated from
the category preset and optional refine overrides. Explicit parameters override
generated candidates for the same named input.

Glass maintains Metallic=0, Transmission Weight between 0.8 and 1, and IOR
between 1.4 and 1.6. Bare metal maintains Metallic between 0.95 and 1 and zero
transmission. Painted metal is an opaque dielectric coating, not bare metal.
Both the optimizer and the actual Blender worker enforce category bounds, so
a candidate cannot win by turning glass into an opaque surface.

Each candidate reopens the original blend, reapplies initialization and the
complete accepted state, and renders with a fixed seed. Geometry, camera and
visibility checks remain in place. Existing regional regression rules still
decide acceptance. Initialization is an explicit agent hypothesis and may
increase the pixel loss; it is not falsely reported as a measured improvement.

material_assessments.json, before_material_initialization/, initial/,
candidate directories, receipts and result.json preserve the hypothesis,
bindings, source file hash, shaders and decisions. Transparent materials use
opaque Workbench masks for primary surface correspondence; this mask pass
does not certify transmitted contents or secondary reflections. Color fitting
cannot certify shelf geometry, thickness, contact, collision or whole-scene
likeness. Continue structural checks and visual review independently.

## Agent execution order

1. Execute SAM/MoGe perception and review candidate instance masks.
2. Record object labels and material hypotheses with evidence and uncertainty.
3. Model physical component structure, shared planes and consistent thickness.
4. Optimize layout under support/contact constraints; reject invalid solids.
5. Bind each material hypothesis to the modeled surface objects.
6. Initialize category-specific PBR materials, then refine using the project
   renderer and acceptance rules.
7. Inspect the final renders and retain failure status when geometry or visual
   acceptance has not passed.
