---
name: photara-modeling
description: Plan reference-conditioned parameterized parts and repair their geometry in Photara Forge visual-align.
---

# Reference-conditioned modeling

Use the runtime operation catalog as the executable contract. Return data only;
never return Python, file paths, or unsupported Blender commands.

Inspect the reference and all inspection views. Separate measured evidence from
assumptions: inspection-only back views do not establish hidden geometry truth.
Use the supplied world units and Z-up convention. Never infer physical scale
from uncalibrated pixel measurements.

Choose geometry from the dominant shape: box for planar solids; cylinder for
straight round solids; lathe with an explicit [radius,z] profile for rotational
forms; torus_arc for circular handles; tube/curve_sweep with an explicit XYZ path
for bent connections; sphere for round volumes. A lathe profile must close along
the axis or itself to produce a closed solid. Sweeps need distinct path points.
Do not substitute a smooth sphere for a faceted panel.

Work in stages: establish overall proportions, add evidenced missing parts and
connections, then refine profiles and sweep paths. Stage hints are guidance;
fix an earlier structural defect whenever evidence requires it. Prefer bounded
scalar actions when the existing representation can express the correction.
Use add_part only for an evidenced missing semantic part. Use replace_part only
when the existing representation cannot express the observed shape; preserve its
stable ID, transform, constraints, and editing policy. Protected parts cannot be
replaced. Do not claim physical attachment or strength from visual overlap.

For topology proposals return operations instead of actions. Include a plan with
stage, rationale, and evidence (image view names and observed defects). Propose
one coherent correction per round, at most eight operations. Runtime executes
atomically, evaluates and rolls back regressions. Scalar actions additionally
use local backtracking. Never declare done alongside modifications. A final edit
needs another review round. If unsupported operations are needed, describe the
limitation in diagnosis rather than inventing commands.
The parameterized catalog also supports `rounded_panel` (closed rounded XY
slab with true Z thickness, bounded bend/crown) and `tapered_leg` (square tapered
leg with horizontal ends and a bounded XY foot offset). These families preserve
editable geometry for upholstered furniture hypotheses; their existence does
not certify a particular chair's hidden shape or structural support.
`fluted_bottle` represents a hollow bottle with an ascending outer radial
profile, bounded wall/bottom thickness and smoothly twisting longitudinal
flutes. Use the brand reference to justify flute count/depth/twist; do not
substitute this feature for an axisymmetric lathe when the reference is round.
The geometry family does not establish manufacturing dimensions or label art.
`lobed_solid` is a closed radial solid for approximately rotational fruit and
similar forms. Its bounded exponent, taper, ellipticity, shallow lobes and axial
dimples preserve an editable solid. Use reference evidence for every shape
choice; a fitted lobe count or dimple depth is not a physical measurement.

`radial_field_solid` supports closed, star-shaped objects with nonperiodic
measured relief. Supply a positive nominal radius, normalized `radii` on 8..256
latitude rings by 16..512 longitude samples, two `pole_radii`, and a bounded
`relief_strength` in 0..1. Samples must remain in .35..1.8. Retain the registered
views, fitting history and uncertainty; do not invent noise as observed wrinkles.
This family cannot represent overhangs, internal cracks or separate folded sheets.
