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
