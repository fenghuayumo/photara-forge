---
name: photara-randomized-pick
description: Adapt a recorded Photara Forge fruit pick to sampled tabletop positions and measure contact grasp success with StiffGIPC. Use for apple-pick replay, tabletop XY domain randomization, and grasp coverage evaluation.
---

# Randomized tabletop picking

Start with a single-fruit pick-and-hold configuration for `video-sim`. Read [the video simulation guide](../../../docs/video_simulation.md), especially the input contracts and tabletop position trials. The G1 apple example generator is [make_apple_config.py](../../../examples/video_sim/make_apple_config.py). Use existing reviewed geometry, URDF, base trajectory, camera calibration and recorded motion. For a longer sequence, isolate the pick and hold before release or deposit.

1. Verify the nominal fruit starts on its intended tabletop. Use a free fruit and opposing driven fingers. Confirm the hold window, gripper axes, scene scale and StiffGIPC substep contact reporting. Keep assisted grasp results separate.
2. Choose XY offsets in Blender world meters within a clear, supported patch. Inspect reach, fruit extent and tabletop holes or obstacles. The footprint gate tests the convex tabletop outline. Finish the approach ramp before finger closure begins.
3. Run `python -m photara_forge randomize-pick` from the repo root with fruit, palm and support IDs and an approach window. Use repeatable `--xy X Y` for specific world-space fruit centers, or use bounds, seed and sample count for random offsets. Use `--prepare-only` to inspect configs. Each trial changes the fruit's initial pose and the bounded IK target through the grasp and hold.
4. Read `results.json` and the first failing stage in each trial's `workflow.json`. A physical pass requires feasible planning, successful bake, gripper/table clearance, lift, hold stability and sustained simultaneous native finger contacts. Check the contact force peaks and set `max_contact_force_n` when a defensible limit is available. Keep failed, unreachable and unsupported samples in the denominator. Review edge failures before expanding the region.
5. Render selected passes and failures for visual review. The original fruit pixels no longer apply after relocation. Inspect approach, contact and lift for the new scene.

For a bounded placement region, add `--include-boundary` to test its corners and edge midpoints separately from uniformly sampled positions. Report seed, bounds, baseline result, sampled and boundary pass counts, and failure modes. The goal uses simulator ground-truth XY. Evaluate video-based localization and real-robot transfer separately.

When a batch fails, inspect the first failed gate. At planning, check reach, joint limits and palm orientation. At contact, inspect pad overlap, closing timing and force traces before adjusting the controller. At bake, identify the body with an affine mismatch and check transient strain before changing any tolerance. Use a fresh output directory after changing the config. Evaluate tuned parameters on a fresh seed before reporting coverage.
