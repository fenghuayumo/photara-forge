"""Audit or repair the recorded head camera handoff in robot_pick scenes.

Run in Blender background mode with --python-exit-code 1. By default this
checks the open file. Pass -- --output new.blend to apply the known repair.
"""

import argparse
from pathlib import Path
import sys

import bpy
import numpy as np


OLD = "1.0 if 1300 <= frame < 2001 else 0.0"
FIXED = "1.0 if 1392 <= frame < 2001 else 0.0"


def run(output):
    scene = bpy.context.scene
    camera = scene.objects["Robot_cam_head"]
    if camera.parent is None or camera.parent.name != "G1::d435_link":
        raise ValueError("Expected head camera parent G1::d435_link")
    constraint = camera.constraints["动作修订 1300–2000"]
    driver = camera.animation_data.drivers.find(constraint.path_from_id("influence"))
    if driver is None or driver.driver.expression not in (OLD, FIXED):
        raise ValueError("Unrecognized head camera revision driver")
    if output and output.exists():
        raise FileExistsError(output)

    frame, subframe = scene.frame_current, scene.frame_subframe
    original = driver.driver.expression
    try:
        if output:
            driver.driver.expression = FIXED
        for half_frame in range(1296 * 2, 1400 * 2 + 1):
            scene.frame_set(half_frame // 2, subframe=(half_frame % 2) / 2)
            mount = camera.parent.matrix_world @ camera.matrix_parent_inverse @ camera.matrix_basis
            if not np.allclose(camera.matrix_world, mount, rtol=0, atol=1e-4):
                raise ValueError(f"Camera departs from mount at frame {half_frame / 2:g}")
        scene.frame_set(frame, subframe=subframe)
        if output:
            bpy.ops.wm.save_as_mainfile(filepath=str(output), copy=True)
        print("Verified head camera mount through frames 1296–1400")
    finally:
        if output:
            driver.driver.expression = original
        scene.frame_set(frame, subframe=subframe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    run(args.output.resolve() if args.output else None)
