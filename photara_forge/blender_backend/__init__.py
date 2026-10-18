"""Blender execution backend.

The MVP exports deterministic OBJ assets plus a generated ``bpy`` script.  The
script can run in a background Blender process; the evaluator also has a
pure-Python renderer so the closed loop can be tested without Blender.
"""

from photara_forge.blender_backend.exporter import (
    BlenderNotFoundError,
    export_for_blender,
    find_blender_executable,
)

__all__ = ["BlenderNotFoundError", "export_for_blender", "find_blender_executable"]
