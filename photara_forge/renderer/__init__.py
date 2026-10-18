"""Deterministic software renderer used when Blender is unavailable.

This renderer is intentionally simple: it produces silhouette, camera-space
depth and camera-space normal passes for evaluation.  Blender remains the
authoring/rendering backend for final assets.
"""

from photara_forge.renderer.software import RenderResult, render_meshes, render_scene

__all__ = ["RenderResult", "render_meshes", "render_scene"]

