"""Recorded-video robot replay, contact simulation and camera video delivery.

This package does not infer an arbitrary robot's 3D motion from RGB alone.
Missing calibration, motion and visual acceptance remain explicit handoffs.
"""

__all__ = ["STAGES", "run_video_sim"]


def __getattr__(name):
    # Blender workers do not need scipy or the host orchestration dependencies.
    if name in __all__:
        from . import workflow
        return getattr(workflow, name)
    raise AttributeError(name)
