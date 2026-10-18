"""Export scene assets and optionally execute the Blender backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from photara_forge.blender_backend.executor import (
    BlenderNotFoundError,
    find_blender_executable,
    run_blender_script,
)
from photara_forge.blender_backend.scene_builder import build_scene_script
from photara_forge.reference.camera import Camera
from photara_forge.scene.geometry import build_scene_meshes
from photara_forge.scene.graph import SceneGraph


def export_for_blender(
    scene: SceneGraph,
    cameras: Mapping[str, Camera],
    out_dir: str | Path,
    *,
    blender_bin: str | None = None,
    run_blender: bool = False,
    timeout: float = 600.0,
) -> dict:
    out_dir = Path(out_dir)
    asset_dir = out_dir / "assets"
    part_dir = asset_dir / "parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    for part_id, mesh in build_scene_meshes(scene).items():
        mesh.export(part_dir / f"{part_id}.obj")
    scene.save(asset_dir / "scene.json")
    (asset_dir / "cameras.json").write_text(
        json.dumps(
            {name: camera.to_dict() for name, camera in cameras.items()}, indent=2
        ),
        encoding="utf-8",
    )
    first_camera = next(iter(cameras.values()))
    script = build_scene_script(
        scene,
        cameras,
        asset_dir=asset_dir,
        output_dir=out_dir / "blender_out",
        resolution=(first_camera.width, first_camera.height),
    )
    script_path = out_dir / "build_scene.py"
    script_path.write_text(script, encoding="utf-8")
    manifest = {
        "status": "script_written",
        "scene_id": scene.scene_id,
        "version": scene.version_label,
        "script": str(script_path),
        "assets": str(asset_dir),
        "output_dir": str(out_dir / "blender_out"),
        "cameras": list(cameras.keys()),
        "blender_executable": find_blender_executable(blender_bin),
    }
    if run_blender:
        execution = run_blender_script(
            script_path,
            blender_bin=blender_bin,
            timeout=timeout,
            log_path=out_dir / "blender.log",
        )
        manifest["status"] = execution["status"]
        manifest["execution"] = {
            key: value
            for key, value in execution.items()
            if key not in {"log", "command"}
        }
    (out_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
