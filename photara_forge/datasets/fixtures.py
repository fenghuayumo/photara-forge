"""Controlled synthetic fixtures for metric and loop validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
import trimesh

from photara_forge.reference.bundle import ReferenceBundle, ReferenceView
from photara_forge.reference.camera import Camera
from photara_forge.renderer.software import render_scene
from photara_forge.scene.geometry import build_scene_meshes, compose_scene_mesh
from photara_forge.scene.graph import PartNode, SceneGraph


def make_mug_scene(*, scene_id: str = "synthetic_mug", version: int = 0) -> SceneGraph:
    body = PartNode(
        id="body",
        semantic_type="lathe",
        parameters={
            "outer_radius": 0.045,
            "height": 0.10,
            "wall_thickness": 0.004,
            "bottom_thickness": 0.006,
            "sections": 40,
        },
        constraints=["upright", "wall_thickness_positive"],
        evidence=["front_mask", "text_spec"],
        modifiable_parameters=["outer_radius", "height"],
        parameter_bounds={
            "outer_radius": [0.030, 0.060],
            "height": [0.070, 0.130],
        },
        description="Hollow tapered mug body generated as a surface of revolution.",
    )
    handle = PartNode(
        id="handle",
        semantic_type="torus_arc",
        parameters={
            "major_radius": 0.035,
            "minor_radius": 0.0065,
            "arc_degrees": 160.0,
            "arc_segments": 24,
            "tube_sections": 12,
        },
        transform={"position": [0.030, 0.0, 0.055]},
        constraints=["attached_to_body"],
        evidence=["side_mask"],
        modifiable_parameters=[
            "major_radius",
            "minor_radius",
            "transform.position.z",
        ],
        protected_parameters=["arc_degrees"],
        parameter_bounds={
            "major_radius": [0.020, 0.050],
            "minor_radius": [0.004, 0.010],
            "transform.position.z": [0.030, 0.085],
        },
        description="Semicircular swept handle attached to the body side.",
    )
    return SceneGraph(
        scene_id=scene_id,
        version=version,
        parts={"body": body, "handle": handle},
        metadata={"object_family": "mug", "synthetic_fixture": True},
    )


def make_initial_mug_scene() -> SceneGraph:
    """A deliberately wrong but valid starting point for the closed loop."""

    scene = make_mug_scene(scene_id="synthetic_mug_candidate", version=1)
    scene.set_parameter("body", "outer_radius", 0.053)
    scene.set_parameter("body", "height", 0.090)
    scene.set_parameter("handle", "major_radius", 0.027)
    scene.set_parameter("handle", "minor_radius", 0.0085)
    scene.set_parameter("handle", "transform.position.z", 0.043)
    scene.metadata["initial_perturbation"] = {
        "body.outer_radius": [0.045, 0.053],
        "body.height": [0.10, 0.09],
        "handle.major_radius": [0.035, 0.027],
        "handle.minor_radius": [0.0065, 0.0085],
        "handle.transform.position.z": [0.055, 0.043],
    }
    return scene


def make_reference_cameras(width: int = 128, height: int = 128) -> dict[str, Camera]:
    target = (0.005, 0.0, 0.052)
    return {
        "front": Camera.from_look_at(
            "front",
            position=(0.0, -0.38, 0.075),
            target=target,
            width=width,
            height=height,
            fov_y_degrees=38.0,
        ),
        "side": Camera.from_look_at(
            "side",
            position=(0.40, -0.03, 0.080),
            target=target,
            width=width,
            height=height,
            fov_y_degrees=38.0,
        ),
        "three_quarter": Camera.from_look_at(
            "three_quarter",
            position=(0.25, -0.27, 0.185),
            target=(0.0, 0.0, 0.052),
            width=width,
            height=height,
            fov_y_degrees=40.0,
        ),
    }


def create_reference_bundle(
    scene: SceneGraph,
    cameras: Mapping[str, Camera],
    out_dir: str | Path,
    *,
    text_spec: dict | None = None,
) -> ReferenceBundle:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meshes = build_scene_meshes(scene)
    scene_mesh = compose_scene_mesh(scene)
    (out_dir / "parts").mkdir(parents=True, exist_ok=True)
    scene_mesh.export(out_dir / "scene.obj")
    part_meshes: dict[str, str] = {}
    for part_id, mesh in meshes.items():
        relative = f"parts/{part_id}.obj"
        mesh.export(out_dir / relative)
        part_meshes[part_id] = relative

    views: list[ReferenceView] = []
    for camera_name, camera in cameras.items():
        view_dir = out_dir / "views" / camera_name
        view_dir.mkdir(parents=True, exist_ok=True)
        render = render_scene(scene, camera, meshes=meshes)
        mask_path = f"views/{camera_name}/mask.png"
        depth_path = f"views/{camera_name}/depth.npy"
        normal_path = f"views/{camera_name}/normal.npy"
        rgb_path = f"views/{camera_name}/rgb.png"
        cv2.imwrite(
            str(out_dir / mask_path), (render.mask.astype(np.uint8) * 255)
        )
        np.save(out_dir / depth_path, render.depth.astype(np.float32))
        np.save(out_dir / normal_path, render.normal.astype(np.float32))
        cv2.imwrite(
            str(out_dir / rgb_path),
            cv2.cvtColor(_neutral_shade(render), cv2.COLOR_RGB2BGR),
        )
        part_mask_paths: dict[str, str] = {}
        for part_id in meshes:
            relative = f"views/{camera_name}/part_{part_id}.png"
            cv2.imwrite(
                str(out_dir / relative),
                (render.part_mask(part_id).astype(np.uint8) * 255),
            )
            part_mask_paths[part_id] = relative
        views.append(
            ReferenceView(
                camera=camera,
                rgb_path=rgb_path,
                mask_path=mask_path,
                depth_path=depth_path,
                normal_path=normal_path,
                part_mask_paths=part_mask_paths,
                source="synthetic",
                metadata={"fixture": "synthetic_mug", "depth_definition": "camera_z"},
            )
        )

    bundle = ReferenceBundle(
        views=views,
        text_spec=text_spec
        or {
            "category": "mug",
            "parts": ["hollow body", "attached handle"],
            "symmetry": "rotational about Z except handle",
        },
        units="m",
        surface_mesh_path="scene.obj",
        part_meshes=part_meshes,
        metadata={
            "fixture": "synthetic_mug",
            "source_scene_id": scene.scene_id,
            "camera_set_id": "synthetic_mug_cameras_v1",
            "renderer": "software-zbuffer",
            "metric_version": "mvp-0.1",
        },
    )
    bundle.save(out_dir / "bundle.json")
    (out_dir / "reference_manifest.json").write_text(
        json.dumps(bundle.to_dict(), indent=2), encoding="utf-8"
    )
    return bundle


def load_reference_bundle(
    bundle_path: str | Path,
) -> tuple[ReferenceBundle, dict, trimesh.Trimesh | None, dict[str, trimesh.Trimesh]]:
    bundle_path = Path(bundle_path)
    root = bundle_path.parent
    bundle = ReferenceBundle.load(bundle_path)
    data = bundle.load_data(root)
    surface_mesh = None
    if bundle.surface_mesh_path:
        surface_mesh = _load_mesh(root / bundle.surface_mesh_path)
    part_meshes = {
        part_id: _load_mesh(root / relative)
        for part_id, relative in bundle.part_meshes.items()
    }
    return bundle, data, surface_mesh, part_meshes


def _load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)
    return loaded


def _neutral_shade(render) -> np.ndarray:
    height, width = render.mask.shape
    image = np.zeros((height, width, 3), dtype=np.uint8)
    normals = render.normal
    light = np.array([0.4, -0.6, -0.7], dtype=np.float64)
    light /= np.linalg.norm(light)
    shade = np.clip(np.sum(normals * light, axis=2), 0.0, 1.0)
    gray = (55.0 + 170.0 * shade).astype(np.uint8)
    for channel in range(3):
        image[..., channel] = np.where(render.mask, gray, 0)
    return image
