import numpy as np
import pytest
import trimesh

from photara_forge.scene.geometry import build_part_mesh, build_scene_meshes
from photara_forge.scene.graph import PartNode, SceneGraph
from photara_forge.scene.ops import set_parameter_operation


def _body() -> PartNode:
    return PartNode(
        id="body",
        semantic_type="lathe",
        parameters={
            "outer_radius": 0.045,
            "height": 0.10,
            "wall_thickness": 0.004,
            "bottom_thickness": 0.006,
            "sections": 32,
        },
        modifiable_parameters=["outer_radius", "height"],
        parameter_bounds={"outer_radius": [0.03, 0.06], "height": [0.07, 0.13]},
    )


def _handle() -> PartNode:
    return PartNode(
        id="handle",
        semantic_type="torus_arc",
        parameters={
            "major_radius": 0.035,
            "minor_radius": 0.006,
            "arc_degrees": 160.0,
            "arc_segments": 20,
            "tube_sections": 10,
        },
        transform={"position": [0.03, 0.0, 0.055]},
    )


def test_parametric_parts_are_watertight() -> None:
    for part in (_body(), _handle()):
        mesh = build_part_mesh(part)
        assert mesh.is_watertight
        assert mesh.is_winding_consistent
        assert len(mesh.faces) > 0


def test_parameter_change_changes_geometry() -> None:
    scene = SceneGraph(scene_id="mug", parts={"body": _body(), "handle": _handle()})
    narrow = build_scene_meshes(scene)["body"]
    candidate, operation = set_parameter_operation(
        scene, "body", "outer_radius", 0.052, reason="test"
    )
    wide = build_scene_meshes(candidate)["body"]
    assert wide.extents[0] > narrow.extents[0]
    assert operation.parameters_before == {"outer_radius": 0.045}
    assert operation.parameters_after == {"outer_radius": 0.052}


def test_transform_parameter_editing() -> None:
    handle = _handle()
    handle.modifiable_parameters = ["transform.position.z"]
    handle.parameter_bounds = {"transform.position.z": [0.03, 0.08]}
    assert handle.get_value("transform.position.z") == pytest.approx(0.055)
    handle.set_value("transform.position.z", 0.06)
    mesh = build_part_mesh(handle)
    assert mesh.centroid[2] == pytest.approx(0.06, abs=1e-3)
    with pytest.raises(ValueError):
        handle.set_value("transform.position.z", 1.0)


def test_scene_round_trip(tmp_path) -> None:
    scene = SceneGraph(scene_id="mug", parts={"body": _body(), "handle": _handle()})
    path = scene.save(tmp_path / "scene.json")
    restored = SceneGraph.load(path)
    assert restored.to_dict() == scene.to_dict()
    assert not restored.validate()


def test_bad_mesh_quality_detected_by_trimesh() -> None:
    box = trimesh.creation.box(extents=(1, 1, 1))
    assert box.is_watertight
    broken = trimesh.Trimesh(vertices=box.vertices, faces=box.faces[:-1], process=False)
    assert not broken.is_watertight
