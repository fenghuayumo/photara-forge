import numpy as np
import pytest

from photara_forge.datasets.fixtures import make_reference_cameras
from photara_forge.reference.bundle import LoadedViewData
from photara_forge.reference.view_split import (
    ViewSplit,
    split_reference_views,
)


def _loaded_views() -> dict[str, LoadedViewData]:
    cameras = make_reference_cameras(24, 24)
    views: dict[str, LoadedViewData] = {}
    for index, (name, camera) in enumerate(cameras.items()):
        mask = np.zeros((24, 24), dtype=bool)
        mask[4 + index : 18 + index, 4 + index : 18 + index] = True
        depth = np.full((24, 24), 0.4 + 0.01 * index, dtype=np.float32)
        normal = np.zeros((24, 24, 3), dtype=np.float32)
        normal[..., 2] = -1.0
        views[name] = LoadedViewData(
            camera=camera,
            mask=mask,
            depth=depth,
            normal=normal,
            part_masks={"body": mask.copy()},
            source="test",
        )
    return views


def test_split_preserves_input_order_and_view_objects() -> None:
    views = _loaded_views()
    split = split_reference_views(
        views, ["three_quarter", "front"]
    )

    assert isinstance(split, ViewSplit)
    # Input mapping order [front, side, three_quarter] is preserved in both
    # halves, not the order in which held-out names were requested.
    assert split.held_out_names == ["front", "three_quarter"]
    assert split.optimization_names == ["side"]
    assert split.optimization["side"] is views["side"]
    assert split.held_out["front"] is views["front"]


def test_split_returns_independent_mappings() -> None:
    views = _loaded_views()
    split = split_reference_views(views, ["side"])

    split.optimization.pop("front")
    split.held_out.clear()

    assert list(views) == ["front", "side", "three_quarter"]
    assert "front" in views
    assert "side" in views


def test_split_does_not_mutate_views_or_cameras() -> None:
    views = _loaded_views()
    snapshots = {
        name: {
            "mask": view.mask.copy(),
            "depth": view.depth.copy(),
            "normal": view.normal.copy(),
            "part_masks": {
                part_id: mask.copy() for part_id, mask in view.part_masks.items()
            },
            "camera": view.camera,
            "camera_fx": view.camera.fx,
            "rotation": view.camera.rotation.copy(),
            "translation": view.camera.translation.copy(),
        }
        for name, view in views.items()
    }

    split_reference_views(views, ["side"])

    for name, view in views.items():
        snapshot = snapshots[name]
        assert np.array_equal(view.mask, snapshot["mask"])
        assert np.array_equal(view.depth, snapshot["depth"])
        assert np.array_equal(view.normal, snapshot["normal"])
        for part_id, mask in view.part_masks.items():
            assert np.array_equal(mask, snapshot["part_masks"][part_id])
        assert view.camera is snapshot["camera"]
        assert view.camera.fx == snapshot["camera_fx"]
        assert np.array_equal(view.camera.rotation, snapshot["rotation"])
        assert np.array_equal(view.camera.translation, snapshot["translation"])


def test_split_rejects_unknown_names() -> None:
    views = _loaded_views()
    with pytest.raises(ValueError, match="unknown held-out"):
        split_reference_views(views, ["missing"])


def test_split_rejects_duplicate_names() -> None:
    views = _loaded_views()
    with pytest.raises(ValueError, match="duplicate held-out"):
        split_reference_views(views, ["side", "side"])


def test_split_rejects_empty_reference() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        split_reference_views({}, ["front"])


def test_split_rejects_empty_held_out_names() -> None:
    views = _loaded_views()
    with pytest.raises(ValueError, match="at least one held-out"):
        split_reference_views(views, [])


def test_split_rejects_empty_optimization_set() -> None:
    views = _loaded_views()
    with pytest.raises(ValueError, match="no optimization views"):
        split_reference_views(
            views, ["front", "side", "three_quarter"]
        )


def test_split_rejects_string_instead_of_name_sequence() -> None:
    views = _loaded_views()
    with pytest.raises(ValueError, match="sequence of names"):
        split_reference_views(views, "side")
