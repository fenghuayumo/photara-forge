import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

from photara_forge.reference.bundle import ReferenceBundle
from photara_forge.reference.colmap import (
    build_colmap_reference_bundle,
    colmap_camera,
    qvec_to_rotation,
    read_cameras_text,
    read_images_text,
    read_points3d_text,
    reprojection_error_report,
)


def test_qvec_identity_and_rotation() -> None:
    assert np.allclose(qvec_to_rotation(np.array([1.0, 0.0, 0.0, 0.0])), np.eye(3))
    angle = np.pi / 2
    qvec = np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])
    rotation = qvec_to_rotation(qvec)
    assert np.allclose(rotation @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])


def test_colmap_text_round_trip_and_reprojection(tmp_path: Path) -> None:
    sparse = tmp_path / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text(
        "1 PINHOLE 100 100 100 100 50 50\n", encoding="utf-8"
    )
    (sparse / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 image.png\n"
        "50 50 1\n",
        encoding="utf-8",
    )
    (sparse / "points3D.txt").write_text(
        "1 0 0 1 255 255 255 0.0 1 0\n", encoding="utf-8"
    )
    cameras = read_cameras_text(sparse / "cameras.txt")
    images = read_images_text(sparse / "images.txt")
    assert len(images) == 1
    assert images[0].observations == [(50.0, 50.0, 1)]
    points = read_points3d_text(sparse / "points3D.txt")
    assert np.allclose(points[1], [0.0, 0.0, 1.0])
    camera = colmap_camera(cameras[1], images[0])
    uv, depth, valid = camera.project(points[1][None, :])
    assert valid[0]
    assert np.allclose(uv[0], [50.0, 50.0])
    report = reprojection_error_report(sparse, images, cameras)
    assert report["status"] == "ok"
    assert report["median_px"] < 1e-9


def test_build_colmap_bundle_with_masks_and_points(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    sparse = root / "sparse" / "0"
    images = root / "images"
    masks = root / "masks"
    sparse.mkdir(parents=True)
    images.mkdir(parents=True)
    masks.mkdir(parents=True)
    (sparse / "cameras.txt").write_text(
        "1 PINHOLE 100 100 100 100 50 50\n", encoding="utf-8"
    )
    (sparse / "images.txt").write_text(
        "1 1 0 0 0 0 0 0 1 image.png\n"
        "50 50 1\n",
        encoding="utf-8",
    )
    (sparse / "points3D.txt").write_text(
        "1 0 0 1 255 255 255 0.0 1 0\n", encoding="utf-8"
    )
    cv2.imwrite(str(images / "image.png"), np.zeros((100, 100, 3), np.uint8))
    mask = np.zeros((100, 100), np.uint8)
    mask[25:75, 25:75] = 255
    cv2.imwrite(str(masks / "image.png"), mask)
    trimesh.PointCloud(vertices=np.array([[0.0, 0.0, 1.0]])).export(
        sparse / "points3D.ply"
    )
    out = tmp_path / "bundle"
    result = build_colmap_reference_bundle(
        sparse, images, masks, out, max_views=1, resolution=50
    )
    assert result["view_count"] == 1
    bundle = ReferenceBundle.load(result["bundle_path"])
    assert bundle.views[0].camera.width == 50
    assert bundle.views[0].camera.fx == 50.0
    assert bundle.views[0].camera.cx == 24.75
    loaded = bundle.load_data(out)
    assert loaded["image"].mask.sum() == 625
    assert bundle.pointcloud_path is not None
    assert (out / bundle.pointcloud_path).exists()
    manifest = json.loads((out / "bundle.json").read_text(encoding="utf-8"))
    assert manifest["metadata"]["camera_convention"] == "opencv_world_to_camera"
