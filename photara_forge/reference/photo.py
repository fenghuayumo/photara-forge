"""Create a portable, auditable single-photo reference from learned priors."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageOps
import trimesh

from photara_forge.reference.bundle import ReferenceBundle, ReferenceView
from photara_forge.reference.camera import Camera
from photara_forge.reference.learned_backends import Sam3Backend, MoGe3Backend, MoGe2Backend, SegmentationResult
from photara_forge.reference.monocular_geometry import MonocularGeometry


def select_instance(result: SegmentationResult, shape, index=None, target=None):
    masks, scores = np.asarray(result.masks), np.asarray(result.scores)
    if masks.ndim != 3 or masks.shape[1:] != shape or scores.shape != (len(masks),):
        raise ValueError("segmentation must return N,H,W masks and N scores at image resolution")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("segmentation scores must be finite probabilities")
    masks = masks.astype(bool)
    if target is not None:
        # A part prompt may find parts on several instances. Only retain pixels
        # inside the selected target; rank by in-target area, then score.
        masks = masks & target[None]
    nonempty = [i for i in range(len(masks)) if masks[i].any()]
    if index is None:
        if not nonempty:
            raise ValueError("segmentation returned no matching nonempty instance")
        index = max(nonempty, key=lambda i: (int(masks[i].sum()), scores[i])) if target is not None else max(nonempty, key=lambda i: scores[i])
    if type(index) is not int or index not in nonempty:
        raise ValueError("instance index is out of range or selects an empty mask")
    return masks[index].copy(), {"selected_index": index, "scores": scores.tolist(),
                                  "selection": "part_overlap" if target is not None else "index_or_highest_score",
                                  **result.metadata}


def infer_models(rgb, prompt, part_prompts, *, sam_checkpoint=None, moge_checkpoint,
                 device="cuda", threshold=0.5, resolution_level=9, refine_steps=3, fov_x=None,
                 segmentation_backend=None, geometry_backend=None, moge_version="3", target_mode="prompt"):
    if moge_version not in {"2", "3"}:
        raise ValueError("moge_version must be 2 or 3")
    own_sam = segmentation_backend is None
    sam = segmentation_backend or Sam3Backend(sam_checkpoint, device=device, threshold=threshold)
    try:
        target = sam.segment(rgb, prompt) if target_mode == 'prompt' else None
        parts = {name: sam.segment(rgb, text) for name, text in part_prompts.items()}
        if target is None:
            target = SegmentationResult(np.zeros((1, *rgb.shape[:2]), dtype=bool), np.ones(1),
                                        {'model': 'sam3', 'selection': 'selected_part_union'})
    finally:
        if own_sam:
            sam.close()  # release SAM before loading MoGe on the same GPU
    moge = geometry_backend or ({"2": MoGe2Backend, "3": MoGe3Backend}[moge_version])(moge_checkpoint, device=device,
        resolution_level=resolution_level, refine_steps=refine_steps, fov_x=fov_x)
    return target, parts, moge.estimate(rgb)


def _external_infer(python, rgb, config):
    with tempfile.TemporaryDirectory(prefix="photara_inference_") as directory:
        root = Path(directory)
        Image.fromarray(rgb).save(root / "image.png")
        (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
        completed = subprocess.run([str(python), "-m", "photara_forge.reference.inference_worker",
                                    str(root)], capture_output=True, text=True, timeout=3600)
        if completed.returncode:
            raise RuntimeError("Perception worker failed:\n" + completed.stderr[-6000:] + completed.stdout[-2000:])
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        with np.load(root / "predictions.npz", allow_pickle=False) as arrays:
            target = SegmentationResult(arrays["target_masks"], arrays["target_scores"], metadata["target"])
            parts = {name: SegmentationResult(arrays[f"part_{name}_masks"], arrays[f"part_{name}_scores"], meta)
                     for name, meta in metadata["parts"].items()}
            geometry = MonocularGeometry(depth=arrays["depth"], points_camera=arrays["points"],
                intrinsics=arrays["intrinsics"], valid_mask=arrays["valid"],
                normal=arrays["normal"] if "normal" in arrays else None,
                model_name="MoGe", model_version=config.get("moge_version", "3"), scale_is_metric=True,
                metadata=metadata["geometry"])
        return target, parts, geometry


def prepare_photo_reference(image_path, out_dir, *, prompt, moge_checkpoint,
                            sam_checkpoint=None, part_prompts=None, instance_index=None,
                            device="cuda", threshold=0.5, resolution_level=9, refine_steps=3,
                            fov_x=None, max_side=1024, scale_anchor=None, known_distance_m=None,
                            inference_python=None, segmentation_backend=None, geometry_backend=None, moge_version="3",
                            target_mode="prompt", part_instance_indices=None):
    """Run perception once; reuse bundle.json in evaluate/align/export-blender.

    World +Z is image-up, +X is image-right, +Y is camera-forward. The selected
    visible cloud is centred in X/Y and placed on Z=0. This is a convention,
    not an estimated object pose or a recovered ground plane.
    """
    out = Path(out_dir).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("output must be a new or empty directory")
    parts = dict(part_prompts or {})
    indices = dict(part_instance_indices or {})
    if target_mode not in {'prompt', 'part_union'} or (target_mode == 'part_union' and not parts):
        raise ValueError('target_mode must be prompt or part_union with nonempty part prompts')
    if set(indices)-set(parts) or any(type(v) is not int or v < 0 for v in indices.values()):
        raise ValueError('part instance indices must name known parts and nonnegative integer indices')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("target prompt must be nonempty")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not isinstance(text, str) or not text.strip()
           for name, text in parts.items()):
        raise ValueError("part IDs must be safe filenames and part prompts must be nonempty")
    if type(max_side) is not int or max_side < 8:
        raise ValueError("max_side must be an integer >= 8")
    if (scale_anchor is None) != (known_distance_m is None):
        raise ValueError("scale_anchor and known_distance_m must be provided together")
    if known_distance_m is not None and (not np.isfinite(known_distance_m) or known_distance_m <= 0):
        raise ValueError("known distance must be positive and finite")
    with Image.open(image_path) as source:
        oriented = ImageOps.exif_transpose(source).convert("RGB")
        original_size = oriented.size
        oriented.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        rgb = np.array(oriented)
    h, w = rgb.shape[:2]
    config = dict(prompt=prompt, part_prompts=parts, sam_checkpoint=sam_checkpoint,
                  moge_checkpoint=moge_checkpoint, device=device, threshold=threshold,
                  resolution_level=resolution_level, refine_steps=refine_steps, fov_x=fov_x, moge_version=moge_version,
                  target_mode=target_mode)
    if inference_python:
        if segmentation_backend is not None or geometry_backend is not None:
            raise ValueError("injected backends cannot be combined with inference_python")
        target_result, part_results, geometry = _external_infer(inference_python, rgb, config)
    else:
        target_result, part_results, geometry = infer_models(rgb, **config,
            segmentation_backend=segmentation_backend, geometry_backend=geometry_backend)
    part_masks, part_meta = {}, {}
    if target_mode == 'part_union':
        if instance_index is not None:
            raise ValueError('target instance_index is incompatible with part_union')
        for name, result in part_results.items():
            part_masks[name], part_meta[name] = select_instance(result, (h, w), indices.get(name))
        mask = np.logical_or.reduce(list(part_masks.values()))
        target_meta = {'model': 'sam3', 'selection': 'selected_part_union', 'parts': list(parts)}
    else:
        mask, target_meta = select_instance(target_result, (h, w), instance_index)
        for name, result in part_results.items():
            part_masks[name], part_meta[name] = select_instance(result, (h, w), indices.get(name), target=mask)

    depth = np.array(geometry.depth, dtype=np.float64, copy=True)
    k = np.array(geometry.intrinsics, dtype=np.float64, copy=True)
    if depth.shape != (h, w) or k.shape != (3, 3) or not np.isfinite(k).all():
        raise ValueError("MoGe must supply image-sized depth and finite 3x3 intrinsics")
    if (geometry.metadata or {}).get("intrinsics_normalized", True):
        # MoGe uses normalized half-pixel centres; our integer pixel centres
        # require cx=normalized_cx*width-0.5, not normalized_cx*(width-1).
        k[0] *= w
        k[1] *= h
        k[0, 2] -= 0.5
        k[1, 2] -= 0.5
    if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]) or abs(k[0, 1]) > 1e-8 or abs(k[1, 0]) > 1e-8:
        raise ValueError("unsupported MoGe intrinsics")
    yy, xx = np.indices((h, w))
    rays = np.stack([(xx-k[0, 2])/k[0, 0], (yy-k[1, 2])/k[1, 1], np.ones((h, w))], -1)
    points = rays * depth[..., None] if geometry.points_camera is None else np.array(geometry.points_camera, dtype=np.float64, copy=True)
    if points.shape != (h, w, 3):
        raise ValueError("MoGe point map must be H,W,3")
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(points).all(axis=-1)
    if geometry.valid_mask is not None:
        if geometry.valid_mask.shape != (h, w):
            raise ValueError("geometry valid mask has the wrong shape")
        valid &= geometry.valid_mask.astype(bool)
    if not np.allclose(points[valid], (rays * depth[..., None])[valid], rtol=2e-3, atol=1e-5):
        raise ValueError("point map, depth and intrinsics disagree")
    selected = mask & valid
    if selected.sum() < 4:
        raise ValueError("target has fewer than four valid geometry pixels")
    scale = 1.0
    scale_meta = {"source": "model_metric_prediction" if geometry.scale_is_metric else "model_relative_prediction"}
    if scale_anchor is not None:
        anchor = np.asarray(scale_anchor, dtype=np.float64)
        if anchor.size != 4 or not np.isfinite(anchor).all():
            raise ValueError("scale anchor must be x1 y1 x2 y2 in EXIF-oriented original-image pixels")
        anchor = anchor.reshape(2, 2)
        if np.any(anchor < 0) or np.any(anchor >= np.array(original_size)):
            raise ValueError("scale anchor lies outside the original image")
        pixels = np.rint((anchor + 0.5) * np.array([w, h]) / original_size - 0.5).astype(int)
        pixels = np.clip(pixels, [0, 0], [w-1, h-1])
        if not selected[pixels[:, 1], pixels[:, 0]].all():
            raise ValueError("scale anchor must select valid geometry inside target")
        distance = float(np.linalg.norm(points[pixels[0, 1], pixels[0, 0]] - points[pixels[1, 1], pixels[1, 0]]))
        if distance < 1e-9:
            raise ValueError("scale anchor has zero predicted distance")
        scale = known_distance_m / distance
        scale_meta = {"source": "known_two_point_distance", "anchor_original_xy": anchor.tolist(),
                      "anchor_processed_xy": pixels.tolist(), "known_distance_m": known_distance_m,
                      "predicted_distance_before_scale": distance}
    elif not geometry.scale_is_metric:
        raise ValueError("nonmetric geometry requires a known scale anchor")
    depth *= scale
    points *= scale
    normal = None
    if geometry.normal is not None:
        normal = np.array(geometry.normal, dtype=np.float64, copy=True)
        if normal.shape != (h, w, 3):
            raise ValueError("normal map must be H,W,3")
        length = np.linalg.norm(normal, axis=-1)
        good = selected & np.isfinite(normal).all(axis=-1) & (length > 1e-9)
        normal[~good] = 0
        normal[good] /= length[good, None]
        normal[good & (np.sum(normal * points, axis=-1) > 0)] *= -1
    # Camera-to-world rotation is right-handed and leaves world +Z image-up.
    rotation = np.array([[1., 0, 0], [0, 0, -1.], [0, 1., 0]])
    world = points[selected] @ rotation
    low, high = world.min(axis=0), world.max(axis=0)
    origin = np.array([(low[0]+high[0])/2, (low[1]+high[1])/2, low[2]])
    world -= origin
    translation = rotation @ origin
    camera = Camera("photo", w, h, float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]),
                    rotation, translation, far=max(100., float(depth[selected].max())*2),
                    metadata={"pose_source": "chosen_image_up_frame", "object_pose_estimated": False})
    depth[~selected] = np.inf
    points[~selected] = np.inf
    frame = {"convention": "image_right_X_camera_forward_Y_image_up_Z",
             "object_pose_estimated": False, "ground_plane_estimated": False,
             "world_origin_before_recentring": origin.tolist()}
    dimensions = {"source": "predicted_visible_surface_AABB", "units": "m",
                  "complete_object_dimensions": False, "extent_xyz": (high-low).tolist(),
                  "bounds_world": [world.min(axis=0).tolist(), world.max(axis=0).tolist()]}
    metadata = {"source": "sam3_moge" + geometry.model_version, "image_sha256": hashlib.sha256(Path(image_path).read_bytes()).hexdigest(),
                "original_oriented_size": list(original_size), "processed_size": [w, h],
                "segmentation": target_meta, "parts": part_meta,
                "geometry": {"model": geometry.model_name, "version": geometry.model_version,
                             **(geometry.metadata or {}), "valid_fraction_in_target": float(selected.sum()/mask.sum())},
                "scale": {**scale_meta, "factor": scale}, "frame": frame, "dimensions": dimensions}
    # Write only after inference and all consistency/scale checks succeed.
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out / "rgb.png")
    Image.fromarray(mask.astype(np.uint8)*255).save(out / "mask.png")
    np.save(out / "geometry_valid.npy", valid)
    np.save(out / "depth.npy", depth.astype(np.float32))
    np.save(out / "points_camera.npy", points.astype(np.float32))
    if normal is not None:
        np.save(out / "normal.npy", normal.astype(np.float32))
    for name, part_mask in part_masks.items():
        Image.fromarray(part_mask.astype(np.uint8)*255).save(out / f"part_{name}.png")
    trimesh.points.PointCloud(world, colors=rgb[selected]).export(out / "visible_points.ply")
    (out / "perception.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    bundle = ReferenceBundle(views=[ReferenceView(camera=camera, rgb_path="rgb.png", mask_path="mask.png",
        depth_path="depth.npy", normal_path="normal.npy" if normal is not None else None,
        points_camera_path="points_camera.npy", geometry_valid_path="geometry_valid.npy",
        part_mask_paths={name: f"part_{name}.png" for name in part_masks}, source="monocular",
        metadata={"segmentation_source": "sam3", "geometry_source": "moge" + geometry.model_version})],
        text_spec={"description": prompt}, pointcloud_path="visible_points.ply", metadata=metadata)
    bundle.save(out / "bundle.json")
    return {"bundle": str(out / "bundle.json"), "perception": str(out / "perception.json"),
            "dimensions": dimensions, "scale": metadata["scale"], "valid_fraction_in_target": metadata["geometry"]["valid_fraction_in_target"]}
