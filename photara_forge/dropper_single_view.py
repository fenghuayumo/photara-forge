"""Single-view photo fit for a glass dropper with a blue pear bulb.

The reference for this run is ``C:/Users/WINDOWS/Pictures/view2.jpg``.  The
physical constraints supplied with the photo are fixed for every candidate:

* total dropper length = 250 mm (stem tip to bulb top)
* blue bulb maximum diameter = 35 mm

Reference-mask provenance is deliberately split:

* the blue bulb mask is extracted from the photo's blue pixels (observed
  colour evidence);
* the transparent glass has no reliable colour mask, so its reference is an
  explicitly marked, approximate, manually traced boundary polygon.  It is
  **not** synthetic ground truth and must not be reported as a measured glass
  silhouette.

Only the NumPy software renderer and the repository silhouette/boundary
metrics are used here.  Blender materials and Blender rendering are deferred
to the next iteration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import trimesh
from PIL import Image

from photara_forge.evaluator.boundary_distance import boundary_metrics, mask_boundary
from photara_forge.evaluator.silhouette import mask_metrics
from photara_forge.reference.camera import Camera
from photara_forge.renderer.software import RenderResult, render_scene
from photara_forge.scene.geometry import build_scene_meshes
from photara_forge.scene.graph import PartNode, SceneGraph

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PHOTO = Path(r"C:/Users/WINDOWS/Pictures/view2.jpg")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "dropper_single_view_final"
PROTECTED_OUTPUT_DIR = REPO_ROOT / "outputs" / "lab_reference_models"

TOTAL_LENGTH_M = 0.25
BULB_MAX_DIAMETER_M = 0.035
BULB_MAX_RADIUS_M = BULB_MAX_DIAMETER_M / 2.0
DIMENSION_TOLERANCE_M = 1e-6
DEFAULT_SECTIONS = 96
DEFAULT_CAMERA_DISTANCE_M = 0.8

# OpenCV HSV (H in 0..179).  The blue rubber bulb is H~108, S~130; the cyan
# scale mat is H~96-104 and is rejected by the hue/saturation limits.
BULB_HSV_LOWER = (100, 110, 60)
BULB_HSV_UPPER = (115, 255, 255)
BULB_CLOSE_KERNEL = 7
BULB_MIN_AREA_PX = 500

# ---------------------------------------------------------------------------
# Glass reference polygon
# ---------------------------------------------------------------------------

# This polygon was traced manually and approximately on view2.jpg.  It is an
# explicit visual approximation of the transparent glass outline, guided by
# the visible tube edges; it was not produced by automatic glass segmentation
# and is not synthetic/measured ground truth.  Points are full-image (x, y)
# pixels, ordered clockwise from the top-left of the tube to the tip and back.
MANUAL_GLASS_POLYGON_XY: tuple[tuple[int, int], ...] = (
    (528, 500),
    (570, 500),
    (555, 550),
    (526, 650),
    (496, 750),
    (466, 850),
    (437, 950),
    (407, 1050),
    (378, 1150),
    (348, 1250),
    (333, 1300),
    (318, 1350),
    (305, 1365),
    (292, 1376),
    (283, 1383),
    (278, 1378),
    (284, 1365),
    (291, 1350),
    (305, 1300),
    (319, 1250),
    (333, 1200),
    (347, 1150),
    (361, 1100),
    (375, 1050),
    (389, 1000),
    (403, 950),
    (417, 900),
    (431, 850),
    (444, 800),
    (458, 750),
    (472, 700),
    (486, 650),
    (500, 600),
    (514, 550),
    (521, 525),
)
MANUAL_GLASS_POLYGON_SOURCE = "manual_approximate_visual_trace"
MANUAL_GLASS_POLYGON_IS_SYNTHETIC_GROUND_TRUTH = False
MANUAL_GLASS_POLYGON_NOTE = (
    "Explicit approximate manual boundary polygon traced on view2.jpg. "
    "It is not an automatic glass segmentation and not synthetic ground "
    "truth. Boundary/silhouette metrics for the glass are therefore "
    "approximate against a hand-marked reference."
)

# ---------------------------------------------------------------------------
# Parameter model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DropperParameters:
    """Silhouette-changing parameters; fixed dimensions are derived.

    ``stem_length_m`` is not stored: it is always
    ``TOTAL_LENGTH_M - bulb_height_m`` so the 250 mm total length and the
    35 mm maximum bulb diameter cannot drift during the candidate loop.
    """

    bulb_height_m: float = 0.052
    bulb_neck_radius_m: float = 0.0060
    bulb_neck_fraction: float = 0.18
    bulb_widest_fraction: float = 0.70
    bulb_fullness: float = 1.8
    stem_top_radius_m: float = 0.0045
    stem_tip_outer_radius_m: float = 0.0014
    stem_tip_base_radius_m: float = 0.0032
    stem_tip_taper_length_m: float = 0.025
    stem_lateral_offset_m: float = 0.0
    stem_taper_exponent: float = 1.0
    glass_wall_m: float = 0.0005
    glass_insertion_depth_m: float = 0.0060

    def __post_init__(self) -> None:
        if not (0.0 < self.bulb_height_m < TOTAL_LENGTH_M):
            raise ValueError("bulb_height_m must be between 0 and total length")
        if not (0.0 < self.bulb_neck_radius_m < BULB_MAX_RADIUS_M):
            raise ValueError("bulb_neck_radius_m must be inside the max radius")
        if not (0.0 < self.bulb_neck_fraction < self.bulb_widest_fraction < 1.0):
            raise ValueError("require 0 < neck fraction < widest fraction < 1")
        if self.bulb_fullness <= 0.0:
            raise ValueError("bulb_fullness must be positive")
        if not (
            0.0
            < self.stem_tip_outer_radius_m
            < self.stem_tip_base_radius_m
            < self.stem_top_radius_m
        ):
            raise ValueError(
                "require 0 < tip opening radius < tip base radius < top radius"
            )
        if not (0.0 < self.glass_wall_m < self.stem_tip_outer_radius_m):
            raise ValueError("glass wall must be thinner than the tip opening")
        if not (0.0 < self.stem_tip_taper_length_m < self.stem_length_m):
            raise ValueError("tip taper must be shorter than the exposed stem")
        if not (0.0 < self.glass_insertion_depth_m < self.bulb_height_m):
            raise ValueError("glass insertion must be shorter than the bulb")
        if self.stem_taper_exponent <= 0.0:
            raise ValueError("stem_taper_exponent must be positive")
        if abs(self.stem_lateral_offset_m) > 0.002:
            raise ValueError("stem lateral offset must stay within 2 mm")

    @property
    def stem_length_m(self) -> float:
        """Exposed glass length from open tip to the bulb neck."""

        return TOTAL_LENGTH_M - self.bulb_height_m

    @property
    def glass_length_m(self) -> float:
        """Physical glass length including the part inserted into the bulb."""

        return self.stem_length_m + self.glass_insertion_depth_m

    def to_dict(self) -> dict[str, Any]:
        return {
            "bulb_height_m": float(self.bulb_height_m),
            "bulb_neck_radius_m": float(self.bulb_neck_radius_m),
            "bulb_neck_fraction": float(self.bulb_neck_fraction),
            "bulb_widest_fraction": float(self.bulb_widest_fraction),
            "bulb_fullness": float(self.bulb_fullness),
            "stem_top_radius_m": float(self.stem_top_radius_m),
            "stem_tip_outer_radius_m": float(self.stem_tip_outer_radius_m),
            "stem_tip_base_radius_m": float(self.stem_tip_base_radius_m),
            "stem_tip_taper_length_m": float(self.stem_tip_taper_length_m),
            "stem_lateral_offset_m": float(self.stem_lateral_offset_m),
            "stem_taper_exponent": float(self.stem_taper_exponent),
            "glass_wall_m": float(self.glass_wall_m),
            "glass_insertion_depth_m": float(self.glass_insertion_depth_m),
            "stem_length_m": float(self.stem_length_m),
            "glass_length_m": float(self.glass_length_m),
            "total_length_m": float(TOTAL_LENGTH_M),
            "bulb_max_diameter_m": float(BULB_MAX_DIAMETER_M),
            "tip_outer_diameter_m": float(2.0 * self.stem_tip_outer_radius_m),
            "tip_bore_diameter_m": float(
                2.0 * (self.stem_tip_outer_radius_m - self.glass_wall_m)
            ),
        }


# Small deterministic coordinate-descent grid.  Every value is a shape choice
# only; fixed dimensions are re-imposed by DropperParameters/measurement.
CANDIDATE_GRID: dict[str, tuple[float, ...]] = {
    "stem_lateral_offset_m": (0.0005, 0.0010, 0.0015),
    "bulb_height_m": (0.048, 0.052, 0.056),
    "bulb_neck_fraction": (0.12, 0.18, 0.24),
    "bulb_widest_fraction": (0.64, 0.70, 0.76),
    "bulb_fullness": (1.2, 1.8, 2.4),
    "stem_top_radius_m": (0.0040, 0.0045, 0.0050),
    "stem_tip_outer_radius_m": (0.0012, 0.0014, 0.0016),
    "stem_tip_taper_length_m": (0.020, 0.025, 0.030),
    "stem_taper_exponent": (0.8, 1.0, 1.2),
}


# ---------------------------------------------------------------------------
# Reference masks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservedMasks:
    bulb: np.ndarray
    glass_manual: np.ndarray
    combined: np.ndarray
    polygon_xy: np.ndarray
    bulb_area_px: int
    bulb_bbox_xywh: tuple[int, int, int, int]

    def provenance(self) -> dict[str, Any]:
        return {
            "blue_bulb": {
                "source": "photo_hsv_threshold",
                "is_observed_colour_evidence": True,
                "hsv_lower": list(BULB_HSV_LOWER),
                "hsv_upper": list(BULB_HSV_UPPER),
                "close_kernel_px": BULB_CLOSE_KERNEL,
                "min_component_area_px": BULB_MIN_AREA_PX,
                "area_px": int(self.bulb_area_px),
                "bbox_xywh": [int(v) for v in self.bulb_bbox_xywh],
            },
            "glass": {
                "source": MANUAL_GLASS_POLYGON_SOURCE,
                "is_synthetic_ground_truth": (
                    MANUAL_GLASS_POLYGON_IS_SYNTHETIC_GROUND_TRUTH
                ),
                "note": MANUAL_GLASS_POLYGON_NOTE,
                "polygon_xy": [[int(x), int(y)] for x, y in self.polygon_xy],
                "area_px": int(self.glass_manual.sum()),
            },
            "combined": {
                "source": "blue bulb colour mask OR approximate manual glass polygon",
                "area_px": int(self.combined.sum()),
            },
        }


def _largest_component(mask: np.ndarray) -> tuple[np.ndarray, cv2.typing.Rect]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        raise ValueError("no foreground component found")
    areas = stats[1:, cv2.CC_STAT_AREA]
    index = 1 + int(np.argmax(areas))
    if int(areas[index - 1]) < BULB_MIN_AREA_PX:
        raise ValueError("largest foreground component is too small")
    return labels == index, stats[index]


def extract_blue_bulb_mask(image_rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Extract the observed blue rubber bulb as a filled mask.

    The cyan scale mat is deliberately excluded by hue/saturation bounds, and
    the largest blue component is selected.  Holes from specular highlights
    are filled from the external contour so the mask describes the bulb
    silhouette rather than only saturated pixels.
    """

    image_rgb = np.asarray(image_rgb)
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must be HxWx3")
    hsv = cv2.cvtColor(image_rgb.astype(np.uint8), cv2.COLOR_RGB2HSV)
    raw = cv2.inRange(
        hsv, np.array(BULB_HSV_LOWER, np.uint8), np.array(BULB_HSV_UPPER, np.uint8)
    )
    closed = cv2.morphologyEx(
        raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BULB_CLOSE_KERNEL,) * 2)
    )
    component, stats = _largest_component(closed)
    component_u8 = component.astype(np.uint8)
    contours, _ = cv2.findContours(
        component_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise ValueError("blue bulb contour could not be extracted")
    contour = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(component_u8)
    cv2.drawContours(filled, [contour], -1, 1, thickness=cv2.FILLED)
    bbox = (
        int(stats[cv2.CC_STAT_LEFT]),
        int(stats[cv2.CC_STAT_TOP]),
        int(stats[cv2.CC_STAT_WIDTH]),
        int(stats[cv2.CC_STAT_HEIGHT]),
    )
    return filled.astype(bool), bbox


def build_manual_glass_mask(shape: tuple[int, int]) -> np.ndarray:
    """Rasterize the explicitly approximate manual glass boundary polygon."""

    height, width = int(shape[0]), int(shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("image shape must be positive")
    polygon = np.asarray(MANUAL_GLASS_POLYGON_XY, dtype=np.int32)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
        raise ValueError("manual glass polygon is invalid")
    if (
        polygon[:, 0].min() < 0
        or polygon[:, 1].min() < 0
        or polygon[:, 0].max() >= width
        or polygon[:, 1].max() >= height
    ):
        raise ValueError("manual glass polygon falls outside the photo")
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 1)
    if not mask.any():
        raise ValueError("manual glass polygon produced an empty mask")
    return mask.astype(bool)


def build_observed_masks(image_rgb: np.ndarray) -> ObservedMasks:
    bulb, bbox = extract_blue_bulb_mask(image_rgb)
    glass = build_manual_glass_mask(bulb.shape)
    combined = bulb | glass
    return ObservedMasks(
        bulb=bulb,
        glass_manual=glass,
        combined=combined,
        polygon_xy=np.asarray(MANUAL_GLASS_POLYGON_XY, dtype=np.int32),
        bulb_area_px=int(bulb.sum()),
        bulb_bbox_xywh=bbox,
    )


# ---------------------------------------------------------------------------
# Fixed approximate camera fit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraFit:
    camera: Camera
    info: dict[str, Any]


def fit_approx_camera(
    observed_mask: np.ndarray,
    *,
    total_length_m: float = TOTAL_LENGTH_M,
    distance_m: float = DEFAULT_CAMERA_DISTANCE_M,
    name: str = "view2_approx",
) -> CameraFit:
    """Freeze a pinhole camera fitted to the observed silhouette.

    The in-image major axis and its extreme points are measured once from the
    observed mask.  The model's long axis is world +Z; camera roll aligns it
    with that measured axis, focal length maps 250 mm to the measured axial
    extent, and the camera target maps the model axis midpoint to the observed
    endpoint midpoint.  The camera is frozen before any candidate is scored.
    """

    observed_mask = np.asarray(observed_mask, dtype=bool)
    if observed_mask.ndim != 2:
        raise ValueError("observed_mask must be 2D")
    ys, xs = np.nonzero(observed_mask)
    if len(xs) < 20:
        raise ValueError("observed_mask has too few pixels")
    if total_length_m <= 0.0 or distance_m <= 0.0:
        raise ValueError("total_length_m and distance_m must be positive")

    centroid = np.array([xs.mean(), ys.mean()], dtype=np.float64)
    centered = np.stack([xs - centroid[0], ys - centroid[1]], axis=1)
    covariance = centered.T @ centered / float(len(xs))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    axis = eigenvectors[:, -1]
    if axis[1] > 0.0 or (abs(axis[1]) < 1e-12 and axis[0] < 0.0):
        axis = -axis
    projection = centered @ axis
    tip_index = int(np.argmin(projection))
    bulb_index = int(np.argmax(projection))
    tip_xy = np.array([xs[tip_index], ys[tip_index]], dtype=np.float64)
    bulb_xy = np.array([xs[bulb_index], ys[bulb_index]], dtype=np.float64)
    axis_extent_px = float(projection.max() - projection.min())
    if axis_extent_px <= 1.0:
        raise ValueError("observed mask has no usable major axis")
    direction = (bulb_xy - tip_xy) / np.linalg.norm(bulb_xy - tip_xy)
    midpoint = 0.5 * (tip_xy + bulb_xy)

    height, width = observed_mask.shape
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    focal = axis_extent_px * distance_m / total_length_m
    roll = math.atan2(-float(direction[0]), -float(direction[1]))

    x_cam = np.array([math.cos(roll), 0.0, -math.sin(roll)], dtype=np.float64)
    y_cam = np.array([-math.sin(roll), 0.0, -math.cos(roll)], dtype=np.float64)
    z_cam = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    rotation = np.vstack([x_cam, y_cam, z_cam])
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-9):
        raise ValueError("fitted camera rotation is not right-handed")

    model_midpoint = np.array([0.0, 0.0, total_length_m / 2.0], dtype=np.float64)
    alpha = (midpoint[0] - cx) * distance_m / focal
    beta = (midpoint[1] - cy) * distance_m / focal
    target = model_midpoint - alpha * x_cam - beta * y_cam
    position = target - distance_m * z_cam
    translation = -rotation @ position

    camera = Camera(
        name=name,
        width=width,
        height=height,
        fx=float(focal),
        fy=float(focal),
        cx=float(cx),
        cy=float(cy),
        rotation=rotation,
        translation=translation,
        metadata={
            "fit": "observed_mask_pca_axis_and_known_total_length",
            "camera_distance_m": float(distance_m),
            "scale_px_per_m": float(axis_extent_px / total_length_m),
            "reference_total_length_m": float(total_length_m),
        },
    )

    projected_uv, _, valid = camera.project(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, total_length_m]])
    )
    if not bool(valid.all()):
        raise ValueError("model endpoints fall outside the fitted camera")
    residual_px = float(
        max(np.linalg.norm(projected_uv[0] - tip_xy), np.linalg.norm(projected_uv[1] - bulb_xy))
    )
    info = {
        "camera_name": camera.name,
        "image_width": int(width),
        "image_height": int(height),
        "principal_point_xy": [float(cx), float(cy)],
        "focal_length_px": float(focal),
        "camera_distance_m": float(distance_m),
        "scale_px_per_m": float(axis_extent_px / total_length_m),
        "roll_rad": float(roll),
        "roll_deg": float(math.degrees(roll)),
        "observed_axis_direction_tip_to_bulb": direction.tolist(),
        "observed_axis_extent_px": float(axis_extent_px),
        "observed_tip_xy": tip_xy.tolist(),
        "observed_bulb_xy": bulb_xy.tolist(),
        "observed_midpoint_xy": midpoint.tolist(),
        "projected_model_tip_xy": projected_uv[0].tolist(),
        "projected_model_bulb_xy": projected_uv[1].tolist(),
        "projection_residual_px": residual_px,
        "note": (
            "One fixed camera for every candidate. Scale uses the observed "
            "axial extent and the fixed 250 mm total length; the 35 mm bulb "
            "diameter is a hard model dimension, not a camera-fit variable."
        ),
    }
    return CameraFit(camera=camera, info=info)


# ---------------------------------------------------------------------------
# Mesh profiles and scene
# ---------------------------------------------------------------------------


def _stem_outer_radius(parameters: DropperParameters, z: float) -> float:
    """Outer radius of the open-bore glass at height ``z`` from the tip."""

    tip_radius = parameters.stem_tip_outer_radius_m
    base_radius = parameters.stem_tip_base_radius_m
    top_radius = parameters.stem_top_radius_m
    tip_length = parameters.stem_tip_taper_length_m
    glass_length = parameters.glass_length_m
    if z <= tip_length:
        local = max(0.0, z / tip_length)
        return tip_radius + (base_radius - tip_radius) * local**0.75
    local = (z - tip_length) / (glass_length - tip_length)
    return base_radius + (top_radius - base_radius) * local**parameters.stem_taper_exponent


def _stem_profile(parameters: DropperParameters) -> np.ndarray:
    """Closed rz polygon for a glass tube open at both ends.

    The profile contains no axis vertices: the bottom and top edges are
    annuli between the outer and inner radii.  The polygon is explicitly
    closed by repeating its first point at the end, producing a watertight
    genus-one pipe when revolved.
    """

    glass_length = parameters.glass_length_m
    tip_length = parameters.stem_tip_taper_length_m
    wall = parameters.glass_wall_m

    z_values: list[float] = []
    tip_steps = 10
    for index in range(1, tip_steps + 1):
        z_values.append(tip_length * index / tip_steps)
    main_steps = 16
    for index in range(1, main_steps + 1):
        z_values.append(tip_length + (glass_length - tip_length) * index / main_steps)
    z_values = [0.0] + z_values

    outer_points = [
        (_stem_outer_radius(parameters, z), z) for z in z_values
    ]
    inner_points = [
        (max(radius - wall, 1e-5), z) for radius, z in outer_points
    ]

    profile: list[tuple[float, float]] = [
        inner_points[0],
        outer_points[0],
    ]
    profile.extend(outer_points[1:])
    profile.append(inner_points[-1])
    profile.extend(reversed(inner_points[1:-1]))
    # Explicitly close the polygon last -> first for trimesh.revolve.
    profile.append(profile[0])
    return np.asarray(profile, dtype=np.float64)


def _bulb_profile(parameters: DropperParameters) -> np.ndarray:
    height = parameters.bulb_height_m
    neck_radius = parameters.bulb_neck_radius_m
    neck_fraction = parameters.bulb_neck_fraction
    widest_fraction = parameters.bulb_widest_fraction
    fullness = parameters.bulb_fullness

    profile: list[tuple[float, float]] = [(0.0, 0.0)]
    collar_steps = 3
    for index in range(1, collar_steps + 1):
        profile.append((neck_radius, height * neck_fraction * index / collar_steps))

    expand_steps = 10
    for index in range(1, expand_steps + 1):
        local = index / expand_steps
        fraction = neck_fraction + (widest_fraction - neck_fraction) * local
        radius = neck_radius + (BULB_MAX_RADIUS_M - neck_radius) * (
            math.sin(0.5 * math.pi * local) ** fullness
        )
        profile.append((radius, height * fraction))

    top_steps = 10
    for index in range(1, top_steps + 1):
        local = index / top_steps
        fraction = widest_fraction + (1.0 - widest_fraction) * local
        radius = BULB_MAX_RADIUS_M * math.sqrt(max(0.0, 1.0 - local * local))
        profile.append((radius, height * fraction))
    profile[-1] = (0.0, height)
    return np.asarray(profile, dtype=np.float64)


def build_dropper_scene(
    parameters: DropperParameters,
    *,
    sections: int = DEFAULT_SECTIONS,
    scene_id: str = "dropper_single_view",
) -> SceneGraph:
    """Build a two-part SceneGraph with lathe glass and lathe blue bulb."""

    if int(sections) < 8:
        raise ValueError("sections must be >= 8")
    stem_profile = _stem_profile(parameters)
    bulb_profile = _bulb_profile(parameters)

    glass = PartNode(
        id="glass_tube",
        semantic_type="lathe",
        parameters={
            "profile": stem_profile.tolist(),
            "sections": int(sections),
            "length_m": float(parameters.glass_length_m),
            "exposed_length_m": float(parameters.stem_length_m),
            "insertion_depth_m": float(parameters.glass_insertion_depth_m),
            "outer_top_radius_m": float(parameters.stem_top_radius_m),
            "tip_outer_radius_m": float(parameters.stem_tip_outer_radius_m),
            "tip_bore_radius_m": float(
                parameters.stem_tip_outer_radius_m - parameters.glass_wall_m
            ),
            "wall_thickness_m": float(parameters.glass_wall_m),
            "open_bore_both_ends": True,
        },
        transform={
            "position": [float(parameters.stem_lateral_offset_m), 0.0, 0.0],
            "rotation_euler_deg": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
        },
        constraints=[
            "annular hollow glass open at both ends",
            "no axis vertices; closed rz polygon for the lathe",
            "tapered polished annular tip with a through bore",
            "stem + bulb total length fixed at 0.250 m",
            "glass top inserted into the blue bulb neck without protrusion",
        ],
        evidence=[
            "approximate manual glass boundary polygon from view2.jpg",
            "fitted single approximate camera",
        ],
        description=(
            "Open-bore tapered glass tube with an annular polished tip, "
            "inserted into the blue bulb neck."
        ),
    )
    bulb = PartNode(
        id="blue_bulb",
        semantic_type="lathe",
        parameters={
            "profile": bulb_profile.tolist(),
            "sections": int(sections),
            "height_m": float(parameters.bulb_height_m),
            "max_diameter_m": float(BULB_MAX_DIAMETER_M),
            "neck_radius_m": float(parameters.bulb_neck_radius_m),
        },
        transform={
            "position": [0.0, 0.0, float(parameters.stem_length_m)],
            "rotation_euler_deg": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
        },
        constraints=["blue pear bulb maximum diameter fixed at 0.035 m"],
        evidence=["blue colour mask extracted from view2.jpg"],
        description="Solid pear-shaped blue rubber dropper bulb and collar.",
    )
    return SceneGraph(
        scene_id=scene_id,
        parts={"glass_tube": glass, "blue_bulb": bulb},
        metadata={
            "source": "single_view_photo",
            "dimension_constraints": {
                "total_length_m": float(TOTAL_LENGTH_M),
                "bulb_max_diameter_m": float(BULB_MAX_DIAMETER_M),
                "tolerance_m": float(DIMENSION_TOLERANCE_M),
            },
            "parameters": parameters.to_dict(),
            "glass_boundary_source": MANUAL_GLASS_POLYGON_SOURCE,
            "glass_boundary_is_synthetic_ground_truth": (
                MANUAL_GLASS_POLYGON_IS_SYNTHETIC_GROUND_TRUTH
            ),
            "blender": "deferred",
        },
    )


def measure_dropper_dimensions(scene: SceneGraph) -> dict[str, Any]:
    """Measure dimensions, through-bore and neck attachment from the meshes.

    No analytic/profile shortcut is used for the hard checks: every value
    below comes from the evaluated triangle meshes.  Stage, marks and
    annotations are not part of this scene and are never included.
    """

    meshes = build_scene_meshes(scene)
    if set(meshes) != {"glass_tube", "blue_bulb"}:
        raise ValueError("dropper scene must contain exactly glass_tube and blue_bulb")
    glass_mesh = meshes["glass_tube"]
    bulb_mesh = meshes["blue_bulb"]
    combined = trimesh.util.concatenate([glass_mesh, bulb_mesh])
    total_length = float(combined.bounds[1, 2] - combined.bounds[0, 2])
    bulb_diameter = 2.0 * float(
        np.linalg.norm(np.asarray(bulb_mesh.vertices)[:, :2], axis=1).max()
    )

    glass_vertices = np.asarray(glass_mesh.vertices, dtype=np.float64)
    glass_transform = np.asarray(
        scene.part("glass_tube").transform["position"], dtype=np.float64
    )
    glass_axis_xy = glass_transform[:2]
    local_xy = glass_vertices[:, :2] - glass_axis_xy
    radial = np.linalg.norm(local_xy, axis=1)
    z_min = float(glass_mesh.bounds[0, 2])
    z_max = float(glass_mesh.bounds[1, 2])
    at_tip = np.isclose(glass_vertices[:, 2], z_min, atol=1e-7)
    at_top = np.isclose(glass_vertices[:, 2], z_max, atol=1e-7)
    tip_outer_radius = float(radial[at_tip].max())
    tip_bore_radius = float(radial[at_tip].min())
    top_outer_radius = float(radial[at_top].max())
    top_bore_radius = float(radial[at_top].min())
    axis_vertex_count = int(np.count_nonzero(radial < 1e-7))
    euler_number = int(glass_mesh.euler_number)
    ray_origin = np.array(
        [[glass_axis_xy[0], glass_axis_xy[1], z_min - 0.01]], dtype=np.float64
    )
    ray_direction = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
    ray_locations, _, _ = glass_mesh.ray.intersects_location(
        ray_origin, ray_direction, multiple_hits=True
    )
    bore_ray_hits = int(len(ray_locations))
    open_bore = bool(
        tip_bore_radius > 1e-6
        and top_bore_radius > 1e-6
        and axis_vertex_count == 0
        and euler_number == 0
        and bore_ray_hits == 0
    )

    bulb_vertices = np.asarray(bulb_mesh.vertices, dtype=np.float64)
    bulb_bottom_z = float(bulb_mesh.bounds[0, 2])
    inserted_mask = glass_vertices[:, 2] > bulb_bottom_z + 1e-7
    inserted_vertices = glass_vertices[inserted_mask]
    insertion_depth = float(z_max - bulb_bottom_z)
    parameters = scene.metadata.get("parameters", {})
    collar_height = float(
        parameters.get("bulb_neck_fraction", 0.0)
        * parameters.get("bulb_height_m", 0.0)
    )
    slab = bulb_vertices[
        (bulb_vertices[:, 2] >= bulb_bottom_z - 1e-7)
        & (
            bulb_vertices[:, 2]
            <= bulb_bottom_z + max(insertion_depth, collar_height) + 1e-7
        )
    ]
    bulb_neck_outer_radius = (
        float(np.linalg.norm(slab[:, :2], axis=1).max()) if len(slab) else 0.0
    )
    if len(inserted_vertices):
        inserted_radial = np.linalg.norm(inserted_vertices[:, :2], axis=1)
        max_inserted_radial = float(inserted_radial.max())
        inside = np.asarray(bulb_mesh.contains(inserted_vertices), dtype=bool)
        inside_count = int(inside.sum())
        inside_fraction = float(inside_count / len(inserted_vertices))
    else:
        max_inserted_radial = 0.0
        inside_count = 0
        inside_fraction = 0.0
    clearance_min_m = 0.0002
    radial_clearance = float(bulb_neck_outer_radius - max_inserted_radial)
    insertion_within_collar = bool(
        collar_height > 0.0 and 0.0 < insertion_depth <= collar_height + 1e-9
    )
    attachment_ok = bool(
        insertion_depth > 0.0
        and insertion_within_collar
        and radial_clearance >= clearance_min_m
        and inside_fraction >= 0.999
    )
    lateral_offset = float(glass_transform[0])
    offset_contained = bool(
        abs(lateral_offset) <= 1e-12
        or (
            attachment_ok
            and inside_fraction >= 0.999
            and radial_clearance >= clearance_min_m
        )
    )

    return {
        "total_length_m": total_length,
        "bulb_max_diameter_m": bulb_diameter,
        "tip_outer_diameter_m": 2.0 * tip_outer_radius,
        "tip_bore_diameter_m": 2.0 * tip_bore_radius,
        "tip_wall_m": tip_outer_radius - tip_bore_radius,
        "top_outer_diameter_m": 2.0 * top_outer_radius,
        "top_bore_diameter_m": 2.0 * top_bore_radius,
        "glass_min_radial_m": float(radial.min()),
        "glass_axis_vertex_count": axis_vertex_count,
        "glass_euler_number": euler_number,
        "glass_bore_ray_hits": bore_ray_hits,
        "glass_open_both_ends": open_bore,
        "glass_hollow_profile": open_bore,
        "glass_wall_measured_m": float(tip_outer_radius - tip_bore_radius),
        "glass_watertight": bool(glass_mesh.is_watertight),
        "bulb_watertight": bool(bulb_mesh.is_watertight),
        "glass_vertices": int(len(glass_vertices)),
        "bulb_vertices": int(len(bulb_vertices)),
        "glass_faces": int(len(glass_mesh.faces)),
        "bulb_faces": int(len(bulb_mesh.faces)),
        "attachment": {
            "glass_top_z_m": z_max,
            "bulb_bottom_z_m": bulb_bottom_z,
            "insertion_depth_m": insertion_depth,
            "bulb_collar_height_m": collar_height,
            "bulb_neck_outer_radius_m": bulb_neck_outer_radius,
            "max_inserted_glass_radial_m": max_inserted_radial,
            "radial_clearance_m": radial_clearance,
            "required_radial_clearance_m": clearance_min_m,
            "inserted_glass_vertices": int(len(inserted_vertices)),
            "inserted_vertices_inside_bulb": inside_count,
            "inserted_inside_fraction": inside_fraction,
            "insertion_within_collar": insertion_within_collar,
            "lateral_offset_m": lateral_offset,
            "lateral_offset_contained": offset_contained,
            "attachment_ok": attachment_ok,
        },
        "within_fixed_dimensions": bool(
            abs(total_length - TOTAL_LENGTH_M) <= DIMENSION_TOLERANCE_M
            and abs(bulb_diameter - BULB_MAX_DIAMETER_M) <= DIMENSION_TOLERANCE_M
            and open_bore
        ),
        "attachment_ok": attachment_ok,
        "within_fixed_constraints": bool(
            abs(total_length - TOTAL_LENGTH_M) <= DIMENSION_TOLERANCE_M
            and abs(bulb_diameter - BULB_MAX_DIAMETER_M) <= DIMENSION_TOLERANCE_M
            and open_bore
            and attachment_ok
        ),
    }


# ---------------------------------------------------------------------------
# Rendering and metrics
# ---------------------------------------------------------------------------


def evaluate_masks(observed: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    observed = np.asarray(observed, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    metrics = mask_metrics(observed, predicted)
    boundary = boundary_metrics(observed, predicted)
    return {
        "iou": metrics["iou"],
        "silhouette": metrics,
        "boundary": boundary.to_dict() if boundary is not None else None,
    }


def axial_width_profile_metrics(
    observed: np.ndarray,
    predicted: np.ndarray,
    camera_fit_info: Mapping[str, Any],
    *,
    bins: int = 32,
) -> dict[str, Any]:
    """Compare silhouette width along the fitted object axis bin by bin.

    Width is measured perpendicular to the observed tip -> bulb axis.  This
    catches long, thin-object errors that an area IoU can hide: for example a
    correct total length with a locally over-wide tube or a closed rod tip.
    """

    observed = np.asarray(observed, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    if observed.shape != predicted.shape:
        raise ValueError("observed and predicted masks must have the same shape")
    if bins < 4:
        raise ValueError("bins must be >= 4")
    tip = np.asarray(camera_fit_info["observed_tip_xy"], dtype=np.float64)
    bulb = np.asarray(camera_fit_info["observed_bulb_xy"], dtype=np.float64)
    axis_vector = bulb - tip
    axis_length = float(np.linalg.norm(axis_vector))
    if axis_length <= 0.0:
        raise ValueError("observed axis has zero length")
    direction = axis_vector / axis_length
    perpendicular = np.array([-direction[1], direction[0]], dtype=np.float64)

    def width_profile(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return np.zeros(bins), np.zeros(bins, dtype=np.int64)
        relative = np.stack([xs - tip[0], ys - tip[1]], axis=1)
        axial = relative @ direction
        lateral = relative @ perpendicular
        scaled = np.clip(axial / axis_length, 0.0, 1.0)
        index = np.minimum((scaled * bins).astype(np.int64), bins - 1)
        minimum = np.full(bins, np.inf)
        maximum = np.full(bins, -np.inf)
        counts = np.zeros(bins, dtype=np.int64)
        np.minimum.at(minimum, index, lateral)
        np.maximum.at(maximum, index, lateral)
        np.add.at(counts, index, 1)
        widths = np.zeros(bins)
        populated = counts > 0
        widths[populated] = maximum[populated] - minimum[populated] + 1.0
        return widths, counts

    observed_widths, observed_counts = width_profile(observed)
    predicted_widths, predicted_counts = width_profile(predicted)
    compared = (observed_counts > 0) | (predicted_counts > 0)
    if not compared.any():
        raise ValueError("no populated width-profile bins")
    errors = predicted_widths[compared] - observed_widths[compared]
    absolute = np.abs(errors)
    scale = float(camera_fit_info["scale_px_per_m"])
    bin_edges = np.linspace(0.0, axis_length, bins + 1)
    profile = [
        {
            "bin": int(index),
            "axial_start_px": float(bin_edges[index]),
            "axial_end_px": float(bin_edges[index + 1]),
            "observed_width_px": float(observed_widths[index]),
            "predicted_width_px": float(predicted_widths[index]),
            "signed_error_px": float(predicted_widths[index] - observed_widths[index]),
        }
        for index in range(bins)
    ]
    return {
        "bins": int(bins),
        "axis_length_px": axis_length,
        "scale_px_per_m": scale,
        "compared_bins": int(compared.sum()),
        "mean_abs_error_px": float(absolute.mean()),
        "median_abs_error_px": float(np.median(absolute)),
        "p95_abs_error_px": float(np.percentile(absolute, 95)),
        "max_abs_error_px": float(absolute.max()),
        "rmse_px": float(np.sqrt(np.mean(errors**2))),
        "signed_mean_pred_minus_obs_px": float(errors.mean()),
        "mean_abs_error_mm": float(absolute.mean() / scale * 1000.0),
        "p95_abs_error_mm": float(np.percentile(absolute, 95) / scale * 1000.0),
        "profile": profile,
    }


@dataclass
class CandidateEvaluation:
    parameters: DropperParameters
    scene: SceneGraph
    meshes: dict[str, trimesh.Trimesh]
    render: RenderResult
    dimensions: dict[str, Any]
    metrics: dict[str, Any]

    def metrics_payload(self) -> dict[str, Any]:
        return {
            "parameters": self.parameters.to_dict(),
            "dimensions": self.dimensions,
            "combined": self.metrics["combined"],
            "axial_width_profile": self.metrics["axial_width_profile"],
            "blue_bulb_part": self.metrics["blue_bulb_part"],
            "glass_part": self.metrics["glass_part"],
        }


def _fit_info(camera_or_fit: Camera | CameraFit) -> Mapping[str, Any] | None:
    if isinstance(camera_or_fit, CameraFit):
        return camera_or_fit.info
    return None


def evaluate_parameters(
    parameters: DropperParameters,
    camera_or_fit: Camera | CameraFit,
    observed: ObservedMasks,
    *,
    sections: int = DEFAULT_SECTIONS,
) -> CandidateEvaluation:
    camera = (
        camera_or_fit.camera if isinstance(camera_or_fit, CameraFit) else camera_or_fit
    )
    fit_info = _fit_info(camera_or_fit)
    scene = build_dropper_scene(parameters, sections=sections)
    dimensions = measure_dropper_dimensions(scene)
    meshes = build_scene_meshes(scene)
    render = render_scene(scene, camera, meshes=meshes)
    metrics = {
        "combined": evaluate_masks(observed.combined, render.mask),
        "axial_width_profile": (
            axial_width_profile_metrics(observed.combined, render.mask, fit_info)
            if fit_info is not None
            else None
        ),
        "blue_bulb_part": evaluate_masks(
            observed.bulb, render.part_mask("blue_bulb")
        ),
        "glass_part": evaluate_masks(
            observed.glass_manual, render.part_mask("glass_tube")
        ),
    }
    return CandidateEvaluation(
        parameters=parameters,
        scene=scene,
        meshes=meshes,
        render=render,
        dimensions=dimensions,
        metrics=metrics,
    )


def _candidate_decision(
    candidate: CandidateEvaluation, best: CandidateEvaluation
) -> tuple[bool, str]:
    """IoU improvement with no mean-boundary regression and hard checks."""

    if not candidate.dimensions["within_fixed_constraints"]:
        return False, "rejected_hard_dimension_or_attachment_constraint"
    candidate_iou = candidate.metrics["combined"]["iou"]
    best_iou = best.metrics["combined"]["iou"]
    if candidate_iou is None or best_iou is None:
        return False, "rejected_missing_iou"
    if float(candidate_iou) <= float(best_iou) + 1e-6:
        return False, "rejected_no_iou_improvement"
    candidate_boundary = candidate.metrics["combined"]["boundary"]
    best_boundary = best.metrics["combined"]["boundary"]
    if candidate_boundary is None or best_boundary is None:
        return False, "rejected_missing_boundary"
    if float(candidate_boundary["chamfer_mean"]) > float(
        best_boundary["chamfer_mean"]
    ) + 1e-6:
        return False, "rejected_mean_boundary_regression"
    return True, "improved_iou_without_mean_boundary_regression"


def _history_entry(
    index: int,
    stage: str,
    evaluation: CandidateEvaluation,
    *,
    accepted: bool,
    reason: str,
) -> dict[str, Any]:
    boundary = evaluation.metrics["combined"]["boundary"]
    width = evaluation.metrics["axial_width_profile"]
    return {
        "index": int(index),
        "stage": stage,
        "accepted": bool(accepted),
        "reason": reason,
        "parameters": evaluation.parameters.to_dict(),
        "dimensions": evaluation.dimensions,
        "hard_constraints_ok": bool(
            evaluation.dimensions["within_fixed_constraints"]
        ),
        "attachment_ok": bool(evaluation.dimensions["attachment_ok"]),
        "combined_iou": evaluation.metrics["combined"]["iou"],
        "glass_part_iou": evaluation.metrics["glass_part"]["iou"],
        "blue_bulb_part_iou": evaluation.metrics["blue_bulb_part"]["iou"],
        "combined_boundary_chamfer_mean_px": (
            None if boundary is None else float(boundary["chamfer_mean"])
        ),
        "combined_boundary_p95_px": (
            None if boundary is None else float(boundary["p95"])
        ),
        "axial_width_mean_abs_error_px": (
            None if width is None else float(width["mean_abs_error_px"])
        ),
        "axial_width_mean_abs_error_mm": (
            None if width is None else float(width["mean_abs_error_mm"])
        ),
        "axial_width_p95_abs_error_px": (
            None if width is None else float(width["p95_abs_error_px"])
        ),
        "axial_width_max_abs_error_px": (
            None if width is None else float(width["max_abs_error_px"])
        ),
        "combined_prediction_area_px": int(evaluation.render.mask.sum()),
    }


def search_candidates(
    initial: DropperParameters,
    camera_or_fit: Camera | CameraFit,
    observed: ObservedMasks,
    *,
    grid: Mapping[str, Sequence[float]] | None = None,
    sections: int = DEFAULT_SECTIONS,
) -> tuple[CandidateEvaluation, list[dict[str, Any]]]:
    """Coordinate descent requiring IoU gains without boundary or hard-check loss.

    A candidate is accepted only when it improves combined-mask IoU, does not
    regress mean boundary chamfer, and passes the hard 250 mm / 35 mm,
    through-bore and neck-attachment constraints.  Every candidate is
    re-measured from its meshes; nothing is clamped or relaxed to chase IoU.
    """

    grid = CANDIDATE_GRID if grid is None else grid
    best = evaluate_parameters(
        initial, camera_or_fit, observed, sections=sections
    )
    history = [
        _history_entry(0, "initial", best, accepted=True, reason="baseline")
    ]
    if not best.dimensions["within_fixed_constraints"]:
        raise ValueError(
            "initial parameters violate a hard dimension, bore or attachment "
            f"constraint: {best.dimensions}"
        )

    for name, values in grid.items():
        if not hasattr(best.parameters, name):
            raise KeyError(f"unknown candidate parameter: {name}")
        for value in values:
            current_value = float(getattr(best.parameters, name))
            if abs(float(value) - current_value) <= 1e-12:
                continue
            candidate_parameters = replace(best.parameters, **{name: float(value)})
            candidate = evaluate_parameters(
                candidate_parameters, camera_or_fit, observed, sections=sections
            )
            accepted, reason = _candidate_decision(candidate, best)
            history.append(
                _history_entry(
                    len(history),
                    f"candidate:{name}",
                    candidate,
                    accepted=accepted,
                    reason=reason,
                )
            )
            if accepted:
                best = candidate
    return best, history


# ---------------------------------------------------------------------------
# Artifact writing
# ---------------------------------------------------------------------------


def _ensure_output_directory(path: Path) -> Path:
    resolved = path.resolve()
    protected = PROTECTED_OUTPUT_DIR.resolve()
    if resolved == protected or protected in resolved.parents:
        raise ValueError(
            f"refusing to write into protected prior outputs: {resolved}"
        )
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _write_json(path: Path, payload: Any) -> None:
    def default(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
        raise TypeError(f"not JSON serializable: {type(value)!r}")

    path.write_text(
        json.dumps(payload, indent=2, default=default, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def _write_mask(path: Path, mask: np.ndarray) -> None:
    ok = cv2.imwrite(str(path), np.asarray(mask, dtype=np.uint8) * 255)
    if not ok:
        raise OSError(f"could not write mask: {path}")


def write_overlay(
    photo_rgb: np.ndarray,
    observed: np.ndarray,
    predicted: np.ndarray,
    path: Path,
) -> None:
    canvas = (np.asarray(photo_rgb, dtype=np.float32) * 0.65).astype(np.uint8)
    tint = canvas.copy()
    tint[np.asarray(predicted, dtype=bool)] = (255, 80, 80)
    canvas = cv2.addWeighted(canvas, 0.72, tint, 0.28, 0.0)
    observed_boundary = mask_boundary(observed)
    predicted_boundary = mask_boundary(predicted)
    canvas[observed_boundary] = (0, 230, 0)
    canvas[predicted_boundary] = (0, 0, 255)
    cv2.putText(
        canvas,
        "green = observed (blue bulb mask + approximate manual glass polygon)",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 230, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "red = software-rendered silhouette",
        (12, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 255),
        1,
        cv2.LINE_AA,
    )
    ok = cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError(f"could not write overlay: {path}")


def _photo_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _observed_tip_width_estimate(
    observed: ObservedMasks,
    camera_fit: CameraFit,
    parameters: DropperParameters,
) -> dict[str, Any]:
    """Approximate narrow-tip width from the manual glass polygon.

    This is only a sanity inference from the explicitly approximate manual
    reference, not a calibrated glass measurement.
    """

    mask = np.asarray(observed.glass_manual, dtype=bool)
    ys, _ = np.nonzero(mask)
    if len(ys) == 0:
        return {"available": False}
    y_tip = int(ys.max())
    widths: list[float] = []
    # Exclude the last few polygon rows where the hand trace closes to a
    # point; sample the narrow but still physical part of the visible tip.
    for y in range(max(int(ys.min()), y_tip - 15), y_tip - 4):
        row = np.nonzero(mask[y])[0]
        if len(row) > 1:
            widths.append(float(row.max() - row.min() + 1))
    if not widths:
        return {"available": False}
    median_px = float(np.median(widths))
    scale = float(camera_fit.info["scale_px_per_m"])
    return {
        "available": True,
        "source": "approximate_manual_glass_polygon_near_tip",
        "rows_sampled": int(len(widths)),
        "median_narrow_width_px": median_px,
        "median_narrow_width_m": median_px / scale,
        "min_narrow_width_px": float(min(widths)),
        "min_narrow_width_m": float(min(widths)) / scale,
        "model_tip_outer_diameter_m": 2.0 * parameters.stem_tip_outer_radius_m,
        "model_tip_bore_diameter_m": 2.0
        * (parameters.stem_tip_outer_radius_m - parameters.glass_wall_m),
        "note": (
            "The manual glass polygon narrows to the reported width near the "
            "tip at the fitted scale. The model deliberately uses a plausible "
            "narrow annular opening rather than a closed 6 mm rod; the tip "
            "reference is approximate and is not calibrated ground truth."
        ),
    }


def _dimension_projection_check(
    observed: ObservedMasks,
    final: CandidateEvaluation,
    camera_fit: CameraFit,
) -> dict[str, Any]:
    bulb_part = final.render.part_mask("blue_bulb")
    ys, xs = np.nonzero(bulb_part)
    rendered_wh = (
        [int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
        if len(xs)
        else [0, 0]
    )
    projected = float(BULB_MAX_DIAMETER_M * camera_fit.info["scale_px_per_m"])
    return {
        "camera_scale_px_per_m": float(camera_fit.info["scale_px_per_m"]),
        "projected_fixed_bulb_diameter_px": projected,
        "observed_blue_bulb_bbox_wh_px": [
            int(observed.bulb_bbox_xywh[2]),
            int(observed.bulb_bbox_xywh[3]),
        ],
        "observed_blue_bulb_mask_area_px": int(observed.bulb_area_px),
        "rendered_blue_bulb_bbox_wh_px": rendered_wh,
        "note": (
            "Camera scale is fitted to the observed axial extent and the fixed "
            "250 mm total length. The fixed 35 mm bulb diameter therefore "
            "projects to the reported width; the blue colour-mask bbox can be "
            "a few pixels narrower, and that constraint was not relaxed to "
            "chase IoU."
        ),
    }


def _improvement(initial: CandidateEvaluation, final: CandidateEvaluation) -> dict[str, Any]:
    initial_iou = initial.metrics["combined"]["iou"]
    final_iou = final.metrics["combined"]["iou"]
    initial_boundary = initial.metrics["combined"]["boundary"]
    final_boundary = final.metrics["combined"]["boundary"]
    initial_width = initial.metrics["axial_width_profile"]
    final_width = final.metrics["axial_width_profile"]
    return {
        "iou_absolute": (
            None
            if initial_iou is None or final_iou is None
            else float(final_iou - initial_iou)
        ),
        "boundary_chamfer_mean_reduction_px": (
            None
            if initial_boundary is None or final_boundary is None
            else float(
                initial_boundary["chamfer_mean"] - final_boundary["chamfer_mean"]
            )
        ),
        "boundary_p95_reduction_px": (
            None
            if initial_boundary is None or final_boundary is None
            else float(initial_boundary["p95"] - final_boundary["p95"])
        ),
        "axial_width_mean_abs_error_reduction_px": (
            None
            if initial_width is None or final_width is None
            else float(
                initial_width["mean_abs_error_px"]
                - final_width["mean_abs_error_px"]
            )
        ),
        "axial_width_mean_abs_error_reduction_mm": (
            None
            if initial_width is None or final_width is None
            else float(
                initial_width["mean_abs_error_mm"] - final_width["mean_abs_error_mm"]
            )
        ),
        "prediction_area_change_px": int(final.render.mask.sum() - initial.render.mask.sum()),
    }


def run(
    photo_path: str | Path = DEFAULT_PHOTO,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    sections: int = DEFAULT_SECTIONS,
    distance_m: float = DEFAULT_CAMERA_DISTANCE_M,
    grid: Mapping[str, Sequence[float]] | None = None,
    search: bool = True,
) -> dict[str, Any]:
    """Run the complete single-view fit and write all artifacts."""

    photo_path = Path(photo_path)
    if not photo_path.exists():
        raise FileNotFoundError(f"photo not found: {photo_path}")
    output_dir = _ensure_output_directory(Path(output_dir))
    meshes_dir = output_dir / "meshes"
    meshes_dir.mkdir(exist_ok=True)

    photo_rgb = np.asarray(Image.open(photo_path).convert("RGB"))
    observed = build_observed_masks(photo_rgb)
    camera_fit = fit_approx_camera(
        observed.combined, total_length_m=TOTAL_LENGTH_M, distance_m=distance_m
    )
    camera = camera_fit.camera

    initial_parameters = DropperParameters()
    initial = evaluate_parameters(
        initial_parameters, camera_fit, observed, sections=sections
    )
    if search:
        final, history = search_candidates(
            initial_parameters,
            camera_fit,
            observed,
            grid=grid,
            sections=sections,
        )
    else:
        final = initial
        history = [_history_entry(0, "initial", initial, accepted=True, reason="baseline")]

    if not final.dimensions["within_fixed_constraints"]:
        raise RuntimeError(
            "final parameters violate a hard dimension, bore or attachment "
            f"constraint: {final.dimensions}"
        )

    # Scene and meshes (final state).
    scene_json = final.scene.to_dict()
    scene_json["metadata"]["camera_fit"] = camera_fit.info
    scene_json["metadata"]["candidate_search"] = {
        "method": "deterministic_coordinate_descent",
        "candidate_evaluations": len(history) - 1,
        "accepted_candidates": sum(1 for item in history[1:] if item["accepted"]),
    }
    _write_json(output_dir / "scene.json", scene_json)
    for part_id, mesh in final.meshes.items():
        mesh.export(str(meshes_dir / f"{part_id}.ply"))
    combined_mesh = trimesh.util.concatenate(list(final.meshes.values()))
    combined_mesh.export(str(meshes_dir / "dropper_combined.ply"))

    # Masks and overlays.
    _write_mask(output_dir / "observed_mask.png", observed.combined)
    _write_mask(output_dir / "bulb_mask.png", observed.bulb)
    _write_mask(output_dir / "glass_manual_polygon_mask.png", observed.glass_manual)
    _write_mask(output_dir / "initial_mask.png", initial.render.mask)
    _write_mask(output_dir / "final_mask.png", final.render.mask)
    write_overlay(
        photo_rgb, observed.combined, initial.render.mask, output_dir / "overlay_initial.png"
    )
    write_overlay(
        photo_rgb, observed.combined, final.render.mask, output_dir / "overlay_final.png"
    )

    projection_check = _dimension_projection_check(observed, final, camera_fit)
    tip_width_inference = _observed_tip_width_estimate(
        observed, camera_fit, final.parameters
    )
    metrics = {
        "photo": str(photo_path),
        "output_dir": str(output_dir),
        "fixed_dimensions": {
            "total_length_m": float(TOTAL_LENGTH_M),
            "bulb_max_diameter_m": float(BULB_MAX_DIAMETER_M),
            "tolerance_m": float(DIMENSION_TOLERANCE_M),
            "measured_initial": initial.dimensions,
            "measured_final": final.dimensions,
        },
        "camera_fit": camera_fit.info,
        "dimension_projection_check": projection_check,
        "tip_width_inference": tip_width_inference,
        "initial": initial.metrics_payload(),
        "final": final.metrics_payload(),
        "improvement": _improvement(initial, final),
        "candidate_search": {
            "enabled": bool(search),
            "grid": {key: list(values) for key, values in (grid or CANDIDATE_GRID).items()},
            "candidate_evaluations": len(history) - 1,
            "accepted_candidates": sum(1 for item in history[1:] if item["accepted"]),
            "acceptance": (
                "combined-mask IoU improvement required; mean boundary chamfer "
                "must not regress; hard 250 mm / 35 mm, through-bore and "
                "glass-to-bulb attachment checks must pass"
            ),
        },
    }
    _write_json(output_dir / "metrics.json", metrics)
    _write_json(output_dir / "camera.json", camera.to_dict())
    _write_json(output_dir / "history.json", {"entries": history})

    created_utc = datetime.now(timezone.utc).isoformat()
    provenance = {
        "module": "photara_forge.dropper_single_view",
        "created_utc": created_utc,
        "photo": {
            "path": str(photo_path),
            "sha256": _photo_sha256(photo_path),
            "width": int(photo_rgb.shape[1]),
            "height": int(photo_rgb.shape[0]),
        },
        "reference_masks": observed.provenance(),
        "fixed_dimensions": {
            "total_length_m": float(TOTAL_LENGTH_M),
            "bulb_max_diameter_m": float(BULB_MAX_DIAMETER_M),
            "through_bore_required": True,
            "attachment_required": True,
            "note": (
                "Hard constraints enforced for every candidate; no candidate "
                "may change total length or bulb maximum diameter, close the "
                "bore, or lose measured neck containment."
            ),
        },
        "camera_fit": {
            **camera_fit.info,
            "fit_is_frozen_before_candidate_search": True,
        },
        "dimension_projection_check": projection_check,
        "tip_width_inference": tip_width_inference,
        "renderer": {
            "backend": "photara_forge.renderer.software",
            "blender_used": False,
            "blender_materials_deferred": True,
            "blender_export_module": "photara_forge.blender_backend.dropper",
            "sections": int(sections),
            "resolution_wh": [int(photo_rgb.shape[1]), int(photo_rgb.shape[0])],
        },
        "optimization": {
            "method": "small deterministic coordinate descent",
            "grid": {key: list(values) for key, values in (grid or CANDIDATE_GRID).items()},
            "candidate_evaluations": len(history) - 1,
            "accepted_candidates": sum(1 for item in history[1:] if item["accepted"]),
            "fixed_dimensions_reverified_each_candidate": True,
            "attachment_reverified_each_candidate": True,
            "acceptance_requires_no_mean_boundary_regression": True,
            "axial_width_profile_reported_every_candidate": True,
        },
        "artifacts": {
            "scene": "scene.json",
            "camera": "camera.json",
            "metrics": "metrics.json",
            "history": "history.json",
            "meshes": [
                "meshes/glass_tube.ply",
                "meshes/blue_bulb.ply",
                "meshes/dropper_combined.ply",
            ],
            "masks": [
                "observed_mask.png",
                "bulb_mask.png",
                "glass_manual_polygon_mask.png",
                "initial_mask.png",
                "final_mask.png",
            ],
            "overlays": ["overlay_initial.png", "overlay_final.png"],
        },
        "prior_outputs": {
            "protected_path": str(PROTECTED_OUTPUT_DIR),
            "modified": False,
        },
        "scope": {
            "delivered": (
                "Open-bore annular glass and blue bulb SceneGraph lathe parts, "
                "mesh/scene export, fixed camera fit, software-rendered "
                "silhouette/boundary/axial-width evaluation, hard "
                "dimension/bore/attachment checks, parameter loop"
            ),
            "deferred": (
                "Blender materials, lighting and presentation render are "
                "handled by photara_forge.blender_backend.dropper using these "
                "same final meshes."
            ),
        },
    }
    _write_json(output_dir / "provenance.json", provenance)

    summary = {
        "photo": str(photo_path),
        "output_dir": str(output_dir),
        "camera_focal_px": camera_fit.info["focal_length_px"],
        "camera_roll_deg": camera_fit.info["roll_deg"],
        "camera_scale_px_per_m": camera_fit.info["scale_px_per_m"],
        "dimension_projection_check": projection_check,
        "tip_width_inference": tip_width_inference,
        "initial_parameters": initial.parameters.to_dict(),
        "final_parameters": final.parameters.to_dict(),
        "initial_metrics": initial.metrics_payload(),
        "final_metrics": final.metrics_payload(),
        "improvement": metrics["improvement"],
        "candidate_evaluations": len(history) - 1,
        "accepted_candidates": sum(1 for item in history[1:] if item["accepted"]),
        "dimensions": final.dimensions,
    }
    _write_json(output_dir / "summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit a fixed approximate camera and dropper lathe scene to one photo."
    )
    parser.add_argument("--photo", default=str(DEFAULT_PHOTO))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--sections", type=int, default=DEFAULT_SECTIONS)
    parser.add_argument(
        "--distance-m",
        type=float,
        default=DEFAULT_CAMERA_DISTANCE_M,
        help="fixed approximate camera distance in metres",
    )
    parser.add_argument(
        "--no-search",
        action="store_true",
        help="evaluate only the initial parameters",
    )
    args = parser.parse_args(argv)
    summary = run(
        photo_path=args.photo,
        output_dir=args.output_dir,
        sections=args.sections,
        distance_m=args.distance_m,
        search=not args.no_search,
    )
    print(json.dumps(summary, indent=2, default=float))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
