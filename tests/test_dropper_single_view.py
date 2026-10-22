import cv2
import numpy as np
import pytest

from photara_forge.dropper_single_view import (
    BULB_MAX_DIAMETER_M,
    MANUAL_GLASS_POLYGON_IS_SYNTHETIC_GROUND_TRUTH,
    MANUAL_GLASS_POLYGON_NOTE,
    MANUAL_GLASS_POLYGON_SOURCE,
    MANUAL_GLASS_POLYGON_XY,
    TOTAL_LENGTH_M,
    DropperParameters,
    ObservedMasks,
    build_dropper_scene,
    build_manual_glass_mask,
    evaluate_parameters,
    extract_blue_bulb_mask,
    fit_approx_camera,
    measure_dropper_dimensions,
    search_candidates,
)


def _synthetic_observed() -> ObservedMasks:
    combined = np.zeros((500, 700), dtype=np.uint8)
    cv2.line(combined, (120, 440), (420, 100), 1, 24)
    cv2.circle(combined, (430, 90), 55, 1, cv2.FILLED)
    bulb = np.zeros_like(combined)
    cv2.circle(bulb, (430, 90), 55, 1, cv2.FILLED)
    glass = (combined > 0) & (bulb == 0)
    bbox = cv2.boundingRect(bulb)
    return ObservedMasks(
        bulb=bulb.astype(bool),
        glass_manual=glass,
        combined=combined.astype(bool),
        polygon_xy=np.array([[110, 450], [430, 90], [430, 150]], dtype=np.int32),
        bulb_area_px=int(bulb.sum()),
        bulb_bbox_xywh=tuple(int(v) for v in bbox),
    )


def test_manual_glass_reference_is_explicitly_approximate() -> None:
    assert MANUAL_GLASS_POLYGON_SOURCE == "manual_approximate_visual_trace"
    assert MANUAL_GLASS_POLYGON_IS_SYNTHETIC_GROUND_TRUTH is False
    assert "not" in MANUAL_GLASS_POLYGON_NOTE.lower()
    assert "approximate" in MANUAL_GLASS_POLYGON_NOTE.lower()
    assert len(MANUAL_GLASS_POLYGON_XY) >= 12

    mask = build_manual_glass_mask((1707, 1280))
    assert 15_000 < int(mask.sum()) < 45_000
    ys, xs = np.nonzero(mask)
    assert ys.min() >= 400
    assert ys.max() <= 1400
    assert xs.min() >= 250
    assert xs.max() <= 600


def test_blue_bulb_mask_extraction_rejects_cyan_mat() -> None:
    image = np.zeros((300, 400, 3), dtype=np.uint8)
    image[:, :] = (101, 164, 181)  # cyan scale mat
    cv2.ellipse(image, (200, 120), (55, 75), 0, 0, 360, (70, 120, 200), cv2.FILLED)

    mask, bbox = extract_blue_bulb_mask(image)
    assert mask[120, 200]
    assert not mask[20, 20]
    assert int(mask.sum()) > 5_000
    assert bbox[0] < 200 < bbox[0] + bbox[2]
    assert bbox[1] < 120 < bbox[1] + bbox[3]


@pytest.mark.parametrize(
    "parameters",
    [
        DropperParameters(),
        DropperParameters(
            bulb_height_m=0.056,
            stem_top_radius_m=0.0040,
            stem_tip_outer_radius_m=0.0012,
            stem_lateral_offset_m=0.0010,
            stem_taper_exponent=0.8,
        ),
    ],
)
def test_scene_keeps_fixed_dimensions_and_hollow_glass(
    parameters: DropperParameters,
) -> None:
    scene = build_dropper_scene(parameters, sections=16)
    assert set(scene.parts) == {"glass_tube", "blue_bulb"}
    for part in scene.parts.values():
        assert part.semantic_type == "lathe"
    assert scene.parts["glass_tube"].transform["position"][0] == pytest.approx(
        parameters.stem_lateral_offset_m
    )

    dimensions = measure_dropper_dimensions(scene)
    assert dimensions["within_fixed_dimensions"]
    assert dimensions["total_length_m"] == pytest.approx(TOTAL_LENGTH_M, abs=1e-6)
    assert dimensions["bulb_max_diameter_m"] == pytest.approx(
        BULB_MAX_DIAMETER_M, abs=1e-6
    )
    assert dimensions["glass_open_both_ends"]
    assert dimensions["glass_hollow_profile"]
    assert dimensions["glass_euler_number"] == 0
    assert dimensions["glass_axis_vertex_count"] == 0
    assert dimensions["glass_bore_ray_hits"] == 0
    assert dimensions["tip_outer_diameter_m"] < 0.004
    assert dimensions["tip_bore_diameter_m"] > 0.0
    assert dimensions["glass_wall_measured_m"] == pytest.approx(0.0005, abs=1e-9)
    assert dimensions["glass_watertight"]
    assert dimensions["bulb_watertight"]
    assert dimensions["attachment"]["insertion_depth_m"] > 0.0
    assert dimensions["attachment"]["inserted_inside_fraction"] >= 0.999
    assert dimensions["attachment"]["lateral_offset_contained"]
    assert dimensions["attachment_ok"]
    assert dimensions["within_fixed_constraints"]
    assert parameters.stem_length_m == pytest.approx(
        TOTAL_LENGTH_M - parameters.bulb_height_m
    )


def test_camera_fit_maps_model_axis_to_observed_extremes() -> None:
    observed = _synthetic_observed()
    fit = fit_approx_camera(observed.combined, distance_m=0.8)
    camera = fit.camera

    assert camera.width == observed.combined.shape[1]
    assert camera.height == observed.combined.shape[0]
    assert np.isclose(np.linalg.det(camera.rotation), 1.0)
    assert np.allclose(camera.rotation @ camera.rotation.T, np.eye(3))
    assert fit.info["projection_residual_px"] < 0.1

    uv, depth, valid = camera.project(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, TOTAL_LENGTH_M]])
    )
    assert valid.all()
    assert depth[0] == pytest.approx(0.8, abs=1e-9)
    assert depth[1] == pytest.approx(0.8, abs=1e-9)
    assert np.allclose(uv[0], fit.info["observed_tip_xy"], atol=0.1)
    assert np.allclose(uv[1], fit.info["observed_bulb_xy"], atol=0.1)

    # The camera is frozen: changing shape parameters does not mutate it.
    before = camera.to_dict()
    evaluate_parameters(DropperParameters(), fit, observed, sections=12)
    evaluate_parameters(
        DropperParameters(bulb_height_m=0.056), fit, observed, sections=12
    )
    assert camera.to_dict() == before


def test_candidate_search_only_accepts_improvements_and_keeps_dimensions() -> None:
    observed = _synthetic_observed()
    fit = fit_approx_camera(observed.combined)
    grid = {"stem_tip_outer_radius_m": (0.0012, 0.0016)}

    final, history = search_candidates(
        DropperParameters(),
        fit,
        observed,
        grid=grid,
        sections=12,
    )

    assert len(history) == 3  # baseline plus both non-default candidates
    assert history[0]["accepted"]
    assert all("dimensions" in entry for entry in history)
    assert all(entry["dimensions"]["within_fixed_dimensions"] for entry in history)

    last_iou = history[0]["combined_iou"]
    last_chamfer = history[0]["combined_boundary_chamfer_mean_px"]
    for entry in history[1:]:
        if entry["accepted"]:
            assert entry["combined_iou"] > last_iou + 1e-6
            assert entry["combined_boundary_chamfer_mean_px"] <= last_chamfer + 1e-6
            last_iou = entry["combined_iou"]
            last_chamfer = entry["combined_boundary_chamfer_mean_px"]
        else:
            assert entry["reason"] in {
                "rejected_no_iou_improvement",
                "rejected_mean_boundary_regression",
                "rejected_hard_dimension_or_attachment_constraint",
            }
        assert entry["hard_constraints_ok"]
        assert entry["attachment_ok"]
        assert entry["axial_width_mean_abs_error_px"] is not None

    assert final.metrics["combined"]["iou"] >= history[0]["combined_iou"]
    assert final.dimensions["within_fixed_dimensions"]
    assert final.dimensions["total_length_m"] == pytest.approx(TOTAL_LENGTH_M, abs=1e-6)
    assert final.dimensions["bulb_max_diameter_m"] == pytest.approx(
        BULB_MAX_DIAMETER_M, abs=1e-6
    )
