import copy
import json
from pathlib import Path

import numpy as np
import pytest

import photara_forge.agent.controller as controller_module
import photara_forge.experiments as experiments
from photara_forge.cli import main
from photara_forge.datasets.fixtures import (
    create_reference_bundle,
    make_initial_mug_scene,
    make_mug_scene,
    make_reference_cameras,
)
from photara_forge.reference.bundle import ReferenceBundle
from photara_forge.scene.graph import SceneGraph


def _write_fixture(tmp_path: Path, resolution: int = 36) -> tuple[Path, Path]:
    reference_dir = tmp_path / "reference"
    create_reference_bundle(
        make_mug_scene(), make_reference_cameras(resolution, resolution), reference_dir
    )
    scene = make_initial_mug_scene()
    scene_path = tmp_path / "initial_scene.json"
    scene.save(scene_path)
    return scene_path, reference_dir / "bundle.json"


def _snapshot_files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_optimize_isolates_held_out_views_and_uses_view_only_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene_path, reference_path = _write_fixture(tmp_path, resolution=32)
    optimization = {"front", "three_quarter"}
    held_out = {"side"}

    controller_init_calls: list[dict] = []
    controller_eval_calls: list[dict] = []
    report_eval_calls: list[dict] = []

    base_controller = experiments.GeometryAgentController

    class SpyController(base_controller):
        def __init__(self, scene, reference, **kwargs):
            controller_init_calls.append(
                {"views": tuple(reference), "kwargs": dict(kwargs)}
            )
            super().__init__(scene, reference, **kwargs)

    monkeypatch.setattr(experiments, "GeometryAgentController", SpyController)

    real_controller_evaluate = controller_module.evaluate_scene

    def controller_evaluate_spy(scene, reference, **kwargs):
        controller_eval_calls.append(
            {
                "views": tuple(reference),
                "surface": kwargs.get("reference_surface_mesh"),
                "parts": kwargs.get("reference_part_meshes"),
            }
        )
        return real_controller_evaluate(scene, reference, **kwargs)

    monkeypatch.setattr(
        controller_module, "evaluate_scene", controller_evaluate_spy
    )

    real_report_evaluate = experiments.evaluate_scene

    def report_evaluate_spy(scene, reference, **kwargs):
        report_eval_calls.append(
            {
                "views": tuple(reference),
                "surface": kwargs.get("reference_surface_mesh"),
                "parts": kwargs.get("reference_part_meshes"),
                "voxel": kwargs.get("include_voxel_iou"),
            }
        )
        return real_report_evaluate(scene, reference, **kwargs)

    monkeypatch.setattr(experiments, "evaluate_scene", report_evaluate_spy)

    out = tmp_path / "heldout_run"
    experiment = experiments.run_heldout_optimization(
        scene_path,
        reference_path,
        out,
        held_out_views=["side"],
        iterations=1,
        max_candidates=1,
        target_score=1.1,
        patience=1,
        surface_samples=100,
    )

    # The controller receives only optimization views, never 3D reference
    # geometry, and never any held-out view.
    assert len(controller_init_calls) == 1
    init_call = controller_init_calls[0]
    assert set(init_call["views"]) == optimization
    assert init_call["kwargs"].get("reference_surface_mesh") is None
    assert init_call["kwargs"].get("reference_part_meshes") is None

    assert controller_eval_calls
    for call in controller_eval_calls:
        assert set(call["views"]) == optimization
        assert not set(call["views"]) & held_out
        assert call["surface"] is None
        assert call["parts"] is None

    # Exactly four post-run report evaluations: initial/final x each split.
    # Every one is view-only and never mixes splits.
    assert len(report_eval_calls) == 4
    report_view_sets = sorted(
        tuple(sorted(call["views"])) for call in report_eval_calls
    )
    assert report_view_sets == [
        ("front", "three_quarter"),
        ("front", "three_quarter"),
        ("side",),
        ("side",),
    ]
    for call in report_eval_calls:
        assert set(call["views"]) in (optimization, held_out)
        assert call["surface"] is None
        assert call["parts"] is None
        assert call["voxel"] is False

    assert experiment["view_split"] == {
        "held_out_view_ids": ["side"],
        "optimization_view_ids": ["front", "three_quarter"],
        "held_out_count": 1,
        "optimization_count": 2,
    }
    assert experiment["guards"] == {
        "held_out_used_for_selection": False,
        "held_out_used_for_scoring": False,
        "held_out_used_for_stopping": False,
        "reference_surface_mesh_used": False,
        "reference_part_meshes_used": False,
        "cameras_fixed": True,
    }

    expected_views = {
        "initial/optimization/report.json": ["front", "three_quarter"],
        "initial/held_out/report.json": ["side"],
        "final/optimization/report.json": ["front", "three_quarter"],
        "final/held_out/report.json": ["side"],
    }
    for relative, views in expected_views.items():
        assert (out / relative).is_file()
        report = json.loads((out / relative).read_text(encoding="utf-8"))
        assert report["metadata"]["views"] == views
        assert report["metrics"]["chamfer_distance"] is None
        assert any(
            "no 3D reference surface" in warning
            for warning in report["warnings"]
        )


def test_optimize_cli_writes_artifacts_improvements_and_gap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scene_path, reference_path = _write_fixture(tmp_path, resolution=40)
    out = tmp_path / "heldout_run"

    exit_code = main(
        [
            "optimize",
            "--scene",
            str(scene_path),
            "--reference",
            str(reference_path),
            "--out",
            str(out),
            "--held-out-views",
            "side",
            "--iterations",
            "1",
            "--max-candidates",
            "1",
            "--target-score",
            "1.1",
            "--patience",
            "1",
            "--surface-samples",
            "100",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    cli_result = json.loads(captured.out)

    experiment_path = out / "experiment.json"
    assert experiment_path.is_file()
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    assert cli_result["generalization_gap"] == experiment["generalization_gap"]

    required_files = [
        "summary.md",
        "history.json",
        "controller_result.json",
        "index.json",
        "best.json",
        "initial/scene.json",
        "initial/optimization/report.json",
        "initial/held_out/report.json",
        "final/optimization/report.json",
        "final/held_out/report.json",
        "final/scene/scene.json",
        "final/scene/body.obj",
        "final/scene/body.ply",
        "final/scene/handle.obj",
        "final/scene/handle.ply",
    ]
    for relative in required_files:
        assert (out / relative).is_file(), relative

    split_views = {
        "optimization": ["front", "three_quarter"],
        "held_out": ["side"],
    }
    for stage in ("initial", "final"):
        for split_name, view_names in split_views.items():
            for view_name in view_names:
                assert (
                    out / stage / split_name / "renders" / view_name / "mask.png"
                ).is_file()
                assert (
                    out
                    / stage
                    / split_name
                    / "diagnostics"
                    / view_name
                    / "mask_overlay.png"
                ).is_file()
                report = json.loads(
                    (
                        out / stage / split_name / "report.json"
                    ).read_text(encoding="utf-8")
                )
                assert report["metadata"]["views"] == view_names
                assert report["metrics"]["chamfer_distance"] is None

    assert experiment["view_split"]["held_out_view_ids"] == ["side"]
    assert experiment["view_split"]["optimization_view_ids"] == [
        "front",
        "three_quarter",
    ]
    configuration = experiment["configuration"]
    assert configuration["iterations"] == 1
    assert configuration["max_candidates"] == 1
    assert configuration["target_score"] == pytest.approx(1.1)
    assert configuration["patience"] == 1
    assert configuration["surface_samples"] == 100
    assert configuration["evaluator"]["reference_surface_mesh"] is False
    assert configuration["evaluator"]["reference_part_meshes"] is False

    initial_optimization_report = json.loads(
        (out / "initial" / "optimization" / "report.json").read_text(
            encoding="utf-8"
        )
    )
    assert experiment["metric_version"] == initial_optimization_report["metadata"][
        "metric_version"
    ]

    optimization = experiment["results"]["optimization"]
    held_out = experiment["results"]["held_out"]
    before_opt = optimization["metrics_before"]
    after_opt = optimization["metrics_after"]
    before_held = held_out["metrics_before"]
    after_held = held_out["metrics_after"]

    iou_improvement = optimization["improvements"]["silhouette_iou_mean"]
    assert iou_improvement["direction"] == "higher_is_better"
    assert iou_improvement["improvement"] == pytest.approx(
        after_opt["silhouette_iou_mean"] - before_opt["silhouette_iou_mean"]
    )
    boundary_improvement = optimization["improvements"][
        "boundary_distance_p95_norm"
    ]
    assert boundary_improvement["direction"] == "lower_is_better"
    assert boundary_improvement["improvement"] == pytest.approx(
        before_opt["boundary_distance_p95_norm"]
        - after_opt["boundary_distance_p95_norm"]
    )
    chamfer = optimization["improvements"]["chamfer_distance"]
    assert chamfer["before"] is None
    assert chamfer["after"] is None
    assert chamfer["improvement"] is None
    assert chamfer["relative_improvement"] is None

    assert after_opt["silhouette_iou_mean"] >= (
        before_opt["silhouette_iou_mean"] - 1e-12
    )
    assert experiment["generalization_gap"]["metric"] == "silhouette_iou_mean"
    assert experiment["generalization_gap"]["initial"] == pytest.approx(
        before_opt["silhouette_iou_mean"] - before_held["silhouette_iou_mean"]
    )
    assert experiment["generalization_gap"]["final"] == pytest.approx(
        after_opt["silhouette_iou_mean"] - after_held["silhouette_iou_mean"]
    )
    assert experiment["generalization_gap"]["change"] == pytest.approx(
        experiment["generalization_gap"]["final"]
        - experiment["generalization_gap"]["initial"]
    )

    controller_result = json.loads(
        (out / "controller_result.json").read_text(encoding="utf-8")
    )
    history = json.loads((out / "history.json").read_text(encoding="utf-8"))
    assert history
    assert controller_result["history"] == history
    assert experiment["artifacts"]["controller_history"] == "history.json"

    final_scene = SceneGraph.load(out / "final" / "scene" / "scene.json")
    assert final_scene.version_label == experiment["controller"]["best_version"]

    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "# Held-out View Validation" in summary
    assert "Generalization gap" in summary
    assert "`side`" in summary
    assert "not used for candidate selection" in summary
    assert "null" in summary


def test_connected_components_has_delta_but_no_direction() -> None:
    improvements = experiments._direction_aware_improvements(
        {
            "mesh_connected_components": 2.0,
            "silhouette_iou_mean": 0.5,
        },
        {
            "mesh_connected_components": 3.0,
            "silhouette_iou_mean": 0.6,
        },
    )

    components = improvements["mesh_connected_components"]
    assert components["direction"] is None
    assert components["before"] == pytest.approx(2.0)
    assert components["after"] == pytest.approx(3.0)
    assert components["delta"] == pytest.approx(1.0)
    assert components["improvement"] is None
    assert components["relative_improvement"] is None

    # Direction-aware scoring remains unchanged for metrics with a known sense.
    iou = improvements["silhouette_iou_mean"]
    assert iou["direction"] == "higher_is_better"
    assert iou["improvement"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ("scene_units", "units"),
        ("scene_up_axis", "up_axis"),
        ("reference_world_up", "world_up"),
    ],
)
def test_optimize_rejects_world_frame_mismatch_without_artifacts(
    tmp_path: Path, mutation: str, match: str
) -> None:
    scene_path, reference_path = _write_fixture(tmp_path, resolution=24)
    if mutation == "scene_units":
        scene = SceneGraph.load(scene_path)
        scene.units = "mm"
        scene.save(scene_path)
    elif mutation == "scene_up_axis":
        scene = SceneGraph.load(scene_path)
        scene.up_axis = "Y"
        scene.save(scene_path)
    else:
        bundle = ReferenceBundle.load(reference_path)
        bundle.world_up = [0.0, 1.0, 0.0]
        bundle.save(reference_path)

    out = tmp_path / f"frame_{mutation}"
    with pytest.raises(ValueError, match=match):
        experiments.run_heldout_optimization(
            scene_path,
            reference_path,
            out,
            held_out_views=["side"],
            iterations=0,
            max_candidates=1,
            target_score=1.1,
            patience=0,
            surface_samples=50,
        )
    assert not out.exists()


def test_optimize_records_fixed_camera_snapshots_and_preserves_inputs(
    tmp_path: Path,
) -> None:
    scene_path, reference_path = _write_fixture(tmp_path, resolution=24)
    bundle = ReferenceBundle.load(reference_path)
    bundle.world_up = [0.0, 0.0, 1.0]
    bundle.save(reference_path)

    reference_root = reference_path.parent
    scene_bytes = scene_path.read_bytes()
    reference_files = _snapshot_files(reference_root)
    cameras_before = {
        view.camera.name: copy.deepcopy(view.camera) for view in bundle.views
    }

    out = tmp_path / "camera_snapshot_run"
    experiment = experiments.run_heldout_optimization(
        scene_path,
        reference_path,
        out,
        held_out_views=["side"],
        iterations=0,
        max_candidates=1,
        target_score=1.1,
        patience=0,
        surface_samples=50,
    )

    assert experiment["scene"]["units"] == "m"
    assert experiment["scene"]["up_axis"] == "Z"
    assert experiment["reference"]["units"] == "m"
    assert experiment["reference"]["world_up"] == [0.0, 0.0, 1.0]

    cameras = experiment["reference"]["cameras"]
    assert set(cameras) == {"optimization", "held_out"}
    assert [record["name"] for record in cameras["optimization"]] == [
        "front",
        "three_quarter",
    ]
    assert [record["name"] for record in cameras["held_out"]] == ["side"]

    for split_records in cameras.values():
        for record in split_records:
            camera = cameras_before[record["name"]]
            assert np.asarray(record["K"]).shape == (3, 3)
            np.testing.assert_allclose(record["K"], camera.intrinsics)
            np.testing.assert_allclose(record["K"], record["intrinsics"])
            np.testing.assert_allclose(record["rotation"], camera.rotation)
            np.testing.assert_allclose(record["translation"], camera.translation)
            world_to_camera = np.asarray(record["world_to_camera"])
            assert world_to_camera.shape == (4, 4)
            np.testing.assert_allclose(world_to_camera[:3, :3], camera.rotation)
            np.testing.assert_allclose(world_to_camera[:3, 3], camera.translation)
            np.testing.assert_allclose(
                world_to_camera[3], [0.0, 0.0, 0.0, 1.0]
            )

    # Inputs, including every reference asset, are untouched.
    assert scene_path.read_bytes() == scene_bytes
    assert _snapshot_files(reference_root) == reference_files

    # The snapshot is self-contained: changing the source bundle afterwards
    # cannot rewrite what the experiment recorded.
    changed = ReferenceBundle.load(reference_path)
    changed.views[0].camera = experiments.perturb_camera(
        changed.views[0].camera, focal_scale=1.5
    )
    changed.save(reference_path)
    on_disk = json.loads((out / "experiment.json").read_text(encoding="utf-8"))
    assert on_disk["reference"]["cameras"] == cameras


def test_optimize_rejects_out_of_bounds_initial_parameter_without_artifacts(
    tmp_path: Path,
) -> None:
    scene_path, reference_path = _write_fixture(tmp_path, resolution=24)
    scene = SceneGraph.load(scene_path)
    scene.set_parameter("body", "outer_radius", 0.07, check_bounds=False)
    scene.save(scene_path)

    out = tmp_path / "bounds_run"
    with pytest.raises(ValueError) as excinfo:
        experiments.run_heldout_optimization(
            scene_path,
            reference_path,
            out,
            held_out_views=["side"],
            iterations=0,
            max_candidates=1,
            target_score=1.1,
            patience=0,
            surface_samples=50,
        )

    message = str(excinfo.value)
    assert "body.outer_radius" in message
    assert "0.07" in message
    assert "outside declared bounds" in message
    assert not out.exists()


def test_optimize_validation_happens_before_artifacts(tmp_path: Path) -> None:
    scene_path, reference_path = _write_fixture(tmp_path, resolution=24)

    unknown_out = tmp_path / "unknown_run"
    with pytest.raises(ValueError, match="unknown held-out"):
        experiments.run_heldout_optimization(
            scene_path,
            reference_path,
            unknown_out,
            held_out_views=["does_not_exist"],
            iterations=1,
            max_candidates=1,
            surface_samples=50,
        )
    assert not unknown_out.exists()

    unsupported_scene = SceneGraph.load(scene_path)
    unsupported_scene.parts["body"].semantic_type = "imported_mesh"
    unsupported_path = tmp_path / "unsupported_scene.json"
    unsupported_scene.save(unsupported_path)
    unsupported_out = tmp_path / "unsupported_run"
    with pytest.raises(ValueError, match="unsupported semantic_type"):
        experiments.run_heldout_optimization(
            unsupported_path,
            reference_path,
            unsupported_out,
            held_out_views=["side"],
            iterations=1,
            max_candidates=1,
            surface_samples=50,
        )
    assert not unsupported_out.exists()


def test_optimize_rejects_nonempty_output_without_touching_it(tmp_path: Path) -> None:
    scene_path, reference_path = _write_fixture(tmp_path, resolution=24)
    out = tmp_path / "stale_run"
    out.mkdir()
    marker = out / "old_result.json"
    marker.write_text("stale", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        experiments.run_heldout_optimization(
            scene_path,
            reference_path,
            out,
            held_out_views=["side"],
            iterations=1,
            max_candidates=1,
            surface_samples=50,
        )

    assert sorted(path.name for path in out.iterdir()) == ["old_result.json"]
    assert marker.read_text(encoding="utf-8") == "stale"


def test_perturb_camera_preserves_original_and_applies_geometry() -> None:
    camera = make_reference_cameras(32, 32)["front"]
    snapshot = copy.deepcopy(camera)

    shifted = experiments.perturb_camera(
        camera, translation_world=(0.01, 0.0, 0.0)
    )
    assert camera == snapshot
    assert shifted is not camera
    assert np.allclose(shifted.position, camera.position + np.array([0.01, 0.0, 0.0]))

    rotated = experiments.perturb_camera(camera, rotation_degrees=5.0)
    assert camera == snapshot
    assert np.allclose(rotated.position, camera.position, atol=1e-12)
    assert not np.array_equal(rotated.rotation, camera.rotation)

    zoomed = experiments.perturb_camera(camera, focal_scale=1.10)
    assert camera == snapshot
    assert zoomed.fx == pytest.approx(camera.fx * 1.10)
    assert zoomed.cx == pytest.approx(camera.cx)
    assert np.array_equal(zoomed.translation, camera.translation)


def _assert_benchmark_inputs_unchanged(state: dict) -> None:
    scene = state["scene"]
    assert scene.to_dict() == state["scene_dict"]
    for name, camera in state["cameras"].items():
        assert camera == state["camera_snapshots"][name]
    for name, view in state["views"].items():
        snapshot = state["view_snapshots"][name]
        assert np.array_equal(view.mask, snapshot["mask"])
        assert np.array_equal(view.depth, snapshot["depth"])
        assert np.array_equal(view.normal, snapshot["normal"])
        for part_id, mask in view.part_masks.items():
            assert np.array_equal(mask, snapshot["part_masks"][part_id])
        assert view.camera == snapshot["camera"]


def test_camera_benchmark_detects_perturbations_deterministically_and_immutably(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state: dict = {}
    real_make_scene = experiments.make_mug_scene
    real_make_cameras = experiments.make_reference_cameras
    real_build_reference = experiments._build_camera_benchmark_reference

    def make_scene_spy(*args, **kwargs):
        scene = real_make_scene(*args, **kwargs)
        state["scene"] = scene
        state["scene_dict"] = copy.deepcopy(scene.to_dict())
        return scene

    def make_cameras_spy(*args, **kwargs):
        cameras = real_make_cameras(*args, **kwargs)
        state["cameras"] = cameras
        state["camera_snapshots"] = {
            name: copy.deepcopy(camera) for name, camera in cameras.items()
        }
        return cameras

    def build_reference_spy(resolution):
        scene, cameras, views = real_build_reference(resolution)
        state["views"] = views
        state["view_snapshots"] = {
            name: {
                "mask": view.mask.copy(),
                "depth": view.depth.copy(),
                "normal": view.normal.copy(),
                "part_masks": {
                    part_id: mask.copy()
                    for part_id, mask in view.part_masks.items()
                },
                "camera": copy.deepcopy(view.camera),
            }
            for name, view in views.items()
        }
        return scene, cameras, views

    monkeypatch.setattr(experiments, "make_mug_scene", make_scene_spy)
    monkeypatch.setattr(experiments, "make_reference_cameras", make_cameras_spy)
    monkeypatch.setattr(
        experiments, "_build_camera_benchmark_reference", build_reference_spy
    )

    first_out = tmp_path / "camera_benchmark_a"
    exit_code = main(
        [
            "camera-benchmark",
            "--out",
            str(first_out),
            "--resolution",
            "48",
            "--surface-samples",
            "100",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    first_result = json.loads(captured.out)
    _assert_benchmark_inputs_unchanged(state)

    assert first_result["baseline"]["silhouette_iou_mean"] == pytest.approx(1.0)
    assert first_result["all_perturbations_detected"] is True
    assert first_result["detected_perturbation_cases"] == 6
    assert first_result["total_perturbation_cases"] == 6
    assert first_result["settings"]["blender_required"] is False
    assert first_result["detection_threshold"]["silhouette_iou_drop"] > 0
    assert (
        first_result["detection_threshold"][
            "boundary_distance_p95_norm_increase"
        ]
        > 0
    )

    cases = {case["case"]: case for case in first_result["cases"]}
    expected_perturbations = {
        "focal_scale_plus_10pct",
        "focal_scale_minus_10pct",
        "translation_x_plus_15mm",
        "translation_x_minus_15mm",
        "rotation_y_plus_4deg",
        "rotation_y_minus_4deg",
    }
    assert expected_perturbations <= set(cases)
    assert cases["calibrated_baseline"]["detected"] is False
    for name in expected_perturbations:
        assert cases[name]["detected"] is True
        assert (
            cases[name]["detection"]["silhouette_iou_threshold_met"]
            or cases[name]["detection"]["boundary_threshold_met"]
        )

    baseline_cameras = {
        camera["name"]: camera
        for camera in first_result["settings"]["baseline_cameras"]
    }
    for record in first_result["cases"]:
        assert len(record["cameras"]) == 3
        for camera in record["cameras"]:
            assert np.asarray(camera["rotation"]).shape == (3, 3)
            assert np.asarray(camera["translation"]).shape == (3,)

    focal_case = cases["focal_scale_plus_10pct"]
    front = next(camera for camera in focal_case["cameras"] if camera["name"] == "front")
    assert front["fx"] == pytest.approx(baseline_cameras["front"]["fx"] * 1.10)
    assert front["fy"] == pytest.approx(baseline_cameras["front"]["fy"] * 1.10)

    translation_case = cases["translation_x_plus_15mm"]
    translated_front = next(
        camera for camera in translation_case["cameras"] if camera["name"] == "front"
    )
    assert not np.allclose(
        translated_front["translation"],
        baseline_cameras["front"]["translation"],
    )

    rotation_case = cases["rotation_y_plus_4deg"]
    rotated_front = next(
        camera for camera in rotation_case["cameras"] if camera["name"] == "front"
    )
    assert not np.allclose(
        rotated_front["rotation"], baseline_cameras["front"]["rotation"]
    )

    assert first_result["limitations"]
    assert any(
        "not an LLM Baseline A/B/C experiment" in limitation
        for limitation in first_result["limitations"]
    )

    summary = (first_out / "summary.md").read_text(encoding="utf-8")
    assert "# Camera Perturbation Benchmark" in summary
    assert "6 / 6" in summary
    assert "not** an LLM Baseline A/B/C experiment" in summary
    assert (first_out / "camera_benchmark.csv").is_file()

    second_out = tmp_path / "camera_benchmark_b"
    second_result = experiments.run_camera_benchmark(
        second_out, resolution=48, surface_sample_count=100
    )
    _assert_benchmark_inputs_unchanged(state)

    assert first_result == second_result
    for filename in ("camera_benchmark.json", "camera_benchmark.csv", "summary.md"):
        assert (first_out / filename).read_bytes() == (
            second_out / filename
        ).read_bytes(), filename


def test_camera_benchmark_rejects_nonempty_output(tmp_path: Path) -> None:
    out = tmp_path / "camera_benchmark"
    out.mkdir()
    marker = out / "old.json"
    marker.write_text("stale", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        experiments.run_camera_benchmark(out, resolution=24)

    assert sorted(path.name for path in out.iterdir()) == ["old.json"]
    assert marker.read_text(encoding="utf-8") == "stale"
