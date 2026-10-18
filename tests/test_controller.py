import json
from pathlib import Path

from photara_forge.agent.controller import ControllerConfig, GeometryAgentController
from photara_forge.datasets.fixtures import (
    create_reference_bundle,
    load_reference_bundle,
    make_initial_mug_scene,
    make_mug_scene,
    make_reference_cameras,
)


def test_closed_loop_improves_and_keeps_version_history(tmp_path: Path) -> None:
    ground_truth = make_mug_scene()
    cameras = make_reference_cameras(64, 64)
    create_reference_bundle(ground_truth, cameras, tmp_path / "reference")
    _, data, surface, part_meshes = load_reference_bundle(
        tmp_path / "reference" / "bundle.json"
    )
    initial = make_initial_mug_scene()
    run_dir = tmp_path / "run"
    controller = GeometryAgentController(
        initial,
        data,
        run_dir=run_dir,
        reference_surface_mesh=surface,
        reference_part_meshes=part_meshes,
        config=ControllerConfig(
            max_iterations=5,
            max_candidates_per_iteration=4,
            target_score=1.1,
            patience=3,
            surface_sample_count=400,
            capture=False,
        ),
    )
    result = controller.run()

    assert result.best_score > 0.75
    assert result.best_score > 0.637  # initial score at this fixture resolution
    assert result.accepted_count >= 1
    assert any(item["decision"] == "accepted" for item in result.history)
    assert any(item["decision"] == "rejected" for item in result.history)
    assert result.best_scene.part("body").get_value("outer_radius") < 0.053
    assert abs(
        result.best_scene.part("handle").get_value("major_radius") - 0.035
    ) < 0.01

    best = json.loads((run_dir / "best.json").read_text(encoding="utf-8"))
    assert best["version_label"] == result.best_version
    assert (run_dir / "versions" / result.best_version / "scene.json").exists()
    assert (run_dir / "versions" / result.best_version / "report.json").exists()
    controller_result = json.loads(
        (run_dir / "controller_result.json").read_text(encoding="utf-8")
    )
    assert controller_result["best_version"] == result.best_version

    # Rejected candidates must not overwrite the accepted version history.
    accepted_versions = [
        path.name for path in (run_dir / "versions").iterdir() if path.is_dir()
    ]
    assert len(accepted_versions) == result.accepted_count + 1
