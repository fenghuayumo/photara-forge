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

import numpy as np
import pytest
from photara_forge.evaluator.report import EvaluationReport


def test_absolute_acceptance_rejects_bad_missing_and_nonfinite_geometry(tmp_path):
    from photara_forge.reference.bundle import LoadedViewData
    camera=make_reference_cameras(8,8)['front']
    reference={'front':LoadedViewData(camera,np.ones((8,8),bool),depth=np.ones((8,8)),normal=np.ones((8,8,3)))}
    controller=GeometryAgentController(make_mug_scene(),reference,run_dir=tmp_path)
    from photara_forge.evaluator.report import evaluate_scene
    report=evaluate_scene(make_mug_scene(), reference, capture=False).report
    report.metrics.update(silhouette_iou_min=1.,depth_mae_normalized=1.,normal_angular_error=90.)
    assert not controller._acceptance(make_mug_scene(),report)['passed']
    report.metrics.update(depth_mae_normalized=0.,normal_angular_error=0.)
    report.per_view=[dict(view="front",silhouette_iou=1.,depth=dict(mae_normalized=0.,valid_pixels=64),normal=dict(mean_degrees=0.))]
    assert controller._acceptance(make_mug_scene(),report)['passed']
    for value in [None,float('nan'),float('inf')]:
        report.metrics['depth_mae_normalized']=value
        assert not controller._acceptance(make_mug_scene(),report)['passed']


def test_candidate_failure_continues_and_preserves_history(tmp_path, monkeypatch):
    from photara_forge.agent.repair_policy import RepairProposal
    from photara_forge.reference.bundle import LoadedViewData
    from photara_forge.evaluator.report import evaluate_scene
    scene=make_initial_mug_scene()
    camera=make_reference_cameras(16,16)['front']
    ref={'front':LoadedViewData(camera,np.ones((16,16),bool))}
    calls=[]
    def evaluator(candidate,*args,**kwargs):
        calls.append(candidate.part('body').parameters['outer_radius'])
        if len(calls)==2:
            raise RuntimeError('simulated renderer failure')
        return evaluate_scene(candidate,ref,capture=False)
    current=scene.part('body').get_value('outer_radius')
    proposals=[RepairProposal('a','body','outer_radius',current,current-.001,'first'),
               RepairProposal('b','body','outer_radius',current,current+.001,'second')]
    monkeypatch.setattr('photara_forge.agent.controller.propose_geometry_repairs',lambda *a,**kw:proposals)
    result=GeometryAgentController(scene,ref,run_dir=tmp_path, evaluate_fn=evaluator,
        config=ControllerConfig(max_iterations=1,target_score=2,capture=False)).run()
    assert len(calls)==3
    assert len(result.history)==2
    assert result.history[0]['execution_status']=='failed'
    assert 'simulated renderer failure' in result.history[0]['decision_reason']
    assert (tmp_path/'controller_result.json').exists()
