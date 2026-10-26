import json

import numpy as np
import pytest

from photara_forge.agent.controller import ControllerConfig, GeometryAgentController
from photara_forge.agent.layout import optimize_layout
from photara_forge.evaluator.report import EvaluationReport, evaluate_scene
from photara_forge.reference.bundle import LoadedViewData
from photara_forge.reference.camera import Camera
from photara_forge.renderer.software import render_meshes
from photara_forge.scene.geometry import build_scene_meshes
from photara_forge.scene.graph import PartNode, SceneGraph
from photara_forge.scene.spatial import audit_scene_spatial


def fixture():
    scene = SceneGraph('layout', {
        'floor': PartNode('floor', 'box', parameters={'extents': [.2, .15, .01]},
                         transform={'position': [0, 0, -.005]}),
        'object': PartNode('object', 'box', parameters={'extents': [.04, .04, .04]},
                          transform={'position': [0, 0, .02]},
                          modifiable_parameters=['transform.position.z'],
                          parameter_bounds={'transform.position.z': [.02, .07]}),
    }, spatial_constraints=[dict(name='on_floor', type='supported_by_plane',
        source='object', target='floor', source_normal_local=[0, 0, -1],
        target_normal_local=[0, 0, 1], distance_tolerance=.002)])
    camera = Camera.from_look_at('front', position=(.12, -.4, .2), target=(0, 0, .02),
                                 width=40, height=40, fov_y_degrees=40)
    render = render_meshes(build_scene_meshes(scene), camera)
    reference = {'front': LoadedViewData(camera, render.mask,
        part_masks={name: render.part_mask(name) for name in scene.parts})}
    return scene, reference


def test_spatial_contract_survives_scene_and_report_roundtrip(tmp_path):
    scene, reference = fixture()
    scene.save(tmp_path/'scene.json')
    loaded = SceneGraph.load(tmp_path/'scene.json')
    assert loaded.spatial_constraints == scene.spatial_constraints
    loaded.spatial_constraints[0]['name'] = 'changed'
    assert scene.spatial_constraints[0]['name'] == 'on_floor'
    report = evaluate_scene(scene, reference, capture=False).report
    assert report.spatial['status'] == 'passed'
    assert EvaluationReport.from_dict(report.to_dict()).spatial == report.spatial


def test_geometry_gates_reject_floating_and_missing_spatial_evidence(tmp_path):
    scene, reference = fixture()
    scene.set_parameter('object', 'transform.position.z', .06)
    report = evaluate_scene(scene, reference, capture=False).report
    controller = GeometryAgentController(scene, reference, run_dir=tmp_path)
    assert 'spatial_constraints_not_passed' in controller._hard_violations(scene, report)
    assert not controller._acceptance(scene, report)['passed']
    allowed, reason = controller._judge(report, report,
        controller._hard_violations(scene, report), .8, .99)
    assert not allowed and 'spatial' in reason
    report.spatial = {}
    assert 'spatial_constraints_not_passed' in controller._hard_violations(scene, report)


def test_layout_repairs_floating_object_against_reference(tmp_path):
    scene, reference = fixture()
    original = scene.to_dict()
    scene.set_parameter('object', 'transform.position.z', .06)
    result = optimize_layout(scene, reference, out_dir=tmp_path/'layout', max_evaluations=50,
                             config=ControllerConfig(min_view_iou=.85))
    assert result['status'] == 'passed'
    assert result['spatial']['status'] == 'passed'
    repaired = SceneGraph.load(result['scene'])
    assert repaired.part('object').get_value('transform.position.z') <= .022
    assert scene.part('object').get_value('transform.position.z') == .06
    for name in scene.parts:
        assert repaired.part(name).parameters == original['parts'][name]['parameters']
    assert repaired.part('floor').transform == scene.part('floor').transform
    assert result['evaluations'] <= 50
    assert json.loads((tmp_path/'layout/layout_result.json').read_text())['status'] == 'passed'


def test_layout_failure_never_reports_success_and_respects_budget(tmp_path):
    scene, reference = fixture()
    scene.set_parameter('object', 'transform.position.z', .06)
    scene.part('object').parameter_bounds['transform.position.z'] = [.04, .07]
    result = optimize_layout(scene, reference, out_dir=tmp_path/'layout', max_evaluations=12)
    assert result['status'] == 'failed'
    assert not result['acceptance']['passed']
    assert result['evaluations'] <= 12
    with pytest.raises(ValueError, match='new or empty'):
        optimize_layout(scene, reference, out_dir=tmp_path/'layout')


def test_local_normals_follow_rotation_and_nonuniform_scale():
    scene, _ = fixture()
    scene.part('object').transform['rotation_euler_deg'] = [0, 15, 0]
    scene.part('object').transform['scale'] = [1, 2, 1]
    report = audit_scene_spatial(scene, build_scene_meshes(scene))
    assert report['status'] == 'failed'
    assert report['constraints'][0]['angle_deg'] == pytest.approx(15)
    assert report['constraints'][0]['status'] != 'unresolved'


def test_joint_layout_moves_two_objects_and_preserves_fixed_camera(tmp_path):
    scene, reference = fixture()
    left = scene.part('object')
    left.transform['position'][0] = -.04
    left.modifiable_parameters = ['transform.position.x']
    left.parameter_bounds = {'transform.position.x': [-.07, -.025]}
    right = left.clone()
    right.id = 'right'
    right.transform['position'][0] = .04
    right.parameter_bounds = {'transform.position.x': [.025, .07]}
    scene.add_part(right)
    scene.spatial_constraints.append(dict(name='separation', type='clearance_along_axis',
        source='right', target='object', axis_world=[1, 0, 0], min_clearance=.015))
    camera = reference['front'].camera
    camera_before = camera.to_dict()
    render = render_meshes(build_scene_meshes(scene), camera)
    reference = {'front': LoadedViewData(camera, render.mask,
        part_masks={name: render.part_mask(name) for name in scene.parts})}
    scene.set_parameter('object', 'transform.position.x', -.065)
    scene.set_parameter('right', 'transform.position.x', .065)
    before = evaluate_scene(scene, reference, capture=False).report.metrics['part_iou_mean']
    result = optimize_layout(scene, reference, out_dir=tmp_path/'joint', max_evaluations=90)
    assert result['status'] == 'passed'
    repaired = SceneGraph.load(result['scene'])
    after = EvaluationReport.load(result['report']).metrics['part_iou_mean']
    assert after > before + .1
    assert abs(repaired.part('object').get_value('transform.position.x') + .04) < .012
    assert abs(repaired.part('right').get_value('transform.position.x') - .04) < .012
    assert len(result['variables']) == 2
    assert camera.to_dict() == camera_before
