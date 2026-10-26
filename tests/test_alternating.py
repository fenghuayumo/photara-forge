import json

import pytest

from photara_forge.agent.alternating import AlternatingConfig, align_alternating
from photara_forge.agent.controller import ControllerConfig
from photara_forge.evaluator.report import evaluate_scene
from photara_forge.reference.bundle import LoadedViewData
from photara_forge.reference.camera import Camera
from photara_forge.renderer.software import render_meshes
from photara_forge.scene.geometry import build_scene_meshes
from photara_forge.scene.graph import PartNode, SceneGraph


def fixture():
    target = SceneGraph('alternating', {
        'floor': PartNode('floor', 'box', parameters={'extents': [.2, .15, .01]},
                         transform={'position': [0, 0, -.005]}),
        'object': PartNode('object', 'cylinder',
            parameters={'radius': .035, 'height': .06, 'sections': 16},
            transform={'position': [0, 0, .03]},
            modifiable_parameters=['radius', 'transform.position.x'],
            protected_parameters=['height'],
            parameter_bounds={'radius': [.02, .045], 'transform.position.x': [-.04, .04]}),
    }, spatial_constraints=[dict(name='on_floor', type='supported_by_plane',
        source='object', target='floor', source_normal_local=[0, 0, -1],
        target_normal_local=[0, 0, 1], distance_tolerance=.001)])
    camera = Camera.from_look_at('front', position=(.1, -.4, .18), target=(0, 0, .03),
                                width=40, height=40, fov_y_degrees=40)
    render = render_meshes(build_scene_meshes(target), camera)
    reference = {'front': LoadedViewData(camera, render.mask,
        part_masks={name: render.part_mask(name) for name in target.parts})}
    initial = target.clone()
    initial.set_parameter('object', 'radius', .023)
    initial.set_parameter('object', 'transform.position.x', .022)
    return initial, target, reference


def test_alternation_improves_both_blocks_and_preserves_policies(tmp_path):
    scene, _, reference = fixture()
    before = scene.to_dict()
    camera_before = reference['front'].camera.to_dict()
    result = align_alternating(scene, reference, out_dir=tmp_path/'run',
        config=AlternatingConfig(rounds=3, layout_evaluations=40, shape_evaluations=40))
    assert result['status'] == 'passed'
    assert result['image_score'] > result['initial_score'] + .05
    assert {h['stage'] for h in result['history'] if h['accepted']} == {'shape', 'layout'}
    final = SceneGraph.load(result['scene'])
    assert abs(final.part('object').get_value('radius')-.035) < .006
    assert abs(final.part('object').get_value('transform.position.x')) < .008
    assert scene.to_dict() == before
    assert reference['front'].camera.to_dict() == camera_before
    assert final.spatial_constraints == scene.spatial_constraints
    assert final.part('floor').to_dict() == scene.part('floor').to_dict()
    for name, part in final.parts.items():
        original = scene.part(name)
        assert part.modifiable_parameters == original.modifiable_parameters
        assert part.protected_parameters == original.protected_parameters
        assert part.parameter_bounds == original.parameter_bounds
    assert final.part('object').get_value('height') == .06
    for entry in result['history']:
        parent = SceneGraph.load(tmp_path/'run/checkpoints'/f"{entry['parent_checkpoint']:04d}_scene.json")
        proposal = SceneGraph.load(entry['directory']+'/proposal/scene.json')
        if entry['stage'] == 'layout':
            assert proposal.part('object').parameters == parent.part('object').parameters
        else:
            assert proposal.part('object').transform == parent.part('object').transform
            repaired = SceneGraph.load(entry['directory']+'/layout_repair/scene.json')
            assert repaired.part('object').parameters == proposal.part('object').parameters
    # One layout block and two shape+layout blocks per round plus scene gates.
    assert result['evaluations'] <= 1+3*(40+40+40+2)
    assert json.loads((tmp_path/'run/alternating_result.json').read_text())['acceptance']['passed']


def coupled_fixture():
    initial, target, _ = fixture()
    for scene in (initial, target):
        part = scene.part('object')
        part.parameters['radius'] = .035
        part.modifiable_parameters = ['height', 'transform.position.z']
        part.protected_parameters = ['radius']
        part.parameter_bounds = {'height': [.03, .08], 'transform.position.z': [.015, .05]}
    initial.part('object').parameters['height'] = .04
    initial.part('object').transform['position'] = [0, 0, .02]
    camera = Camera.from_look_at('front', position=(.1, -.4, .18), target=(0, 0, .03),
                                 width=40, height=40, fov_y_degrees=40)
    render = render_meshes(build_scene_meshes(target), camera)
    reference = {'front': LoadedViewData(camera, render.mask,
        part_masks={name: render.part_mask(name) for name in target.parts})}
    return initial, target, reference


def fake_block(reference, *, fail_repair=False):
    def search(seed, unused_reference, *, out_dir, parameter_scope, **kwargs):
        candidate = seed.clone()
        if parameter_scope == 'shape':
            candidate.set_parameter('object', 'height', .06)
        elif candidate.part('object').get_value('height') == .06 and not fail_repair:
            candidate.set_parameter('object', 'transform.position.z', .03)
        path = out_dir/'scene.json'
        candidate.save(path)
        report = evaluate_scene(candidate, reference, capture=False).report
        report.save(out_dir/'report.json')
        return {'scene': str(path), 'evaluations': 1,
                'status': 'passed' if report.spatial['status'] == 'passed' else 'failed'}
    return search


def test_shape_and_layout_repair_commit_as_one_candidate(tmp_path, monkeypatch):
    initial, _, reference = coupled_fixture()
    monkeypatch.setattr('photara_forge.agent.alternating.optimize_parameter_block', fake_block(reference))
    result = align_alternating(initial, reference, out_dir=tmp_path/'run',
        config=AlternatingConfig(rounds=1), acceptance_config=ControllerConfig(min_view_iou=.98))
    raw = SceneGraph.load(tmp_path/'run/rounds/001/shape/proposal/scene.json')
    assert evaluate_scene(raw, reference, capture=False).report.spatial['status'] == 'failed'
    assert result['status'] == 'passed'
    assert result['history'][-1]['accepted']
    final = SceneGraph.load(result['scene'])
    assert final.part('object').get_value('height') == .06
    assert final.part('object').get_value('transform.position.z') == .03
    assert result['spatial']['status'] == 'passed'


def test_rendered_height_and_contact_refinement(tmp_path):
    initial, _, reference = coupled_fixture()
    result = align_alternating(initial, reference, out_dir=tmp_path/'coupled',
        config=AlternatingConfig(rounds=3, shape_evaluations=45, layout_evaluations=45))
    final = SceneGraph.load(result['scene'])
    assert result['image_score'] > result['initial_score'] + .01
    assert final.part('object').get_value('height') > .045
    assert result['spatial']['status'] == 'passed'
    assert abs(final.part('object').get_value('transform.position.z')
               - final.part('object').get_value('height')/2) <= .001


def test_failed_contact_repair_rolls_back_and_stops_after_patience(tmp_path, monkeypatch):
    initial, _, reference = coupled_fixture()
    monkeypatch.setattr('photara_forge.agent.alternating.optimize_parameter_block',
                        fake_block(reference, fail_repair=True))
    result = align_alternating(initial, reference, out_dir=tmp_path/'run',
        config=AlternatingConfig(rounds=5, patience=1),
        acceptance_config=ControllerConfig(min_view_iou=.999))
    assert result['status'] == 'failed'
    assert result['stop_reason'] == 'no_improvement'
    assert result['rounds_run'] == 1
    assert result['accepted_count'] == 0
    assert SceneGraph.load(result['scene']).to_dict() == initial.to_dict()
    assert not result['history'][-1]['accepted']
    assert 'spatial_constraints_not_passed' in result['history'][-1]['violations']


def test_shape_only_fallback_and_invalid_configuration(tmp_path):
    scene, _, reference = fixture()
    scene.part('object').transform['position'][0] = 0
    scene.part('object').modifiable_parameters = ['radius']
    result = align_alternating(scene, reference, out_dir=tmp_path/'shape',
        config=AlternatingConfig(rounds=1, shape_evaluations=35))
    assert result['status'] == 'passed'
    assert result['available_scopes'] == ['shape']
    assert all(h['stage'] == 'shape' for h in result['history'])
    assert SceneGraph.load(result['scene']).part('object').transform == scene.part('object').transform
    with pytest.raises(ValueError, match='new or empty'):
        align_alternating(scene, reference, out_dir=tmp_path/'shape')
    with pytest.raises(ValueError, match='rounds'):
        align_alternating(scene, reference, out_dir=tmp_path/'invalid',
                           config=AlternatingConfig(rounds=0))
    assert not (tmp_path/'invalid').exists()


def test_block_failure_is_recorded_without_losing_best_scene(tmp_path, monkeypatch):
    scene, target, reference = fixture()
    scene = target.clone()
    def broken_search(*args, **kwargs):
        raise RuntimeError('simulated stage failure')
    monkeypatch.setattr('photara_forge.agent.alternating.optimize_parameter_block', broken_search)
    result = align_alternating(scene, reference, out_dir=tmp_path/'run',
        config=AlternatingConfig(rounds=2, patience=1))
    assert result['status'] == 'passed'  # Original scene already matches.
    assert result['accepted_count'] == 0
    assert all(h['execution_status'] == 'failed' for h in result['history'])
    assert SceneGraph.load(result['scene']).to_dict() == scene.to_dict()
    assert (tmp_path/'run/alternating_result.json').exists()


def test_cli_status_and_reference_frame_validation(tmp_path, capsys):
    from photara_forge.cli import main
    from photara_forge.datasets.fixtures import create_reference_bundle
    from photara_forge.pipeline import align_reference_alternating
    _, target, reference = fixture()
    create_reference_bundle(target, {'front': reference['front'].camera}, tmp_path/'ref')
    scene_path = target.save(tmp_path/'scene.json')
    bundle_path = tmp_path/'ref/bundle.json'
    args = ['alternating-align', '--scene', str(scene_path), '--reference', str(bundle_path),
            '--out', str(tmp_path/'pass'), '--rounds', '1',
            '--layout-evaluations', '1', '--shape-evaluations', '1']
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'passed'
    target.spatial_constraints[0]['target'] = 'missing'
    target.save(scene_path)
    args[args.index('--out')+1] = str(tmp_path/'fail')
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)['status'] == 'failed'
    target.units = 'mm'
    target.save(scene_path)
    with pytest.raises(ValueError, match='units'):
        align_reference_alternating(scene_path, bundle_path, tmp_path/'invalid')
    assert not (tmp_path/'invalid').exists()
