import json
import pytest

from photara_forge.agent.construction import apply_modeling_operations
from photara_forge.agent.modeling_skill import modeling_context
from photara_forge.agent.visual_loop import run_visual_alignment
from photara_forge.datasets.fixtures import make_mug_scene, create_reference_bundle, make_reference_cameras


def test_skill_contract_is_loaded():
    skill = modeling_context()
    assert len(skill['sha256']) == 64
    assert 'replace_part' in skill['operations']
    assert 'lathe' in skill['families']


def test_atomic_construction_and_protected_replacement():
    scene = make_mug_scene()
    before = scene.to_dict()
    add = dict(operation='add_part', part=dict(id='stem', semantic_type='tube',
               parameters=dict(path=[[0,0,0],[0,0,.1],[.02,0,.12]],radius=.003)))
    candidate = apply_modeling_operations(scene, [add])
    assert 'stem' in candidate.parts
    assert scene.to_dict() == before
    with pytest.raises(ValueError):
        apply_modeling_operations(scene, [add, add])
    assert scene.to_dict() == before
    scene.part('body').protected_parameters = ['wall_thickness']
    with pytest.raises(ValueError, match='protected'):
        apply_modeling_operations(scene, [dict(operation='replace_part',part_id='body',
                                  semantic_type='sphere',parameters=dict(radius=.04))])
    with pytest.raises(ValueError):
        apply_modeling_operations(scene, [dict(operation='add_part',part=dict(id='bad',
                                  semantic_type='sphere',parameters=dict(subdivisions=20)))])


def test_missing_part_plan_is_evaluated_replayed_and_reviewed(tmp_path):
    truth = make_mug_scene()
    initial = truth.clone()
    del initial.parts['handle']
    initial.save(tmp_path/'scene.json')
    create_reference_bundle(truth, make_reference_cameras(32,32), tmp_path/'ref')
    requests = []
    handle = truth.part('handle').to_dict()
    part = {key: handle[key] for key in ['id','semantic_type','parameters','transform']}

    def review(request):
        requests.append(request)
        assert request['modeling_skill']['sha256'] == modeling_context()['sha256']
        if len(requests) == 1:
            return dict(diagnosis='missing handle in reference views',done=False,
                        plan=dict(stage='parts_and_connections',rationale='restore evidenced loop',
                                  evidence=['front: missing handle']),
                        operations=[dict(operation='add_part',part=part)])
        return dict(diagnosis='reviewed all views',done=True,actions=[])

    result = run_visual_alignment(tmp_path/'scene.json',tmp_path/'ref'/'bundle.json',tmp_path/'run',
                                  rounds=2,resolution=32,review=review)
    assert result['history'][0]['accepted']
    assert 'handle' in json.loads((tmp_path/'run'/'final_scene.json').read_text())['parts']
    assert result['visual_approved']
    assert (tmp_path/'run'/'round_000'/'candidate_report.json').exists()
    assert requests[0]['images'][0]['camera'] == requests[1]['images'][0]['camera']


def test_profile_replacement_and_late_failure_leave_original_unchanged():
    scene = make_mug_scene()
    add = dict(operation='add_part', part=dict(id='vase', semantic_type='cylinder',
                                             parameters=dict(radius=.02,height=.1)))
    scene = apply_modeling_operations(scene, [add])
    before = scene.to_dict()
    replace = dict(operation='replace_part',part_id='vase',semantic_type='lathe',
                   parameters=dict(profile=[[0,0],[.02,0],[.03,.1],[0,.1]]))
    candidate = apply_modeling_operations(scene, [replace])
    assert candidate.part('vase').semantic_type == 'lathe'
    assert candidate.part('vase').transform == scene.part('vase').transform
    assert scene.to_dict() == before
    with pytest.raises(ValueError):
        apply_modeling_operations(scene, [replace,dict(operation='execute_python',code='pass')])
    assert scene.to_dict() == before
