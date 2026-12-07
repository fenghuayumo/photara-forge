import pytest
from photara_forge.workflow import unresolved_model_review


def test_unresolved_review_requires_evidence_and_does_not_claim_done():
    response = {'done': False, 'needs_review': True,
                'unresolved_evidence': ['Projected profile remains narrower than reference']}
    assert unresolved_model_review(response)
    assert not unresolved_model_review({'done': False})
    with pytest.raises(ValueError, match='done=false'):
        unresolved_model_review({**response, 'done': True})
    with pytest.raises(ValueError, match='evidence'):
        unresolved_model_review({**response, 'unresolved_evidence': []})
    with pytest.raises(ValueError, match='edits'):
        unresolved_model_review({**response, 'actions': [{'value': .2}]})


def test_model_stop_retains_failed_numeric_acceptance(tmp_path, monkeypatch):
    from PIL import Image
    from photara_forge.workflow import SerialWorkflow, write
    from photara_forge.scene.graph import SceneGraph, PartNode
    from photara_forge.reference.camera import Camera
    from photara_forge.datasets.fixtures import create_reference_bundle
    target = SceneGraph('target', {'item': PartNode('item', 'box', {'extents': [.1]*3})})
    initial = target.clone()
    initial.part('item').parameters['extents'] = [.04]*3
    camera = Camera.from_look_at('front', [0, -1, .3], [0, 0, 0], width=24, height=24)
    reference = tmp_path/'reference'
    create_reference_bundle(target, {'front': camera}, reference)
    Image.new('RGB', (24, 24)).save(tmp_path/'input.png')
    write(tmp_path/'config.json', {'image': 'input.png', 'description': 'A single object',
                                 'inspection_resolution': 24})
    workflow = SerialWorkflow(tmp_path/'config.json', tmp_path/'run')
    workflow.context['perception'] = {'bundle': str(reference/'bundle.json')}
    def agent(directory, task, payload):
        if task == 'model_object':
            return {'scene': initial.to_dict()}
        return {'diagnosis': 'Profile remains unresolved', 'done': False,
                'needs_review': True, 'unresolved_evidence': ['Target silhouette is larger']}
    monkeypatch.setattr(workflow, 'agent', agent)
    result = workflow.model_object({'id': 'item'}, tmp_path/'model')
    assert result['status'] == 'needs_review'
    assert result['reason'] == 'agent_review_unresolved'
    assert result['acceptance']['passed'] is False
