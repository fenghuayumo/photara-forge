import json
import numpy as np
import pytest
from photara_forge.agent.visual_loop import apply_actions, run_visual_alignment
from photara_forge.datasets.fixtures import make_mug_scene, create_reference_bundle, make_reference_cameras


def test_visual_action_permissions_and_atomicity():
    scene=make_mug_scene()
    with pytest.raises(ValueError):
        apply_actions(scene,[dict(part_id='body',parameter='wall_thickness',value=.001)])
    assert scene.part('body').parameters['wall_thickness']==.004
    with pytest.raises(ValueError):
        apply_actions(scene,[dict(part_id='body',parameter='outer_radius',value=float('nan'))])


def test_multiview_failure_recovery_and_done_gate(tmp_path):
    scene=make_mug_scene(); scene.save(tmp_path/'scene.json')
    create_reference_bundle(scene,make_reference_cameras(32,32),tmp_path/'reference')
    requests=[]
    def review(request):
        requests.append(request)
        if len(requests)==1:
            return dict(diagnosis='bad action',done=False,actions=[dict(part_id='body',parameter='outer_radius',value=99)])
        return dict(diagnosis='all views inspected',done=True,actions=[])
    result=run_visual_alignment(tmp_path/'scene.json',tmp_path/'reference'/'bundle.json',tmp_path/'run',
        rounds=2,resolution=32,review=review)
    assert len(requests)==2
    assert len(requests[0]['images'])==9
    assert not result['history'][0]['accepted']
    assert result['visual_approved']
    assert all('render' in i for i in result['images'])
    assert (tmp_path/'run'/'final_scene.json').exists()
    assert json.loads((tmp_path/'run'/'final_scene.json').read_text())['parts']==scene.to_dict()['parts']


def test_external_backend_receives_images_and_writes_response(tmp_path):
    import sys
    scene=make_mug_scene();scene.save(tmp_path/'scene.json')
    create_reference_bundle(scene,make_reference_cameras(16,16),tmp_path/'reference')
    backend=tmp_path/'backend.py'
    backend.write_text('import json,sys\nfrom pathlib import Path\nr=json.loads(Path(sys.argv[1]).read_text())\nassert all(Path(i["render"]).is_file() for i in r["images"])\nPath(sys.argv[2]).write_text(json.dumps(dict(diagnosis="transport test only",done=True,actions=[])))\n')
    result=run_visual_alignment(tmp_path/'scene.json',tmp_path/'reference'/'bundle.json',tmp_path/'run',
        command=[sys.executable,str(backend)],rounds=1,resolution=32)
    assert result['visual_approved']
    assert (tmp_path/'run'/'round_000'/'backend.log').exists()
