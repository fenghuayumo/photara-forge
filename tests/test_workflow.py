import copy
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from photara_forge.workflow import (
    SerialWorkflow, STAGES, approval, read, run_workflow, validate_inventory, write,
)
from photara_forge.agent.controller import ControllerConfig
from photara_forge.agent.assembly_layout import move_assembly, optimize_assemblies
from photara_forge.reference.bundle import LoadedViewData
from photara_forge.reference.camera import Camera
from photara_forge.renderer.software import render_meshes
from photara_forge.scene.geometry import build_scene_meshes
from photara_forge.scene.graph import SceneGraph, PartNode


def config(tmp_path):
    Image.new('RGB', (32, 32)).save(tmp_path/'photo.png')
    path = tmp_path/'config.json'
    write(path, dict(image='photo.png', description='A cabinet on a floor',
                     requirements=[dict(id='doors', description='Preserve two doors')]))
    return path


def inventory():
    return dict(assumptions=['Scale inferred'], objects=[dict(id='cabinet', label='cabinet',
        prompt='cabinet', evidence=['Two visible doors'], requires_support=True,
        support_morphology='Four feet', surfaces=[dict(id='paint', category='painted_metal',
        object_label='painted panels', confidence=.8, evidence=['Opaque blue coating'],
        alternatives=['plastic'])])])


def test_handoff_resume_failure_and_checkpoint_integrity(tmp_path, monkeypatch):
    path = config(tmp_path)
    out = tmp_path/'run'
    result = run_workflow(path, out)
    assert result['status'] == 'awaiting_agent'
    packet = read(result['stage']['request'])
    assert packet['requirements'][0]['id'] == 'doors'
    assert Path(packet['image']).is_file()
    write(result['stage']['response'], dict(inventory=inventory()))
    calls = []

    def failed_perception(self, directory):
        calls.append(directory)
        write(directory/'evidence.json', {'error': 'no mask'})
        return dict(status='needs_review', reason='no mask')

    monkeypatch.setattr(SerialWorkflow, 'stage_perception', failed_perception)
    result = run_workflow(path, out, resume=True)
    assert result['status'] == 'needs_review' and result['current_stage'] == 'perception'
    state = read(out/'workflow.json')
    assert list(state['stages']) == ['interpretation', 'perception']
    assert state['stages']['interpretation']['status'] == 'passed'
    run_workflow(path, out, resume=True)
    assert calls[0] != calls[1]
    assert (calls[0]/'evidence.json').exists()
    checkpoint = Path(state['stages']['interpretation']['directory'])/'inventory.json'
    write(checkpoint, {'objects': []})
    with pytest.raises(ValueError, match='checkpoint modified'):
        run_workflow(path, out, resume=True)


def test_serial_order_retry_invalidates_downstream_and_retains_assets(tmp_path, monkeypatch):
    path = config(tmp_path)
    calls = []
    for name in STAGES:
        def handler(self, directory, name=name):
            assert list(self.context) == list(STAGES[:STAGES.index(name)])
            calls.append(name)
            write(directory/'asset.json', {'stage': name})
            return dict(status='passed', asset=str(directory/'asset.json'))
        monkeypatch.setattr(SerialWorkflow, 'stage_'+name, handler)
    out = tmp_path/'run'
    assert run_workflow(path, out)['status'] == 'passed'
    assert calls == list(STAGES)
    old = read(out/'workflow.json')['stages']['layout']['directory']
    run_workflow(path, out, resume=True)
    assert calls == list(STAGES)
    run_workflow(path, out, resume=True, retry_from='layout')
    assert calls[len(STAGES):] == list(STAGES[STAGES.index('layout'):])
    assert (Path(old)/'asset.json').exists()
    changed = read(path)
    changed['description'] = 'Different task'
    write(path, changed)
    with pytest.raises(ValueError, match='inputs changed'):
        run_workflow(path, out, resume=True)


def test_inventory_and_review_cannot_silently_omit_evidence():
    assert validate_inventory(inventory())
    malformed = inventory()
    malformed['objects'][0]['surfaces'][0]['confidence'] = float('nan')
    with pytest.raises(ValueError, match='confidence'):
        validate_inventory(malformed)
    malformed = inventory()
    malformed['objects'][0]['surfaces'] *= 2
    with pytest.raises(ValueError, match='surface IDs'):
        validate_inventory(malformed)
    with pytest.raises(ValueError, match='evidence'):
        approval(dict(approved=True, checks={}), ['support_inventory_complete'])
    assert not approval(dict(approved=True, checks={'geometry': dict(passed=False,
        evidence=['Gap remains'])}), ['geometry'])['passed']


def test_material_lighting_chain_does_not_reinitialize_or_change_bindings(tmp_path, monkeypatch):
    from photara_forge.appearance import optimize
    workflow = SerialWorkflow(config(tmp_path), tmp_path/'run')
    assembly = dict(config=dict(reference='photo.png', parts=[], spatial_constraints=[],
        required_supports=['cabinet']), priors=[{'id': 'paint'}], material_parameters=[],
        lighting_parameters=[dict(kind='world', property='Strength', bounds=[0, 1], values=[.3])])
    workflow.context = dict(assembly=assembly, geometry={'blend': 'geometry.blend', 'config': assembly['config']})
    configs = []
    def appearance(path, out, **kwargs):
        configs.append(read(path))
        return dict(status='unchanged')
    monkeypatch.setattr(optimize, 'run_appearance', appearance)
    materials = workflow.stage_materials(tmp_path/'materials')
    workflow.context['materials'] = materials
    lighting = workflow.stage_lighting(tmp_path/'lighting')
    assert configs[0]['blend'] == 'geometry.blend'
    assert configs[0]['material_priors'] == assembly['priors']
    assert configs[1]['blend'] == materials['blend']
    assert 'material_priors' not in configs[1]
    assert configs[1]['required_supports'] == ['cabinet']
    assert lighting['search_status'] == 'unchanged'
    assembly['lighting_parameters'] = [dict(kind='material')]
    with pytest.raises(ValueError, match='separate'):
        workflow.stage_lighting(tmp_path/'bad')


def test_object_reference_keeps_camera_text_and_only_selected_mask(tmp_path):
    from photara_forge.datasets.fixtures import create_reference_bundle, make_mug_scene, make_reference_cameras
    workflow = SerialWorkflow(config(tmp_path), tmp_path/'run')
    reference = tmp_path/'reference'
    create_reference_bundle(make_mug_scene(), make_reference_cameras(24, 24), reference)
    bundle = read(reference/'bundle.json')
    bundle['text_spec'] = dict(description='Keep the handle', requirements=[{'id': 'handle'}])
    write(reference/'bundle.json', bundle)
    workflow.context['perception'] = {'bundle': str(reference/'bundle.json')}
    obj = {'id': 'body'}
    selected = read(workflow.object_reference(obj, tmp_path/'object'))
    for before, after in zip(bundle['views'], selected['views']):
        assert before['camera'] == after['camera']
        assert Path(after['mask_path']).name == Path(before['part_mask_paths']['body']).name
        assert after['part_mask_paths'] == {}
        assert Path(after['mask_path']).is_file()
    assert selected['text_spec']['requirements'] == [{'id': 'handle'}]


def test_rigid_assembly_preserves_local_geometry_and_layout_gates(tmp_path):
    from scipy.spatial.transform import Rotation
    scene = SceneGraph('assembly', parts={
        'a': PartNode('a', 'box', parameters={'extents': [.3, .3, .3]}, transform={'position': [-.3, 0, .15]}),
        'b': PartNode('b', 'box', parameters={'extents': [.3, .3, .3]}, transform={'position': [.3, 0, .15]}),
    })
    original = scene.to_dict()
    moved = move_assembly(scene, ['a', 'b'], np.array([1, 2, 3]), 35.)
    expected = Rotation.from_euler('z', 35, degrees=True).apply([.6, 0, 0])
    np.testing.assert_allclose(np.array(moved.part('b').transform['position'])-
                               moved.part('a').transform['position'], expected, atol=1e-12)
    assert scene.to_dict() == original
    assert moved.part('a').parameters == scene.part('a').parameters
    camera = Camera.from_look_at('front', [0, -3, 1], [0, 0, .15], width=32, height=32)
    render = render_meshes(build_scene_meshes(scene), camera)
    reference = {'front': LoadedViewData(camera, render.mask, part_masks={'object': render.mask})}
    result = optimize_assemblies(scene, reference, [dict(id='object', parts=['a', 'b'], bounds={})],
        tmp_path/'layout', config=ControllerConfig(), max_evaluations=1)
    assert result['status'] == 'passed'
    assert result['acceptance']['assembly_iou']['front:object'] == 1.
    with pytest.raises(ValueError, match='every part'):
        optimize_assemblies(scene, reference, [dict(id='object', parts=['a'], bounds={})],
            tmp_path/'missing', config=ControllerConfig())


def test_actual_blender_part_gate_blocks_missing_coverage_and_bad_internal_features(tmp_path):
    workflow = SerialWorkflow(config(tmp_path), tmp_path/'run')
    report = dict(spatial=dict(status='passed', support_coverage={'status': 'failed'}),
        parts=[dict(name='cabinet', geometry={'silhouette': {'iou': .99}, 'status': 'failed'})])
    failures = workflow.part_gate(report)
    assert len(failures) == 2


def test_complete_native_object_loop_can_wait_and_resume_with_text(tmp_path):
    from photara_forge.datasets.fixtures import create_reference_bundle, make_mug_scene, make_reference_cameras
    from photara_forge.workflow import AwaitingAgent
    scene = make_mug_scene()
    # One object includes the entire mug; use the full mask as its instance mask.
    reference = tmp_path/'reference'
    create_reference_bundle(scene, make_reference_cameras(24, 24), reference)
    bundle = read(reference/'bundle.json')
    for view in bundle['views']:
        view['part_mask_paths']['mug'] = view['mask_path']
    write(reference/'bundle.json', bundle)
    workflow = SerialWorkflow(config(tmp_path), tmp_path/'run')
    workflow.context['perception'] = {'bundle': str(reference/'bundle.json')}
    obj = dict(id='mug', label='mug')
    directory = tmp_path/'object'
    with pytest.raises(AwaitingAgent) as pending:
        workflow.model_object(obj, directory)
    write(pending.value.response, {'scene': scene.to_dict()})
    with pytest.raises(AwaitingAgent) as pending:
        workflow.model_object(obj, directory)
    request = read(pending.value.request)
    assert request['requirements'][0]['id'] == 'doors'
    assert len(request['images']) == 9
    assert request['acceptance']['passed']
    write(pending.value.response, dict(diagnosis='All views inspected', done=True))
    result = workflow.model_object(obj, directory)
    assert result['status'] == 'passed'


def test_all_stage_handlers_chain_native_geometry_with_mocked_heavy_services(tmp_path, monkeypatch):
    """Real modeling/layout/state machine; fake perception/Blender and visual decisions."""
    import shutil
    from photara_forge.datasets.fixtures import create_reference_bundle
    from photara_forge.reference import photo
    from photara_forge.blender_backend import exporter, workflow_scene
    from photara_forge.appearance import parts, optimize
    from photara_forge.scene.spatial import audit_spatial_constraints

    scene = SceneGraph('room', parts={
        'floor': PartNode('floor', 'box', parameters={'extents': [2., 2., .1]}, transform={'position': [0,0,-.05]}),
        'cabinet': PartNode('cabinet', 'box', parameters={'extents': [.15,.15,.3]}, transform={'position': [0,0,.15]}),
    })
    camera = Camera.from_look_at('front', [1,-4,3], [0,0,.1], width=48, height=48)
    reference = tmp_path/'source'
    create_reference_bundle(scene, {'front':camera}, reference)
    path = config(tmp_path)
    settings = read(path)
    settings.update(perception={'prompt':'room', 'moge_checkpoint':'test'},
                    tolerances={'min_view_iou':.8}, inspection_resolution=32,
                    layout={'max_evaluations':1}, model_rounds=2)
    write(path, settings)
    calls = []
    inv = inventory()
    inv['objects'][0]['support_morphology'] = 'Cabinet base resting on floor'
    inv['objects'].append(dict(id='floor', label='floor', prompt='floor', evidence=['Ground surface'],
        requires_support=False, support_morphology='Room ground plane', surfaces=[dict(
            id='floor_surface', category='concrete', object_label='floor surface',
            confidence=.7, evidence=['Matte floor'], alternatives=['stone'])]))
    rule = dict(name='cabinet_on_floor', type='supported_by_plane', source='cabinet', target='floor',
                source_normal_local=[0,0,-1], target_normal_local=[0,0,1], distance_tolerance=.001)

    def perception(image, out, **kwargs):
        assert kwargs['target_mode'] == 'part_union'
        shutil.copytree(reference, out)
        return {'bundle':str(out/'bundle.json')}
    monkeypatch.setattr(photo, 'prepare_photo_reference', perception)

    def agent(self, directory, task, payload):
        calls.append(task)
        if task == 'interpret_scene':
            return {'inventory':inv}
        if task == 'model_object':
            ident = payload['object']['id']
            component = SceneGraph('component_'+ident, parts={ident:scene.part(ident).clone()})
            return {'scene':component.to_dict()}
        if task == 'refine_object':
            return dict(diagnosis='Transport test only', done=True)
        if task == 'assemble_scene':
            return dict(groups=[dict(id=n, parts=[n], bounds={}) for n in scene.parts],
                spatial_constraints=[rule], required_supports=['cabinet'],
                surface_bindings={'paint':['cabinet'], 'floor_surface':['floor']},
                parts=[dict(name=n, objects=[n], no_internal_features=['Simple solid test fixture']) for n in scene.parts],
                material_parameters=[], lights=[],
                lighting_parameters=[dict(kind='world',property='Strength',bounds=[0,1],values=[.3])])
        required = payload.get('required_checks') or ['mask:cabinet','mask:floor','camera_scale_frame']
        return dict(approved=True, checks={n:dict(passed=True,evidence=['Test response only']) for n in required})
    monkeypatch.setattr(SerialWorkflow, 'agent', agent)

    def export(scene, cameras, out, **kwargs):
        out.mkdir(parents=True)
        (out/'scene.blend').write_bytes(b'test blend')
        return {'output_dir':str(out)}
    monkeypatch.setattr(exporter, 'export_for_blender', export)
    def prepare(blend, out, **kwargs):
        out.mkdir(parents=True)
        shutil.copy2(blend,out/'scene.blend')
        Image.new('RGB',(32,32)).save(out/'top.png')
        return dict(blend=str(out/'scene.blend'),top=str(out/'top.png'))
    monkeypatch.setattr(workflow_scene, 'prepare_workflow_scene', prepare)

    def evaluate(path, out, **kwargs):
        cfg = read(path)
        assert cfg['required_supports'] == ['cabinet']
        assert cfg['spatial_constraints'][0]['source_normal_world'] == [0,0,-1]
        out.mkdir(parents=True)
        vertices = {n:m.vertices.tolist() for n,m in build_scene_meshes(scene).items()}
        report = dict(parts=[dict(name=n, geometry=dict(silhouette={'iou':1.},status='unverified_internal_structure'))
                             for n in scene.parts], spatial=audit_spatial_constraints(vertices,
                             cfg['spatial_constraints'], required_supports=cfg['required_supports']))
        write(out/'receipt.json', {'world_geometry':vertices})
        write(out/'report.json', report)
        return report
    monkeypatch.setattr(parts, 'run_part_evaluation', evaluate)
    appearance_calls=[]
    def appearance(path, out, **kwargs):
        cfg=read(path)
        appearance_calls.append(cfg)
        # Exercise the real material validation/parameter generation contract.
        if cfg.get('material_priors'):
            from photara_forge.appearance.material_priors import normalize_material_priors
            assert len(normalize_material_priors(cfg['material_priors'])) == 2
        out.mkdir(parents=True)
        shutil.copy2(cfg['blend'],out/'final.blend')
        Image.new('RGB',(48,48)).save(out/'final.png')
        return {'status':'unchanged'}
    monkeypatch.setattr(optimize,'run_appearance',appearance)
    result=run_workflow(path,tmp_path/'run')
    assert result['status']=='passed', result
    assert calls[-1]=='review_final_scene'
    assert len(appearance_calls)==2
    assert Path(appearance_calls[1]['blend']).as_posix().endswith('materials/attempt_000/search/final.blend')
    assert 'material_priors' not in appearance_calls[1]
    assert run_workflow(path,tmp_path/'run',resume=True)['status']=='passed'


@pytest.mark.parametrize('last_edit', [False, True])
def test_object_done_or_final_edit_cannot_bypass_numeric_or_review_gate(tmp_path, monkeypatch, last_edit):
    from photara_forge.datasets.fixtures import create_reference_bundle, make_mug_scene, make_reference_cameras
    target = make_mug_scene()
    initial = target.clone()
    initial.part('body').parameters['outer_radius'] = .03
    reference = tmp_path/'reference'
    create_reference_bundle(target, make_reference_cameras(24,24), reference)
    bundle = read(reference/'bundle.json')
    for view in bundle['views']:
        view['part_mask_paths']['mug'] = view['mask_path']
    write(reference/'bundle.json', bundle)
    path = config(tmp_path)
    cfg = read(path)
    cfg['model_rounds'] = 1
    write(path,cfg)
    workflow = SerialWorkflow(path,tmp_path/'run')
    workflow.context['perception']={'bundle':str(reference/'bundle.json')}
    def agent(directory, task, payload):
        if task=='model_object':
            return {'scene':initial.to_dict()}
        if last_edit:
            return dict(diagnosis='Repair radius',done=False,actions=[dict(part_id='body',
                parameter='outer_radius',value=target.part('body').parameters['outer_radius'])])
        return dict(diagnosis='Incorrectly claimed done',done=True)
    monkeypatch.setattr(workflow,'agent',agent)
    result=workflow.model_object({'id':'mug'},tmp_path/'object')
    assert result['status']=='needs_review'
    if last_edit:
        assert result['history'][0]['accepted']
        assert result['reason']=='model_round_budget_without_final_review'
    else:
        assert not result['acceptance']['passed']


def test_contact_seed_moves_entire_assembly_without_distorting_parts(tmp_path):
    scene = SceneGraph('support', parts={
        'floor': PartNode('floor','box',parameters={'extents':[2.,2.,.1]},transform={'position':[0,0,-.05]}),
        'body': PartNode('body','box',parameters={'extents':[.3,.3,.4]},transform={'position':[0,0,.2]}),
        'handle': PartNode('handle','box',parameters={'extents':[.02,.02,.1]},transform={'position':[.16,0,.3]}),
    }, metadata={'required_supports':['body']}, spatial_constraints=[dict(name='body_on_floor',
        type='supported_by_plane',source='body',target='floor',source_normal_local=[0,0,-1],
        target_normal_local=[0,0,1],distance_tolerance=.0001)])
    import trimesh
    meshes=build_scene_meshes(scene)
    grouped={'floor':meshes['floor'],'cabinet':trimesh.util.concatenate([meshes['body'],meshes['handle']])}
    camera=Camera.from_look_at('front',[0,-4,2],[0,0,.1],width=48,height=48)
    render=render_meshes(grouped,camera)
    reference={'front':LoadedViewData(camera,render.mask,part_masks=render.part_masks)}
    floating=move_assembly(scene,['body','handle'],np.array([0,0,.1]),0)
    result=optimize_assemblies(floating,reference,[dict(id='floor',parts=['floor'],bounds={}),
        dict(id='cabinet',parts=['body','handle'],bounds={'z':[-.2,.2]})],tmp_path/'layout',
        config=ControllerConfig(),max_evaluations=2)
    assert result['status']=='passed'
    repaired=SceneGraph.load(result['scene'])
    np.testing.assert_allclose(repaired.part('body').transform['position'],[0,0,.2],atol=1e-12)
    np.testing.assert_allclose(np.array(repaired.part('handle').transform['position'])-
        repaired.part('body').transform['position'],[.16,0,.1],atol=1e-12)


def test_scene_preparation_generates_compilable_blender_script_and_retains_logs(tmp_path, monkeypatch):
    import types
    from photara_forge.blender_backend import workflow_scene
    monkeypatch.setattr(workflow_scene,'find_blender_executable',lambda value:'test-blender')
    def run(argv, **kwargs):
        script=Path(argv[argv.index('--python')+1])
        compile(script.read_text(),str(script),'exec')
        assert '--python-exit-code' in argv
        request=read(argv[-1])
        Path(request['blend']).write_bytes(b'transport test')
        Image.new('RGB',(32,32)).save(request['top'])
        return types.SimpleNamespace(returncode=0,stdout='prepared',stderr='')
    monkeypatch.setattr(workflow_scene.subprocess,'run',run)
    result=workflow_scene.prepare_workflow_scene(tmp_path/'input.blend',tmp_path/'out',lights=[])
    assert Path(result['top']).is_file()
    assert (tmp_path/'out/blender.log').read_text()=='prepared\n'


def test_prepared_bundle_retains_assets_and_rejects_changed_source(tmp_path):
    from photara_forge.reference.bundle import ReferenceBundle, ReferenceView
    path = config(tmp_path)
    Image.new('L', (32, 32), 255).save(tmp_path/'mask.png')
    camera = Camera(name='a', width=32, height=32, fx=32, fy=32, cx=16, cy=16,
                    rotation=np.eye(3), translation=np.zeros(3))
    ReferenceBundle(views=[ReferenceView(camera=camera, rgb_path='photo.png',
        mask_path='mask.png', part_mask_paths={'cabinet': 'mask.png'})]).save(tmp_path/'bundle.json')
    cfg = read(path)
    cfg['reference_bundle'] = 'bundle.json'
    write(path, cfg)
    result = run_workflow(path, tmp_path/'run')
    write(result['stage']['response'], dict(inventory=inventory()))
    result = run_workflow(path, tmp_path/'run', resume=True)
    assert result['current_stage'] == 'perception_review'
    state = read(tmp_path/'run/workflow.json')
    retained = Path(state['stages']['perception']['result']['bundle'])
    assert ReferenceBundle.load(retained).load_data(retained.parent)['a'].mask.all()
    Image.new('L', (32, 32), 0).save(tmp_path/'mask.png')
    with pytest.raises(ValueError, match='inputs changed'):
        run_workflow(path, tmp_path/'run', resume=True)
