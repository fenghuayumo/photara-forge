from pathlib import Path
import numpy as np
from PIL import Image
from photara_forge.reference.bundle import ReferenceBundle,ReferenceView
from photara_forge.reference.camera import Camera
from photara_forge.workflow import SerialWorkflow,read


def test_object_reference_retains_target_and_depth_uncertainty(tmp_path):
    source=tmp_path/'source';source.mkdir()
    camera=Camera.from_look_at('photo',[0,-3,1],[0,0,1],width=8,height=8)
    target=np.zeros((8,8),bool);target[2:6,2:6]=True
    depth=np.full((8,8),3.,np.float32);depth[0,0]=np.inf
    Image.fromarray(target.astype('uint8')*255).save(source/'object.png')
    Image.new('RGB',(8,8)).save(source/'rgb.png')
    np.save(source/'depth.npy',depth)
    ReferenceBundle(views=[ReferenceView(camera,rgb_path='rgb.png',mask_path='object.png',
        depth_path='depth.npy',part_mask_paths={'cabinet':'object.png'})]).save(source/'bundle.json')
    workflow=SerialWorkflow.__new__(SerialWorkflow)
    workflow.context={'perception':{'bundle':str(source/'bundle.json')}}
    workflow.config={'object_observed_occlusion':True}
    out=tmp_path/'component';out.mkdir()
    result=read(workflow.object_reference({'id':'cabinet'},out))
    view=result['views'][0]
    assert Path(view['mask_path'])==source/'object.png'
    np.testing.assert_array_equal(np.array(Image.open(view['mask_path']))>0,target)
    occluder=np.load(view['occluder_depth_path'])
    assert np.isinf(occluder[target]).all()
    np.testing.assert_allclose(occluder[~target&np.isfinite(depth)],3.05)
    assert np.isinf(occluder[0,0])
    np.testing.assert_array_equal(np.load(source/'depth.npy'),depth)


def test_default_object_reference_does_not_invent_occlusion(tmp_path):
    camera=Camera.from_look_at('photo',[0,-3,1],[0,0,1],width=8,height=8)
    source=tmp_path/'bundle.json'
    ReferenceBundle(views=[ReferenceView(camera,mask_path='object.png',
                    part_mask_paths={'cabinet':'object.png'})]).save(source)
    workflow=SerialWorkflow.__new__(SerialWorkflow)
    workflow.context={'perception':{'bundle':str(source)}};workflow.config={}
    output=tmp_path/'component';output.mkdir()
    view=read(workflow.object_reference({'id':'cabinet'},output))['views'][0]
    assert view['occluder_depth_path'] is None
