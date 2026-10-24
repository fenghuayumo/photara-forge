import numpy as np
import pytest
from PIL import Image
from photara_forge.appearance.parts import compare_part, read_object_indices


def test_shape_shift_is_not_misreported_as_material_error():
    reference=np.zeros((80,80,3),np.uint8);reference[15:65,10:60]=[90,110,130]
    render=np.zeros_like(reference);render[15:65,18:68]=[90,110,130]
    target=np.zeros((80,80),bool);target[15:65,10:60]=True
    prediction=np.zeros_like(target);prediction[15:65,18:68]=True
    report,interior,mismatch,band=compare_part(reference,render,target,prediction)
    assert report['geometry']['silhouette']['iou']<.8
    assert report['excluded']['mismatch_pixels']==800
    assert report['appearance']['loss']==pytest.approx(0,abs=1e-4)
    assert not (interior & mismatch).any()
    assert not (interior & band).any()


def test_insufficient_overlap_stays_unknown():
    image=np.zeros((40,40,3),np.uint8)
    a=np.zeros((40,40),bool);a[2:15,2:15]=True
    b=np.zeros_like(a);b[25:38,25:38]=True
    report,*_=compare_part(image,image,a,b)
    assert report['appearance_status']=='insufficient_interior_overlap'
    assert report['appearance'] is None
    assert report['geometry']['silhouette']['iou']==0


def test_interior_brightness_difference_is_detected():
    a=np.full((40,40,3),80,np.uint8);b=np.full_like(a,120)
    mask=np.zeros((40,40),bool);mask[3:37,3:37]=True
    report,*_=compare_part(a,b,mask,mask)
    assert report['geometry']['silhouette']['iou']==1
    assert report['appearance']['signed_luminance_difference']>0
    assert report['appearance']['loss']>10


def test_id_decoder_rejects_blended_and_unknown_pixels(tmp_path):
    pixels=np.array([[[24,8,8,255],[40,8,8,255],[32,8,8,255],[24,8,8,128],[0,0,0,0]]],np.uint8)
    path=tmp_path/'ids.png';Image.fromarray(pixels).save(path)
    ids=read_object_indices(path,{'1':[24,8,8],'2':[40,8,8]})
    assert ids.tolist()==[[1,2,-1,-1,0]]


def test_mapping_uses_visible_object_union_and_rejects_unknown_ids(tmp_path):
    from photara_forge.appearance.parts import evaluate_mappings
    image=np.full((48,48,3),100,np.uint8)
    ids=np.zeros((48,48),np.int32);ids[8:40,8:24]=1;ids[8:40,24:40]=2
    mask=ids>0
    mapping=dict(name='assembly',objects=['door','frame'],reference_mask_sha256='test')
    report=evaluate_mappings(image,image,ids,{'door':1,'frame':2},[(mapping,mask)],tmp_path)
    assert report['parts'][0]['geometry']['silhouette']['iou']==1
    assert report['parts'][0]['appearance']['loss']==pytest.approx(0)
    assert (tmp_path/'part_00'/'comparison.png').exists()
    with pytest.raises(ValueError,match='unknown Blender objects'):
        evaluate_mappings(image,image,ids,{'door':1},[(mapping,mask)],tmp_path)
