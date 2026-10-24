import numpy as np
import pytest
from photara_forge.appearance.metrics import compare_regions
from photara_forge.appearance.optimize import validate_parameter


def test_regional_metrics_localize_color_error():
    reference=np.full((64,64,3),128,np.uint8)
    candidate=reference.copy();candidate[:,32:]=[180,130,100]
    regions=[dict(name='unchanged',polygon=[[2,2],[28,2],[28,60],[2,60]]),
             dict(name='changed',polygon=[[35,2],[61,2],[61,60],[35,60]])]
    report=compare_regions(reference,candidate,regions)
    assert report['regions'][0]['loss']==pytest.approx(0)
    assert report['regions'][1]['loss']>10
    assert report['loss']>0


def test_region_contract_rejects_empty_and_outside_areas():
    image=np.zeros((32,32,3),np.uint8)
    with pytest.raises(ValueError):
        compare_regions(image,image,[dict(name='empty',polygon=[[0,0],[1,0],[1,1]])])
    with pytest.raises(ValueError):
        compare_regions(image,image,[dict(name='outside',polygon=[[0,0],[40,0],[20,20]])])


def test_geometry_and_invalid_appearance_actions_are_rejected():
    with pytest.raises(ValueError,match='unsupported'):
        validate_parameter(dict(kind='object',name='cabinet',property='location',values=[[1,2,3]],bounds=[0,3]))
    with pytest.raises(ValueError,match='bounds'):
        validate_parameter(dict(kind='scene',property='exposure',values=[3],bounds=[-2,2]))
    with pytest.raises(ValueError):
        validate_parameter(dict(kind='material',name='cabinet',property='Base Color',
                                values=[[float('nan'),0,0,1]],bounds=[0,1]))


def test_regional_guard_prevents_accumulated_regression():
    from photara_forge.appearance.optimize import judge_candidate
    def report(loss, a, b):
        return dict(loss=loss, regions=[dict(name='a',loss=a),dict(name='b',loss=b)])
    initial=report(10,5,15)
    best=report(8,5.9,10.1)
    candidate=report(7,6.8,7.2)
    accepted,regressed=judge_candidate(initial,best,candidate,.01,1)
    assert not accepted
    assert regressed==['a']
    assert judge_candidate(initial,best,report(7,5.5,8.5),.01,1)[0]
