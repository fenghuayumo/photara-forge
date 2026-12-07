import itertools
import numpy as np
from photara_forge.scene.spatial import audit_spatial_constraints
import pytest
from photara_forge.scene.spatial import spatial_penalty


def box(low,high):
    return np.array(list(itertools.product(*zip(low,high))),float)


def setup():
    objects={'counter':box([0,-1,0],[.6,1,1]),'wall':box([-.1,-3,0],[0,3,3])}
    rule=dict(name='flush',type='flush_to_plane',source='counter',target='wall',
              source_normal_world=[-1,0,0],target_normal_world=[1,0,0],
              source_side='max',target_side='max',distance_tolerance=.005,
              angle_tolerance_deg=1,min_contact_coverage=.95)
    return objects,rule


def test_flush_contact_and_gap_penetration_tolerance():
    objects,rule=setup()
    assert audit_spatial_constraints(objects,[rule])['status']=='passed'
    for delta,passed in [(.004,True),(.02,False),(-.02,False)]:
        trial={**objects,'counter':objects['counter']+[delta,0,0]}
        report=audit_spatial_constraints(trial,[rule])
        assert (report['status']=='passed')==passed
        assert report['constraints'][0]['max_absolute_distance']==abs(delta)
    assert np.min(objects['counter'][:,0])==0


def test_wall_extension_is_not_real_contact():
    objects,rule=setup();objects['counter']+=np.array([0,8,0])
    report=audit_spatial_constraints(objects,[rule])['constraints'][0]
    assert report['checks']['gap']
    assert not report['checks']['finite_contact_coverage']


def test_rotated_counter_fails_parallel_gate():
    objects,rule=setup();angle=np.deg2rad(20)
    rotation=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
    objects['counter']=objects['counter']@rotation.T
    rule['source_normal_world']=(rotation@np.array([-1,0,0])).tolist()
    report=audit_spatial_constraints(objects,[rule])['constraints'][0]
    assert not report['checks']['parallel']
    assert abs(report['angle_deg']-20)<1e-8


def test_missing_objects_and_missing_rules_never_pass():
    objects,rule=setup();del objects['wall']
    report=audit_spatial_constraints(objects,[rule])
    assert report['status']=='failed'
    assert report['constraints'][0]['status']=='unresolved'
    assert audit_spatial_constraints(objects,[])['status']=='unverified'


def test_directional_clearance_catches_overlap_and_respects_axis():
    objects = {'a': box([1, 0, 0], [2, 1, 1]), 'b': box([0, 0, 0], [.8, 1, 1])}
    rule = dict(name='gap', type='clearance_along_axis', source='a', target='b',
                axis_world=[1, 0, 0], min_clearance=.1)
    report = audit_spatial_constraints(objects, [rule])
    assert report['status'] == 'passed'
    objects['a'] -= [.5, 0, 0]
    report = audit_spatial_constraints(objects, [rule])
    assert report['status'] == 'failed'
    assert report['constraints'][0]['signed_clearance'] == pytest.approx(-.3)
    assert spatial_penalty(report) > 0
    assert spatial_penalty(report, distance_scale=2) == pytest.approx(spatial_penalty(report)/4)
    rule['axis_world'] = [0, 0, 0]
    with pytest.raises(ValueError):
        audit_spatial_constraints(objects, [rule])


def test_thin_rotated_float32_bearing_patch_uses_stable_basis():
    # Actual world-coordinate rounding of a 4 cm by 43 cm ledge exported by
    # Blender. Starting the footprint basis on its short edge amplifies the
    # small rounding error at the far corners.
    top=np.array([[-3.54654121,1.93075156,2.64978194],
                  [-3.97519565,1.96474111,2.64978194],
                  [-3.54337931,1.97062647,2.64978194],
                  [-3.97203398,2.00461578,2.64978194]])
    target=np.vstack([top,top-[0,0,.012]])
    source=np.vstack([top,top+[0,0,.024]])
    rule=dict(name='shelf',type='supported_by_plane',source='shelf',target='ledge',
              source_normal_world=[0,0,-1],target_normal_world=[0,0,1],
              distance_tolerance=.006,angle_tolerance_deg=1,min_contact_coverage=.95)
    assert audit_spatial_constraints({'shelf':source,'ledge':target},[rule])['status']=='passed'
    # A genuine skew is not repaired by choosing a numerically stable basis.
    skew=target.copy();skew[[2,3,6,7],0]+=.002
    result=audit_spatial_constraints({'shelf':source,'ledge':skew},[rule])
    assert result['status']=='failed'
