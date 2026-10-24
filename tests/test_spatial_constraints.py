import itertools
import numpy as np
from photara_forge.scene.spatial import audit_spatial_constraints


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
