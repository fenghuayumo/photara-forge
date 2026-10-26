import numpy as np
import pytest
import trimesh
from photara_forge.scene.placement import place_against_wall
from photara_forge.scene.spatial import audit_spatial_constraints

def test_wall_placement_is_rigid_upright_and_preserves_both_contacts():
    source=trimesh.creation.box(extents=[.8,.35,1.8])
    source.apply_translation([1,-2,1.4])
    n=np.array([.6,.8,0.])
    matrix=place_against_wall(source.vertices,back_normal=[0,1,0],up=[0,0,1],
        wall_outward_normal=n,wall_point=n*3,floor_point=[0,0,.2],
        clearance=.005,scale=1.2,tangent_offset=.3)
    p=trimesh.transform_points(source.vertices,matrix)
    assert (p@n).max()==pytest.approx(2.995)
    assert p[:,2].min()==pytest.approx(.2)
    assert matrix[:3,:3]@np.array([0,0,1.])==pytest.approx([0,0,1.2])
    assert np.linalg.svd(matrix[:3,:3],compute_uv=False)==pytest.approx([1.2]*3)

def test_rotated_wall_rectangle_can_be_checked_without_world_axis_bias():
    wall=trimesh.creation.box(extents=[4,.1,3]);wall.apply_translation([0,.05,1.5])
    cab=trimesh.creation.box(extents=[.8,.4,1.8]);cab.apply_translation([0,-.205,.9])
    rotation=trimesh.transformations.rotation_matrix(.57,[0,0,1])
    wall.apply_transform(rotation);cab.apply_transform(rotation)
    normal=rotation[:3,:3]@np.array([0,1.,0])
    rule=dict(name='cab_wall',type='flush_to_plane',source='cab',target='wall',
        source_normal_world=normal.tolist(),target_normal_world=(-normal).tolist(),
        distance_tolerance=.006,angle_tolerance_deg=.1,min_contact_coverage=.99)
    result=audit_spatial_constraints({'cab':cab.vertices,'wall':wall.vertices},[rule])
    assert result['status']=='passed'
    assert result['constraints'][0]['max_absolute_distance']==pytest.approx(.005)

def test_non_upright_or_invalid_wall_placement_is_not_silently_repaired():
    source=trimesh.creation.box()
    with pytest.raises(ValueError,match='perpendicular'):
        place_against_wall(source.vertices,back_normal=[0,1,0],up=[0,0,1],
            wall_outward_normal=[0,1,.1],wall_point=[0,2,0],floor_point=[0,0,0])

def test_float32_evaluated_vertices_still_resolve_rotated_thin_faces():
    wall=trimesh.creation.box(extents=[4,.08,3]);wall.apply_translation([0,.04,1.5])
    cab=trimesh.creation.box(extents=[.8,.4,1.8]);cab.apply_translation([0,-.205,.9])
    transform=trimesh.transformations.euler_matrix(.25,.3,.57)
    transform[:3,3]=[4,-5,2]
    wall.apply_transform(transform);cab.apply_transform(transform)
    normal=transform[:3,:3]@np.array([0,1.,0])
    rule=dict(name='float32_contact',type='flush_to_plane',source='cab',target='wall',
        source_normal_world=normal.tolist(),target_normal_world=(-normal).tolist(),
        distance_tolerance=.006,angle_tolerance_deg=.1,min_contact_coverage=.99)
    objects={n:m.vertices.astype(np.float32).astype(float) for n,m in [('cab',cab),('wall',wall)]}
    result=audit_spatial_constraints(objects,[rule])
    assert result['status']=='passed'
    assert result['constraints'][0]['max_absolute_distance']==pytest.approx(.005,abs=2e-6)
