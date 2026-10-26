import numpy as np
import trimesh
from photara_forge.evaluator.mesh_quality import aggregate_mesh_quality, hard_constraint_violations

def test_closed_coplanar_shell_is_rejected_even_inside_a_valid_assembly():
    flat=trimesh.creation.box()
    flat.vertices[:,2]=0
    assembly=trimesh.util.concatenate([trimesh.creation.box(),flat])
    quality=aggregate_mesh_quality({'assembly':assembly})
    assert quality['all_parts_watertight']
    assert quality['zero_volume_shells']==1
    assert 'zero_volume_shells' in hard_constraint_violations(quality)

def test_legitimate_thin_panels_are_not_confused_with_collapsed_geometry():
    panel=trimesh.creation.box(extents=[1,.8,.00001])
    panel.apply_transform(trimesh.transformations.rotation_matrix(.71,[1,2,3]))
    panel.apply_translation([3,-2,4])
    quality=aggregate_mesh_quality({'panel':panel})
    assert quality['zero_volume_shells']==0
    assert hard_constraint_violations(quality)==[]
