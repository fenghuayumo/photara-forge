import numpy as np
import pytest
from photara_forge.scene.radial_field import build_radial_field_solid
from photara_forge.scene.geometry import build_part_mesh
from photara_forge.scene.graph import PartNode

def test_nonperiodic_relief_is_closed_and_replays():
    field=np.ones((24,48));field[9:12,3:6]=.82;field[14:17,28:31]=1.12
    p={'radius':.04,'radii':field.tolist(),'relief_strength':1.}
    mesh=build_radial_field_solid(p)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume>0 and mesh.euler_number==2
    assert np.allclose(mesh.vertices,build_part_mesh(PartNode('apple','radial_field_solid',parameters=p)).vertices)
    smooth=build_radial_field_solid(dict(p,relief_strength=0.))
    assert np.max(np.linalg.norm(mesh.vertices-smooth.vertices,axis=1))>.004

@pytest.mark.parametrize('value',[float('nan'),-.1,0.,2.])
def test_bad_radii_rejected(value):
    field=np.ones((8,16));field[0,0]=value
    with pytest.raises(ValueError):build_radial_field_solid({'radius':.04,'radii':field})


def test_patch_is_atomic_local_and_bounded():
    from photara_forge.agent.construction import apply_modeling_operations
    from photara_forge.scene.graph import SceneGraph
    part=PartNode('apple','radial_field_solid',parameters={'radius':.04,'radii':np.ones((8,16)).tolist()})
    scene=SceneGraph('test',{'apple':part})
    op={'operation':'set_radial_patch','part_id':'apple','row':2,'col':3,'values':[[.85,.9],[.95,1.]]}
    changed=apply_modeling_operations(scene,[op])
    assert scene.parts['apple'].parameters['radii'][2][3]==1.
    assert changed.parts['apple'].parameters['radii'][2][3]==.85
    assert np.count_nonzero(np.asarray(changed.parts['apple'].parameters['radii'])!=1)==3
    with pytest.raises(ValueError):apply_modeling_operations(scene,[op,dict(op,values=[[2.]])])
    assert scene.parts['apple'].parameters['radii'][2][3]==1.
