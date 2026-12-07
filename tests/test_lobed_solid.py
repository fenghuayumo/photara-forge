import numpy as np
import pytest
from photara_forge.scene.lobed_solid import build_lobed_solid


def test_dimpled_lobes_form_closed_positive_volume():
    mesh=build_lobed_solid(dict(radius=.04,height=.075,top_dimple=.006,bottom_dimple=.003,lobe_depth=.04))
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    assert mesh.euler_number == 2
    assert np.isfinite(mesh.vertices).all()
    assert mesh.bounds[1,2] > mesh.vertices[0,2] # shoulder above recessed pole
    assert mesh.bounds[0,2] < mesh.vertices[-1,2]


@pytest.mark.parametrize('change',[{'height':0},{'lobe_depth':.5},{'top_dimple':.1},{'rings':4},{'exponent':float('nan')}])
def test_unsafe_or_unbounded_shape_rejected(change):
    p=dict(radius=.04,height=.075);p.update(change)
    with pytest.raises(ValueError): build_lobed_solid(p)
