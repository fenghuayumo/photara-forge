import numpy as np
import pytest
from photara_forge.renderer.software import RenderResult,composite_observed_occluder

def test_depth_occlusion_preserves_behind_pixels_and_input():
    r=RenderResult('c',3,1,np.ones((1,3),bool),np.ones((1,3))*2,np.ones((1,3,3)),np.ones((1,3),np.uint16),['apple'])
    out=composite_observed_occluder(r,np.array([[1.,3.,np.inf]]))
    assert out.mask.tolist()==[[False,True,True]]
    assert r.mask.all() and np.isfinite(r.depth).all()
    assert out.part_ids.tolist()==[[0,1,1]]
    assert np.isinf(out.depth[0,0])

@pytest.mark.parametrize('depth',[np.array([[np.nan,1,1]]),np.array([[0,1,1]]),np.ones((2,3))])
def test_invalid_occluder_fails(depth):
    r=RenderResult('c',3,1,np.ones((1,3),bool),np.ones((1,3)),np.ones((1,3,3)),np.ones((1,3),np.uint16))
    with pytest.raises(ValueError):composite_observed_occluder(r,depth)
