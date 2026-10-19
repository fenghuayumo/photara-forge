import numpy as np
import pytest

from photara_forge.modeling.cage_refine import masks_and_metrics, silhouette_step, refine_cage
from photara_forge.modeling.edge_loops import LoopPart, Ring
from photara_forge.reference.bundle import LoadedViewData
from photara_forge.reference.camera import Camera


def test_multiview_refinement_preserves_topology_and_improves_or_rolls_back():
    part = LoopPart('body',[Ring([0,0,float(z)],[.2,.2]) for z in np.linspace(-.3,.3,5)])
    truth = part.cage()
    cameras = [Camera.from_look_at(str(i),p,[0,0,0],width=96,height=96) for i,p in enumerate([(0,-2,.2),(2,0,.2)])]
    dummy = {c.name:LoadedViewData(c,np.zeros((96,96),bool)) for c in cameras}
    masks,_ = masks_and_metrics(truth,dummy)
    views = {c.name:LoadedViewData(c,masks[c.name]) for c in cameras}
    cage = part.cage()
    cage.vertices[:,0] *= 1.12
    vertices,quads = cage.vertices.copy(),cage.quads.copy()
    delta = silhouette_step(cage,views,masks_and_metrics(cage,views)[0])
    assert np.isfinite(delta).all()
    fitted,result = refine_cage(cage,views,iterations=2)
    assert result['final']['mean'] >= result['initial']['mean']
    assert np.array_equal(fitted.quads,quads)
    assert np.array_equal(cage.vertices,vertices)
    assert fitted.triangles().is_watertight
    with pytest.raises(ValueError):
        refine_cage(cage,{})
