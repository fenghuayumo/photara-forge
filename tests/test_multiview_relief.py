import numpy as np
from photara_forge.reference.multiview_relief import fit_multiview_relief

def test_flat_uninformative_images_do_not_invent_relief():
    v=np.array([[0.,0.,-1.],[.1,0,-.995]]);n=v/np.linalg.norm(v,axis=1,keepdims=True);r=np.tile(np.eye(3),(2,1,1));t=np.array([[0,0,4],[.1,0,4.]])
    offset,evidence=fit_multiview_relief(v,n,r,t,np.tile([20,20,16,16],(2,1)),np.ones((2,32,32))*.5,np.ones((2,32,32)),steps=5)
    assert np.allclose(offset,0) and np.all(evidence['confidence']==0)
