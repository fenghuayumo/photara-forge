import numpy as np
from scipy.spatial.transform import Rotation
from photara_forge.reference.object_sfm import estimate_spherical_rotation

def test_sphere_initializer_recovers_rotation_with_outliers():
    rng=np.random.default_rng(3);xy=rng.uniform(-.4,.4,(80,2));a=np.c_[xy,-np.sqrt(1-(xy*xy).sum(1))];r=Rotation.from_euler('xyz',[12,15,25],degrees=True).as_matrix();b=a@r.T;observed=b[:,:2].copy();observed[:20]=rng.uniform(-.7,.7,(20,2))
    actual,ids,_=estimate_spherical_rotation(a[:,:2]*100+150,observed*100+150,[150,150,100],[150,150,100],threshold=.03)
    assert Rotation.from_matrix(actual@r.T).magnitude()<.002
    assert len(ids)>=60
