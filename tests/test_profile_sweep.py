import numpy as np
import pytest
from photara_forge.scene.profile_sweep import build_profile_sweep, sweep_rings


def parameters():
    return dict(path=[[0, 0, 0], [.02, 0, .05], [.06, 0, .08]],
                profile=[[.003, .002], [.012, .008], [.002, .001]],
                sections=32, rings=32, ridge_depth=.04)


def test_variable_sweep_closed_volume_and_shared_section():
    p = parameters()
    mesh = build_profile_sweep(p)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    left, _ = sweep_rings({**p, 'end': .47})
    right, _ = sweep_rings({**p, 'start': .47})
    assert np.allclose(left[-1], right[0], atol=1e-12)


def test_reject_collapsed_path_and_negative_radius():
    p = parameters()
    with pytest.raises(ValueError):
        build_profile_sweep({**p, 'path': [[0, 0, 0]]*3})
    with pytest.raises(ValueError):
        build_profile_sweep({**p, 'profile': [[-1, 1]]*3})


def test_shared_sections_do_not_depend_on_sampling_for_spatial_curve():
    p = parameters()
    p['path'] = [[0, 0, 0], [.02, .01, .05], [.06, -.005, .08]]
    left, _ = sweep_rings({**p, 'end': .471, 'rings': 23})
    right, _ = sweep_rings({**p, 'start': .471, 'rings': 53})
    assert np.allclose(left[-1], right[0], atol=1e-12)
