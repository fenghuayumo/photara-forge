import numpy as np
import pytest
from photara_forge.scene.graph import PartNode, SceneGraph
from photara_forge.scene.geometry import build_part_mesh
from photara_forge.agent.construction import apply_modeling_operations


def test_curved_panel_closed_surface_and_real_thickness():
    p=PartNode(id='back',semantic_type='rounded_panel',parameters=dict(width=.4,depth=.35,thickness=.035,corner_radius=.05,bend=.045,crown=.006))
    m=build_part_mesh(p)
    assert m.is_watertight and m.is_winding_consistent and m.volume>0
    half=len(m.vertices)//2
    assert np.allclose(m.vertices[half:,2]-m.vertices[:half,2],.035)
    assert np.min(m.area_faces)>1e-12
    assert np.allclose(m.extents[:2],[.4,.35])
    p.parameters['corner_radius']=.2
    with pytest.raises(ValueError):build_part_mesh(p)


def test_splayed_leg_horizontal_ends_and_catalog_replay():
    scene=SceneGraph(scene_id='chair',parts={})
    result=apply_modeling_operations(scene,[dict(operation='add_part',part=dict(id='leg',semantic_type='tapered_leg',parameters=dict(top_width=.035,bottom_width=.02,height=.35,foot_offset=[.035,.03])))])
    m=build_part_mesh(result.parts['leg'])
    assert m.is_watertight and m.is_winding_consistent and m.volume>0
    assert np.allclose(m.vertices[:4,2],-.175)
    assert np.allclose(m.vertices[4:,2],.175)
    assert np.allclose(m.vertices[:4,:2].mean(0)-m.vertices[4:,:2].mean(0),[.035,.03])
    assert not scene.parts

def test_fluted_bottle_is_hollow_closed_and_replayable():
    params=dict(profile=[[.025,0],[.028,.01],[.028,.18],[.016,.195]],wall_thickness=.0007,bottom_thickness=.0014,flute_depth=.004,flute_count=4,twist_degrees=55,phase_degrees=-10,sections=96)
    scene=SceneGraph(scene_id='bottle',parts={})
    result=apply_modeling_operations(scene,[dict(operation='add_part',part=dict(id='body',semantic_type='fluted_bottle',parameters=params))])
    m=build_part_mesh(result.parts['body'])
    assert m.is_watertight and m.is_winding_consistent and m.volume>0
    assert np.min(m.area_faces)>1e-12
    assert np.isclose(m.bounds[0,2],0) and np.isclose(m.bounds[1,2],.195)
    assert m.volume < np.pi*.028**2*.195*.15  # A real shell, not a solid cylinder.
    result.parts['body'].parameters['flute_depth']=.05
    with pytest.raises(ValueError):build_part_mesh(result.parts['body'])
