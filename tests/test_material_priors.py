import pytest

from photara_forge.appearance.material_priors import (
    normalize_material_priors, material_refinement_parameters, guard_material_parameter,
    guard_material_action,
)
from photara_forge.appearance.optimize import validate_parameter

def assessment(category='glass', **changes):
    return dict(id='cabinet_glazing', part_id='cabinet', object_label='glass door panes',
                objects=['glass_left', 'glass_right'], category=category, confidence=.85,
                evidence=['photo: shelves are visible behind the panes; narrow specular highlights'],
                **changes)

def test_transparent_glass_and_painted_metal_get_different_physical_initialization():
    glass=normalize_material_priors([assessment()])[0]
    paint=normalize_material_priors([assessment('painted_metal')])[0]
    assert glass['initial']['Transmission Weight'] >= .8
    assert paint['initial']['Transmission Weight'] == 0
    assert paint['initial']['Metallic'] == 0
    assert glass['assessment_status']=='visual_hypothesis_not_physical_identification'
    for p in material_refinement_parameters([glass,paint]):
        validate_parameter(p)

def test_higher_color_similarity_cannot_turn_glass_into_an_opaque_metal():
    priors=normalize_material_priors([assessment()])
    for prop, value in [('Transmission Weight',0.),('Metallic',1.),('IOR',2.)]:
        parameter=dict(kind='material',name='PF_cabinet_glazing',property=prop,
                       bounds=[0.,3.],values=[value])
        with pytest.raises(ValueError,match='category'):
            guard_material_parameter(parameter,priors)
    with pytest.raises(ValueError,match='category'):
        normalize_material_priors([assessment(initial={'Transmission Weight':.2})])

def test_refinement_cannot_widen_a_category_or_its_own_candidate_bounds():
    with pytest.raises(ValueError,match='escape'):
        normalize_material_priors([assessment(refine={'Roughness':{'bounds':[0,1],'values':[.1]}})])
    with pytest.raises(ValueError,match='declared bounds'):
        normalize_material_priors([assessment(refine={'IOR':{'bounds':[1.4,1.5],'values':[1.6]}})])

def test_composite_surface_assignments_cannot_silently_overwrite_each_other():
    other=assessment();other['id']='blue_frames';other['category']='painted_metal'
    with pytest.raises(ValueError,match='assigned exactly once'):
        normalize_material_priors([assessment(),other])

def test_material_assessment_requires_visual_evidence_and_separate_confidence():
    for key,value in [('evidence',[]),('confidence',float('nan')),('source','sam3')]:
        raw=assessment();raw[key]=value
        with pytest.raises(ValueError):
            normalize_material_priors([raw])

def test_presets_are_isolated_between_parts_and_runs():
    original=assessment(initial={'Roughness':.2})
    normalized=normalize_material_priors([original])
    normalized[0]['initial']['Base Color'][0]=0
    fresh=normalize_material_priors([assessment()])[0]
    assert fresh['initial']['Base Color'][0]>.8
    assert original['initial']=={'Roughness':.2}

def test_new_optical_parameters_validate_physical_ranges_and_legacy_inputs():
    validate_parameter(dict(kind='material',name='glass',property='IOR',bounds=[1,2],values=[1.45]))
    validate_parameter(dict(kind='material',name='glass',property='Transmission Weight',
                            bounds=[0,1],values=[.8,1.]))
    with pytest.raises(ValueError,match='IOR'):
        validate_parameter(dict(kind='material',name='glass',property='IOR',bounds=[0,5],values=[.5]))

def test_direct_render_state_cannot_bypass_the_category_guard():
    priors=normalize_material_priors([assessment()])
    with pytest.raises(ValueError,match='category'):
        guard_material_action(dict(kind='material',name='PF_cabinet_glazing',
                                   property='Transmission Weight',value=0.),priors)
    assert normalize_material_priors(priors)[0]['category']=='glass'


@pytest.mark.parametrize('mapping', ['object_spherical', 'generated_xy', 'generated_xz'])
def test_texture_mapping_keeps_typed_material_guards(mapping):
    prior = assessment(base_color_texture='retained_surface.png', texture_mapping=mapping)
    result = normalize_material_priors([prior])[0]
    assert result['texture_mapping'] == mapping
    assert result['initial']['Transmission Weight'] >= .8
    with pytest.raises(ValueError, match='category'):
        guard_material_action(dict(kind='material', name='PF_cabinet_glazing',
                                   property='Transmission Weight', value=0.), [result])


def test_unknown_texture_projection_is_rejected():
    with pytest.raises(ValueError, match='supported mapping'):
        normalize_material_priors([assessment(base_color_texture='surface.png',
                                              texture_mapping='invented_projection')])
