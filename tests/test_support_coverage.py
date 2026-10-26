import trimesh
import pytest
from photara_forge.scene.spatial import audit_spatial_constraints

def test_unrelated_floor_contact_cannot_certify_an_undeclared_floating_module():
    floor=trimesh.creation.box(extents=[4,4,.1]);floor.apply_translation([0,0,-.05])
    good=trimesh.creation.box(extents=[1,1,1]);good.apply_translation([0,0,.5])
    floating=good.copy();floating.apply_translation([0,0,.3])
    objects={'floor':floor.vertices,'good':good.vertices,'floating':floating.vertices}
    rule=dict(name='good_on_floor',type='supported_by_plane',source='good',target='floor',
              source_normal_world=[0,0,-1],target_normal_world=[0,0,1])
    report=audit_spatial_constraints(objects,[rule],required_supports=['good','floating'])
    assert report['status']=='failed'
    assert report['support_coverage']['missing']==['floating']
    bad=dict(rule,name='floating_on_floor',source='floating')
    report=audit_spatial_constraints(objects,[rule,bad],required_supports=['good','floating'])
    assert report['support_coverage']['status']=='passed'
    assert report['status']=='failed'
    floating.apply_translation([0,0,-.3]);objects['floating']=floating.vertices
    assert audit_spatial_constraints(objects,[rule,bad],required_supports=['good','floating'])['status']=='passed'

@pytest.mark.parametrize('invalid', [{}, '', False])
def test_invalid_empty_support_inventory_is_not_silently_treated_as_unverified(invalid):
    with pytest.raises(ValueError,match='unique object names'):
        audit_spatial_constraints({},[],required_supports=invalid)
