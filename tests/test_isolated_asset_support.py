import numpy as np
import pytest
from photara_forge.scene.spatial import audit_spatial_constraints

def test_isolated_asset_requires_explicit_complete_evidence():
    objects={'apple':np.zeros((3,3))}
    assert audit_spatial_constraints(objects,[])['status']=='unverified'
    report=audit_spatial_constraints(objects,[],support_exemptions={'apple':['isolated asset; hand and environment excluded']})
    assert report['support_coverage']['status']=='passed'
    with pytest.raises(ValueError):audit_spatial_constraints(objects,[],required_supports=['apple'],support_exemptions={'apple':['no']})
    with pytest.raises(ValueError):audit_spatial_constraints(objects,[],support_exemptions={'apple':[]})
