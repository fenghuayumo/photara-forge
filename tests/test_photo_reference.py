import numpy as np
import pytest
from PIL import Image
from photara_forge.reference.photo import prepare_photo_reference
from photara_forge.reference.bundle import ReferenceBundle
from photara_forge.reference.learned_backends import SegmentationResult
from photara_forge.reference.monocular_geometry import MonocularGeometry
from photara_forge.evaluator.report import EvaluationReport, score_report

class Segmenter:
    def segment(self, rgb, prompt):
        h,w=rgb.shape[:2]
        return SegmentationResult(np.ones((1,h,w),bool),np.array([0.9]))

class Geometry:
    def estimate(self, rgb):
        h,w=rgb.shape[:2]
        y,x=np.indices((h,w))
        depth=np.ones((h,w))*2
        points=np.stack([(x-(w-1)/2)*2/w,(y-(h-1)/2)*2/h,depth],-1)
        return MonocularGeometry(depth,points_camera=points,valid_mask=np.ones((h,w),bool),
            scale_is_metric=True,intrinsics=np.array([[1,0,.5],[0,1,.5],[0,0,1]]),
            normal=np.broadcast_to([0,0,-1.],(h,w,3)))

def test_photo_bundle_scale_projection_and_roundtrip(tmp_path):
    image=tmp_path/'input.png'
    Image.new('RGB',(16,16)).save(image)
    out=tmp_path/'reference'
    result=prepare_photo_reference(image,out,prompt='object',moge_checkpoint='test',
        segmentation_backend=Segmenter(),geometry_backend=Geometry(),
        scale_anchor=[0,8,8,8],known_distance_m=.25,part_prompts={'body':'body'})
    bundle=ReferenceBundle.load(out/'bundle.json')
    view=bundle.load_data(out)['photo']
    assert result['scale']['factor']==pytest.approx(.25)
    assert view.confidence is None
    assert view.geometry_valid.all()
    assert view.part_masks['body'].all()
    y,x=np.indices(view.mask.shape)
    world=(view.points_camera.reshape(-1,3)-view.camera.translation)@view.camera.rotation
    uv,z,valid=view.camera.project(world)
    np.testing.assert_allclose(uv,np.stack([x.ravel(),y.ravel()],-1),atol=1e-5)
    assert valid.all()
    assert np.linalg.norm(view.points_camera[8,0]-view.points_camera[8,8])==pytest.approx(.25)
    with pytest.raises(ValueError,match='empty'):
        prepare_photo_reference(image,out,prompt='object',moge_checkpoint='test')

def test_learned_score_penalizes_bad_or_missing_geometry():
    metrics=dict(silhouette_iou_mean=1.,part_iou_mean=1.,boundary_distance_p95_norm=0.,mesh_all_watertight=True)
    report=EvaluationReport('v0','photo',metrics,metadata={'geometry_prior_objective':True,
        'geometry_prior_expected':dict(depth=True,normal=True,points=True)})
    missing=score_report(report)
    report.metrics.update(depth_mae_normalized=0.,normal_angular_error=0.,visible_point_distance_normalized=0.,geometry_overlap_fraction=1.)
    assert score_report(report)==pytest.approx(1.)
    assert missing<score_report(report)
