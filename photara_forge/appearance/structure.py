"""Explicit internal-feature geometry evidence, independent of image shading."""
import cv2
import numpy as np

from photara_forge.evaluator.boundary_distance import boundary_metrics
from photara_forge.evaluator.silhouette import mask_metrics
from photara_forge.evaluator.visualize import mask_overlay


def feature_mask(feature, shape):
    polygon = np.asarray(feature['reference_polygon'], dtype=float)
    h, w = shape
    if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
            or not np.isfinite(polygon).all() or np.any(polygon < 0)
            or np.any(polygon > [w-1, h-1])):
        raise ValueError('structural feature requires an in-image reference polygon')
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
    if not mask.any():
        raise ValueError('structural feature is empty')
    return mask.astype(bool)


def evaluate_structure(features, indices, object_ids, parent_objects, margin):
    if not features or len({f['name'] for f in features}) != len(features):
        raise ValueError('provide uniquely named structural features')
    records, images = [], []
    excluded = np.zeros(indices.shape, bool)
    for feature in features:
        target = feature_mask(feature, indices.shape)
        names = feature['objects']
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ValueError('structural features require object names')
        missing = sorted(set(names)-set(object_ids))
        if (set(names)-set(missing))-set(parent_objects):
            raise ValueError('structural feature objects must belong to the parent mapping')
        prediction = np.isin(indices, [object_ids[n] for n in names if n in object_ids])
        threshold = feature.get('min_iou', .75)
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('min_iou must be in 0..1')
        silhouette = mask_metrics(target, prediction)
        passed = not missing and silhouette['iou'] is not None and silhouette['iou'] >= threshold
        boundary = boundary_metrics(target, prediction)
        def bbox(mask):
            y, x = np.where(mask)
            return [int(x.min()), int(y.min()), int(x.max()), int(y.max())] if len(x) else None
        a, b = bbox(target), bbox(prediction)
        offset = (np.argwhere(prediction).mean(axis=0)[::-1]-np.argwhere(target).mean(axis=0)[::-1]).tolist() if b else None
        records.append(dict(name=feature['name'], objects=names, missing_objects=missing,
            silhouette=silhouette, boundary=boundary.to_dict() if boundary else None,
            reference_bbox=a, render_bbox=b,
            centroid_offset_px=offset,
            width_ratio=(b[2]-b[0]+1)/(a[2]-a[0]+1) if b else None,
            height_ratio=(b[3]-b[1]+1)/(a[3]-a[1]+1) if b else None,
            min_iou=threshold, passed=bool(passed),
            reference_source=feature.get('reference_source', 'manual_photo_annotation')))
        disagreement = target ^ prediction
        excluded |= cv2.dilate(disagreement.astype(np.uint8),
                               np.ones((2*margin+1, 2*margin+1), np.uint8)).astype(bool)
        images.append(mask_overlay(target, prediction))
    return {'status': 'passed' if all(r['passed'] for r in records) else 'failed',
            'failed_features': [r['name'] for r in records if not r['passed']],
            'features': records,
            'scope': 'Only explicitly annotated internal features; not full 3D certification.'}, excluded, images
