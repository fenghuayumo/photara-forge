"""Regional image appearance metrics; geometry alignment is a prerequisite."""
from __future__ import annotations

import cv2
import numpy as np


def compare_regions(reference, candidate, regions):
    if reference.shape != candidate.shape or reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError('reference and render must have identical RGB dimensions')
    if not regions or len({r['name'] for r in regions}) != len(regions):
        raise ValueError('provide uniquely named regions')
    h, w = reference.shape[:2]
    records = []
    for region in regions:
        polygon = np.asarray(region['polygon'], dtype=float)
        if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
                or not np.isfinite(polygon).all() or np.any(polygon < 0)
                or np.any(polygon > [w-1, h-1])):
            raise ValueError('region polygon must be finite image pixel coordinates')
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
        erosion = region.get('erode', 3)
        if type(erosion) is not int or not 0 <= erosion <= 32:
            raise ValueError('erosion must be an integer in 0..32')
        if erosion:
            mask = cv2.erode(mask, np.ones((2*erosion+1, 2*erosion+1), np.uint8))
        mask = mask.astype(bool)
        if mask.sum() < 16:
            raise ValueError('region has fewer than 16 interior pixels')
        stats = masked_appearance(reference, candidate, mask)
        color, luminance, spatial, loss = (stats[k] for k in ['lab_median_distance', 'luminance_quantile_error', 'blurred_lab_error', 'loss'])
        weight = region.get('weight', 1.0)
        if isinstance(weight, bool) or not np.isfinite(weight) or weight <= 0:
            raise ValueError('region weight must be positive and finite')
        records.append(dict(name=region['name'], pixels=int(mask.sum()), weight=float(weight),
                            lab_median_distance=color, luminance_quantile_error=luminance,
                            blurred_lab_error=spatial, loss=loss))
    return {'loss': float(np.average([r['loss'] for r in records],
                                    weights=[r['weight'] for r in records])),
            'regions': records, 'metric_version': 'regional_lab_v2_masked_blur',
            'scope': 'Rendered appearance on fixed interior regions; not intrinsic material recovery.'}


def masked_appearance(reference, candidate, mask):
    """Score only same-position pixels in an explicit reliable interior mask."""
    if reference.shape != candidate.shape or mask.shape != reference.shape[:2]:
        raise ValueError("image and mask dimensions disagree")
    if mask.dtype != bool or int(mask.sum()) < 16:
        raise ValueError("appearance requires at least 16 interior pixels")
    lab = [cv2.cvtColor(im.astype(np.float32)/255, cv2.COLOR_RGB2LAB) for im in (reference,candidate)]
    a, b = [im[mask] for im in lab]
    color = float(np.linalg.norm(np.median(a, axis=0)-np.median(b, axis=0)))
    luminance = float(np.mean(np.abs(np.percentile(a[:, 0], [10, 50, 90, 98])
                                          - np.percentile(b[:, 0], [10, 50, 90, 98]))))
    # Normalized masked filtering prevents adjacent materials from leaking
    # into a region's score near its boundary.
    support = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3)
    blurred = [(cv2.GaussianBlur(im*mask[..., None], (0, 0), 3)
                / np.maximum(support[..., None], 1e-8))[mask] for im in lab]
    spatial = float(np.mean(np.linalg.norm(blurred[0]-blurred[1], axis=1)))
    loss = .45*color + .25*luminance + .30*spatial
    return dict(lab_median_distance=color, luminance_quantile_error=luminance, blurred_lab_error=spatial, loss=loss)
