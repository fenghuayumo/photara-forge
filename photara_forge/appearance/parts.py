"""Reference masks mapped to Blender object IDs, with separate shape and color evidence."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from photara_forge.appearance.metrics import masked_appearance
from photara_forge.appearance.structure import evaluate_structure
from photara_forge.scene.spatial import audit_spatial_constraints
from photara_forge.blender_backend.executor import find_blender_executable
from photara_forge.evaluator.boundary_distance import boundary_metrics
from photara_forge.evaluator.silhouette import mask_metrics
from photara_forge.evaluator.visualize import mask_overlay


def read_object_indices(path, palette):
    image = np.asarray(Image.open(path).convert('RGBA'))
    result = np.full(image.shape[:2], -1, np.int32)
    result[image[...,3] == 0] = 0
    # Reject antialiased pixels rather than assigning them to a neighboring part.
    lookup = {}
    for key, rgb in palette.items():
        for dr in [-1, 0, 1]:
            for dg in [-1, 0, 1]:
                for db in [-1, 0, 1]:
                    r, g, b = np.clip(np.array(rgb)+[dr, dg, db], 0, 255).tolist()
                    encoded = (r << 16) | (g << 8) | b
                    if encoded in lookup and lookup[encoded] != int(key):
                        raise ValueError('object palette has ambiguous colors')
                    lookup[encoded] = int(key)
    if not lookup:
        raise ValueError('object palette is empty')
    keys = np.array(sorted(lookup), dtype=np.uint32)
    values = np.array([lookup[int(k)] for k in keys], dtype=np.int32)
    rgb = image[..., :3].astype(np.uint32)
    encoded = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    positions = np.searchsorted(keys, encoded).clip(0, len(keys)-1)
    matched = (keys[positions] == encoded) & (image[..., 3] == 255)
    result[matched] = values[positions[matched]]
    return result


def compare_part(reference, render, reference_mask, render_mask, *, edge_margin=3,
                 min_interior_fraction=.1):
    if reference.shape != render.shape or reference.shape[:2] != reference_mask.shape or render_mask.shape != reference_mask.shape:
        raise ValueError('reference, render and masks must have identical dimensions')
    if reference_mask.dtype != bool or render_mask.dtype != bool:
        raise ValueError('part masks must be boolean')
    if type(edge_margin) is not int or not 0 <= edge_margin <= 64:
        raise ValueError('edge_margin must be an integer in 0..64')
    if not np.isfinite(min_interior_fraction) or not 0 <= min_interior_fraction <= 1:
        raise ValueError('invalid min_interior_fraction')
    kernel = np.ones((2*edge_margin+1, 2*edge_margin+1), np.uint8)
    interiors = [cv2.erode(m.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                          borderValue=0).astype(bool) for m in [reference_mask, render_mask]]
    common = reference_mask & render_mask
    interior = interiors[0] & interiors[1]
    mismatch = reference_mask ^ render_mask
    band = common & ~interior
    fraction = float(interior.sum()/max(1, interiors[0].sum()))
    available = int(interior.sum()) >= 16 and fraction >= min_interior_fraction
    appearance = masked_appearance(reference, render, interior) if available else None
    if appearance is not None:
        lab_a = cv2.cvtColor(reference.astype(np.float32)/255, cv2.COLOR_RGB2LAB)
        lab_b = cv2.cvtColor(render.astype(np.float32)/255, cv2.COLOR_RGB2LAB)
        appearance['signed_luminance_difference'] = float(np.median(lab_b[..., 0][interior])-np.median(lab_a[..., 0][interior]))
    boundary = boundary_metrics(reference_mask, render_mask)
    report = {'geometry': {'silhouette': mask_metrics(reference_mask, render_mask),
                           'boundary': boundary.to_dict() if boundary else None},
              'appearance_status': 'available' if available else 'insufficient_interior_overlap',
              'appearance': appearance, 'reliable_pixels': int(interior.sum()),
              'interior_reference_fraction': fraction,
              'excluded': {'reference_only_pixels': int((reference_mask & ~render_mask).sum()),
                           'render_only_pixels': int((render_mask & ~reference_mask).sum()),
                           'mismatch_pixels': int(mismatch.sum()),
                           'overlap_boundary_band_pixels': int(band.sum())},
              'edge_margin_px': edge_margin}
    return report, interior, mismatch, band


def load_mappings(config, base, shape):
    parts = config['parts']
    if not parts or len({p['name'] for p in parts}) != len(parts):
        raise ValueError('provide uniquely named part mappings')
    loaded = []
    for part in parts:
        names = part['objects']
        if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
            raise ValueError('each part requires unique Blender object names')
        mask_path = (base/part['reference_mask']).resolve()
        image = np.asarray(Image.open(mask_path).convert('L'))
        if image.shape != shape:
            raise ValueError('reference mask dimensions disagree; masks are never resized implicitly')
        threshold = part.get('mask_threshold', 127)
        if type(threshold) is not int or not 0 <= threshold <= 254:
            raise ValueError('mask_threshold must be 0..254')
        mask = image > threshold
        if not mask.any():
            raise ValueError('reference mask is empty')
        part = dict(part, reference_mask_sha256=hashlib.sha256(mask_path.read_bytes()).hexdigest())
        loaded.append((part, mask))
    return loaded


def evaluate_mappings(reference, render, indices, object_ids, mappings, out):
    if indices.shape != reference.shape[:2]:
        raise ValueError('rendered object-index dimensions disagree with reference')
    reports = []
    for i, (part, target) in enumerate(mappings):
        unknown = set(part['objects'])-set(object_ids)
        if unknown:
            raise ValueError('unknown Blender objects: '+str(sorted(unknown)))
        selected = [object_ids[n] for n in part['objects']]
        prediction = np.isin(indices, selected)
        record, interior, mismatch, band = compare_part(reference, render, target, prediction,
            edge_margin=part.get('edge_margin', 3), min_interior_fraction=part.get('min_interior_fraction', .1))
        directory = out/f'part_{i:02d}'
        directory.mkdir()
        record['geometry']['status'] = 'unverified_internal_structure'
        if part.get('structural_features'):
            structural, excluded, overlays = evaluate_structure(part['structural_features'], indices,
                object_ids, part['objects'], part.get('edge_margin', 3))
            record['geometry']['structure'] = structural
            structural_overlay = np.zeros_like(reference)
            for j, overlay in enumerate(overlays):
                Image.fromarray(overlay).save(directory/f'structure_{j:02d}.png')
                visible = overlay.any(axis=2)
                structural_overlay[visible] = overlay[visible]
            Image.fromarray(structural_overlay).save(directory/'structural_overlay.png')
            Image.fromarray(excluded.astype(np.uint8)*255).save(directory/'structural_mismatch.png')
            record['excluded']['structural_mismatch_pixels'] = int(excluded.sum())
            interior &= ~excluded
            record['candidate_interior_pixels'] = int(interior.sum())
            minimum = part.get('min_geometry_iou', .9)
            if not np.isfinite(minimum) or not 0 <= minimum <= 1:
                raise ValueError('min_geometry_iou must be in 0..1')
            silhouette_ok = record['geometry']['silhouette']['iou'] is not None and record['geometry']['silhouette']['iou'] >= minimum
            passed = structural['status'] == 'passed' and silhouette_ok
            record['geometry'].update(status='passed_annotated_checks' if passed else 'failed',
                                      min_iou=minimum, silhouette_passed=bool(silhouette_ok))
            if not passed:
                record.update(appearance=None, appearance_status='blocked_by_geometry', reliable_pixels=0)
                record['interior_reference_fraction'] = 0.
                interior[:] = False
            elif interior.sum() < 16 or interior.sum()/max(1, target.sum()) < part.get('min_interior_fraction', .1):
                record.update(appearance=None, appearance_status='insufficient_interior_overlap', reliable_pixels=0)
                interior[:] = False
            else:
                stats = masked_appearance(reference, render, interior)
                lab = [cv2.cvtColor(im.astype(np.float32)/255, cv2.COLOR_RGB2LAB) for im in [reference,render]]
                stats['signed_luminance_difference'] = float(np.median(lab[1][...,0][interior])-np.median(lab[0][...,0][interior]))
                record.update(appearance=stats, reliable_pixels=int(interior.sum()))
                record['interior_reference_fraction'] = float(interior.sum()/max(1, target.sum()))
        for key, mask in [('reference_mask', target), ('render_mask', prediction),
                          ('reliable_interior', interior), ('geometry_mismatch', mismatch),
                          ('overlap_boundary_band', band)]:
            Image.fromarray(mask.astype(np.uint8)*255).save(directory/f'{key}.png')
        overlay = mask_overlay(target, prediction)
        Image.fromarray(overlay).save(directory/'mask_overlay.png')
        error = np.zeros_like(reference)
        lab = [cv2.cvtColor(im.astype(np.float32)/255, cv2.COLOR_RGB2LAB) for im in [reference, render]]
        distance = np.linalg.norm(lab[0]-lab[1], axis=2)
        heat = cv2.cvtColor(cv2.applyColorMap((np.clip(distance/50, 0, 1)*255).astype(np.uint8),
                                             cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        error[interior] = heat[interior]
        Image.fromarray(error).save(directory/'interior_color_error.png')
        union = target | prediction
        ys, xs = np.where(union)
        x0, y0 = max(0, xs.min()-8), max(0, ys.min()-8)
        x1, y1 = min(reference.shape[1], xs.max()+9), min(reference.shape[0], ys.max()+9)
        images = [reference, render, overlay, error]
        canvas = Image.new('RGB', ((x1-x0)*4, y1-y0+24), 'white')
        draw = ImageDraw.Draw(canvas)
        color_label = 'Appearance blocked' if record['appearance_status']=='blocked_by_geometry' else 'Interior color error'
        for j, (label, im) in enumerate(zip(['Reference', 'Render', 'Shape mismatch', color_label], images)):
            canvas.paste(Image.fromarray(im[y0:y1, x0:x1]), (j*(x1-x0), 24))
            draw.text((j*(x1-x0)+3, 5), label, fill='black')
        canvas.save(directory/'comparison.png')
        record.update(name=part['name'], objects=part['objects'], object_indices=selected,
                      artifacts=str(directory.resolve()), mask_source=part.get('mask_source', 'user_supplied'),
                      reference_mask_sha256=part['reference_mask_sha256'])
        (directory/'report.json').write_text(json.dumps(record, indent=2, allow_nan=False))
        reports.append(record)
    return {'parts': reports, 'metric_version': 'matched_parts_v2_structure',
            'mask_backend': 'blender_workbench_opaque_visibility',
            'unknown_id_pixels': int((indices < 0).sum()),
            'scope': 'Visible Blender object masks; color is evaluated only on shared eroded interiors. '
                     'Geometry mismatch and boundary pixels are excluded from appearance. '
                     'Interior color does not identify the unique physical material or lighting. '
                     'Masks describe opaque primary visibility; transparency, motion blur, and DOF are not matched.'}


def run_part_evaluation(config_path, out_dir, *, blender=None):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    reference = np.asarray(Image.open(config_path.parent/config['reference']).convert('RGB'))
    mappings = load_mappings(config, config_path.parent, reference.shape[:2])
    out = Path(out_dir).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('output must be new or empty')
    blend = (config_path.parent/config['blend']).resolve()
    if not blend.is_file():
        raise ValueError('blend does not exist')
    executable = find_blender_executable(blender)
    if not executable:
        raise ValueError('Blender executable required')
    out.mkdir(parents=True, exist_ok=True)
    request = dict(blend=str(blend), state=[], samples=config.get('samples', 32),
                   required_supports=config.get('required_supports', []),
                   inspection_objects=sorted({n for p in config['parts'] for n in p['objects']}),
                   spatial_constraints=config.get('spatial_constraints', []),
                   render=str(out/'render.png'), receipt=str(out/'receipt.json'),
                   object_ids=str(out/'object_ids.png'))
    if type(request['samples']) is not int or not 1 <= request['samples'] <= 4096:
        raise ValueError('invalid sample count')
    (out/'request.json').write_text(json.dumps(request, indent=2))
    worker = Path(__file__).with_name('blender_worker.py')
    proc = subprocess.run([executable, '-b', '--factory-startup', '--python-exit-code', '1',
                           '--python', str(worker), '--', str(out/'request.json')],
                          capture_output=True, text=True, timeout=600)
    (out/'blender.log').write_text(proc.stdout+'\n'+proc.stderr, encoding='utf-8')
    if proc.returncode or not (out/'receipt.json').exists():
        raise RuntimeError('Blender failed; inspect '+str(out/'blender.log'))
    receipt = json.loads((out/'receipt.json').read_text())
    indices = read_object_indices(out/'object_ids.png', receipt['object_palette'])
    np.save(out/'object_ids.npy', indices)
    render = np.asarray(Image.open(out/'render.png').convert('RGB'))
    report = evaluate_mappings(reference, render, indices, receipt['object_ids'], mappings, out)
    report['spatial'] = audit_spatial_constraints(receipt['world_geometry'], config.get('spatial_constraints', []),
        required_supports=config.get('required_supports', []), support_exemptions=config.get('support_exemptions'))
    if report['spatial']['status'] == 'failed':
        report['geometry_status'] = 'failed_spatial_constraints'
    (out/'config.json').write_text(json.dumps(config, indent=2))
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
