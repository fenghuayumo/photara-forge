"""Deterministic coordinate search over declared appearance candidates."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from photara_forge.appearance.metrics import compare_regions
from photara_forge.appearance.parts import load_mappings, read_object_indices, evaluate_mappings
from photara_forge.appearance.material_priors import (
    MATERIAL_INPUT_SIZES, normalize_material_priors, material_refinement_parameters,
    guard_material_parameter,
)
from photara_forge.scene.spatial import audit_spatial_constraints
from photara_forge.blender_backend.executor import find_blender_executable


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def validate_parameter(p):
    kind, prop = p['kind'], p['property']
    allowed = {'material': MATERIAL_INPUT_SIZES,
               'scene': {'exposure': 1}, 'world': {'Color': 4, 'Strength': 1},
               'light': {'energy': 1, 'color': 3, 'size': 1, 'location': 3, 'rotation_euler': 3}}
    if kind not in allowed or prop not in allowed[kind]:
        raise ValueError('unsupported appearance parameter')
    if kind in {'material', 'light'} and not isinstance(p.get('name'), str):
        raise ValueError('target name required')
    low, high = np.asarray(p['bounds'], dtype=float)
    size = allowed[kind][prop]
    shape = () if size == 1 else (size,)
    if low.shape not in [(), shape] or high.shape not in [(), shape]:
        raise ValueError('invalid bounds shape')
    if not np.isfinite([low, high]).all() or np.any(low > high):
        raise ValueError('invalid bounds')
    if not isinstance(p['values'], list) or not 1 <= len(p['values']) <= 32:
        raise ValueError('provide 1..32 candidate values')
    for value in p['values']:
        array = np.asarray(value)
        if array.dtype.kind not in 'iuf' or array.shape != shape or not np.isfinite(array).all():
            raise ValueError('candidate must have finite numeric values with correct shape')
        if np.any(array < low) or np.any(array > high):
            raise ValueError('candidate outside declared bounds')
        if prop in {'Base Color', 'Color', 'color', 'Roughness', 'Metallic', 'Specular IOR Level',
                    'Transmission Weight', 'Coat Weight', 'Coat Roughness'}:
            if np.any(array < 0) or np.any(array > 1):
                raise ValueError('color and surface values must be in 0..1')
        if prop in {'Strength', 'energy', 'size'} and np.any(array < 0):
            raise ValueError('light strength and size must be nonnegative')
        if prop == 'IOR' and not 1 <= float(array) <= 3:
            raise ValueError('IOR must be in 1..3')


def judge_candidate(initial, best, candidate, minimum, tolerance):
    # Guard against both a single-step regression and cumulative regional drift.
    initial_regions = {r['name']: r['loss'] for r in initial['regions']}
    best_regions = {r['name']: r['loss'] for r in best['regions']}
    regressed = [r['name'] for r in candidate['regions']
                 if r['loss'] > min(initial_regions[r['name']], best_regions[r['name']])+tolerance]
    return candidate['loss'] < best['loss']-minimum and not regressed, regressed


def run_appearance(config_path, out_dir, *, blender=None):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    def resolve(value):
        return str((config_path.parent / value).resolve())
    blend, reference_path = resolve(config['blend']), resolve(config['reference'])
    if not Path(blend).is_file():
        raise ValueError('input blend is missing')
    reference = np.asarray(Image.open(reference_path).convert('RGB'))
    if config.get('parts') and config.get('regions'):
        raise ValueError('choose mapped parts or polygon regions')
    mappings = load_mappings(config, config_path.parent, reference.shape[:2]) if config.get('parts') else None
    if mappings is None:
        compare_regions(reference, reference, config['regions'])
    if config.get('material_assessments') and config.get('material_priors'):
        raise ValueError('choose a material assessment file or inline material_priors')
    assessment_source = None
    assessment_data = config.get('material_priors', [])
    if config.get('material_assessments'):
        assessment_path = Path(resolve(config['material_assessments']))
        assessment_data = json.loads(assessment_path.read_text(encoding='utf-8-sig'))
        if isinstance(assessment_data, dict):
            assessment_data = assessment_data['assessments']
        assessment_source = {'path': str(assessment_path),
            'sha256': hashlib.sha256(assessment_path.read_bytes()).hexdigest()}
    priors = normalize_material_priors(assessment_data)
    declared = config.get('parameters', [])
    if not isinstance(declared, list):
        raise ValueError('parameters must be a list')
    declared_ids = [(p['kind'], p.get('name', ''), p['property']) for p in declared]
    if len(set(declared_ids)) != len(declared_ids):
        raise ValueError('duplicate parameters')
    # Explicit search declarations override defaults for the same material input.
    params = declared + [p for p in material_refinement_parameters(priors)
        if (p['kind'], p.get('name', ''), p['property']) not in declared_ids]
    if not 1 <= len(params) <= 64:
        raise ValueError('provide 1..64 parameters')
    for p in params:
        validate_parameter(p)
        guard_material_parameter(p, priors)
    ids = [(p['kind'], p.get('name', ''), p['property']) for p in params]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate parameters')
    rounds = config.get('rounds', 1)
    samples = config.get('samples', 32)
    budget = config.get('max_candidates', 32)
    if any(type(x) is not int for x in [rounds, samples, budget]) or not (1 <= rounds <= 8 and 1 <= samples <= 4096 and 1 <= budget <= 512):
        raise ValueError('invalid render budget')
    minimum = config.get('min_improvement', .01)
    tolerance = config.get('max_region_regression', .5)
    if not np.isfinite([minimum, tolerance]).all() or minimum <= 0 or tolerance < 0:
        raise ValueError('invalid acceptance thresholds')
    executable = find_blender_executable(blender)
    if not executable:
        raise ValueError('Blender executable required')
    out = Path(out_dir).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('output must be new or empty')
    out.mkdir(parents=True, exist_ok=True)
    write(out/'config.json', config)
    write(out/'material_assessments.json', {'source': 'agent_visual_assessment',
        'source_file': assessment_source,
        'assessments': priors, 'parameters': params,
        'scope': 'Visual material hypotheses with category-constrained PBR refinement; '
                 'SAM masks are localization evidence, not material ground truth.'})
    Image.fromarray(reference).save(out/'reference.png')
    source_hash = hashlib.sha256(Path(blend).read_bytes()).hexdigest()
    write(out/'inputs.json', dict(blend=blend, blend_sha256=source_hash,
                                reference=reference_path,
                                reference_sha256=hashlib.sha256(Path(reference_path).read_bytes()).hexdigest()))
    worker = Path(__file__).with_name('blender_worker.py')
    visibility_hash = None

    def render(directory, state, fingerprint=None, save=False, initialize=True):
        nonlocal visibility_hash
        directory.mkdir()
        if hashlib.sha256(Path(blend).read_bytes()).hexdigest() != source_hash:
            raise ValueError('source blend changed during search')
        request = dict(blend=blend, state=list(state.values()), fingerprint=fingerprint,
                       material_priors=priors if initialize else [],
                       inspection_objects=sorted(config.get('support_exemptions', {})),
                       required_supports=config.get('required_supports', []),
                       spatial_constraints=config.get('spatial_constraints', []),
                       samples=samples, render=str(directory/'render.png'),
                       receipt=str(directory/'receipt.json'),
                       object_ids=str(directory/'object_ids.png') if mappings else None,
                       save_blend=str(directory/'scene.blend') if save else None)
        write(directory/'request.json', request)
        proc = subprocess.run([executable, '-b', '--factory-startup', '--python-exit-code', '1',
                               '--python', str(worker), '--', str(directory/'request.json')],
                              capture_output=True, text=True, timeout=600)
        (directory/'blender.log').write_text(proc.stdout+'\n'+proc.stderr, encoding='utf-8')
        if proc.returncode or not (directory/'receipt.json').exists():
            raise RuntimeError('Blender failed; inspect '+str(directory/'blender.log'))
        receipt = json.loads((directory/'receipt.json').read_text())
        if fingerprint and receipt['fingerprint'] != fingerprint:
            raise ValueError('fixed scene fingerprint mismatch')
        candidate = np.asarray(Image.open(directory/'render.png').convert('RGB'))
        spatial = audit_spatial_constraints(receipt['world_geometry'], config.get('spatial_constraints', []),
            required_supports=config.get('required_supports', []), support_exemptions=config.get('support_exemptions'))
        if spatial['status'] == 'failed':
            write(directory/'report.json', {'geometry_status': 'failed_spatial_constraints', 'spatial': spatial})
            raise ValueError('spatial constraints failed; repair scene placement before appearance fitting')
        if mappings:
            indices = read_object_indices(directory/'object_ids.png', receipt['object_palette'])
            current_visibility = hashlib.sha256(indices.tobytes()).hexdigest()
            if visibility_hash is not None and current_visibility != visibility_hash:
                raise ValueError('visible object masks changed during appearance-only search')
            visibility_hash = current_visibility
            report = evaluate_mappings(reference, candidate, indices, receipt['object_ids'], mappings, directory)
            regions = []
            for (part, _), record in zip(mappings, report['parts']):
                if record['appearance'] is None:
                    write(directory/'report.json', report)
                    raise ValueError(record['appearance_status']+' for '+part['name']+
                                     '; repair geometry or reference mapping before appearance fitting')
                weight = part.get('weight', 1.)
                if isinstance(weight, bool) or not np.isfinite(weight) or weight <= 0:
                    raise ValueError('part weight must be positive and finite')
                regions.append(dict(name=part['name'], weight=float(weight),
                                    pixels=record['reliable_pixels'], **record['appearance']))
            report['regions'] = regions
            report['loss'] = float(np.average([r['loss'] for r in regions], weights=[r['weight'] for r in regions]))
        else:
            report = compare_regions(reference, candidate, config['regions'])
        report['spatial'] = spatial
        write(directory/'report.json', report)
        return report, receipt['fingerprint']

    pre_initialization = None
    if priors:
        pre_initialization, _ = render(out/'before_material_initialization', {},
                                        save=True, initialize=False)
    best, fingerprint = render(out/'initial', {}, save=True)
    initial = best
    state = {}
    history = []
    best_dir = out/'initial'
    stop = 'round_budget'
    for iteration in range(rounds):
        changed = False
        for p, identity in zip(params, ids):
            key = '|'.join(identity)
            for value in p['values']:
                if len(history) >= budget:
                    stop = 'candidate_budget'
                    break
                if key in state and value == state[key]['value']:
                    continue
                trial = dict(state)
                trial[key] = {k: p[k] for k in ['kind', 'property', 'name'] if k in p}
                trial[key]['value'] = value
                directory = out/f'candidate_{len(history):04d}'
                record = dict(round=iteration, action=trial[key], accepted=False)
                try:
                    report, _ = render(directory, trial, fingerprint, save=True)
                    accepted, regressions = judge_candidate(initial, best, report, minimum, tolerance)
                    record.update(loss_before=best['loss'], loss_after=report['loss'],
                                  accepted=accepted, regressed_regions=regressions)
                    if accepted:
                        best, state, best_dir = report, trial, directory
                        changed = True
                        write(out/'best.json', dict(state=state, report=best,
                                                    directory=str(best_dir), fingerprint=fingerprint))
                except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                    record['error'] = str(exc)
                history.append(record)
                write(directory/'decision.json', record)
                write(out/'history.json', history)
            if len(history) >= budget:
                break
        if len(history) >= budget or not changed:
            if not changed and stop != 'candidate_budget':
                stop = 'no_improvement'
            break
    # Deliver the exact winning render and blend, not a fresh stochastic rerender.
    shutil.copy2(best_dir/'scene.blend', out/'final.blend')
    shutil.copy2(best_dir/'render.png', out/'final.png')
    write(out/'best.json', dict(state=state, report=best, directory=str(best_dir), fingerprint=fingerprint))
    result = dict(status='improved' if best['loss'] < initial['loss']-minimum else 'unchanged',
                  stop_reason=stop, initial=initial, final=best, state=list(state.values()),
                  candidates=len(history), accepted=sum(r['accepted'] for r in history),
                  failed_candidates=sum('error' in r for r in history),
                  material_initialization={'status': 'applied' if priors else 'not_requested',
                      'assessments': priors, 'before': pre_initialization,
                      'initialized_loss': initial['loss']},
                  fingerprint=fingerprint, scope='Regional appearance improvement; visual review still required.')
    write(out/'result.json', result)
    # Full-frame and regional comparisons remain usable without the original run.
    before = Image.open(out/'initial'/'render.png').convert('RGB')
    after = Image.open(out/'final.png').convert('RGB')
    target = Image.fromarray(reference)
    canvas = Image.new('RGB', (target.width*3, target.height+24), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (label, im) in enumerate([('Reference', target), ('Initial', before), ('Best', after)]):
        canvas.paste(im, (i*target.width, 24))
        draw.text((i*target.width+8, 5), label, fill='black')
    canvas.save(out/'comparison.png')
    for i, region in enumerate(config.get('regions', [])):
        polygon = np.asarray(region['polygon'])
        x0, y0 = np.floor(polygon.min(axis=0)).astype(int)
        x1, y1 = np.ceil(polygon.max(axis=0)).astype(int)+1
        crops = [im.crop((x0, y0, x1, y1)) for im in [target, before, after]]
        panel = Image.new('RGB', ((x1-x0)*3, y1-y0))
        for j, crop in enumerate(crops):
            panel.paste(crop, (j*(x1-x0), 0))
        panel.save(out/f'region_{i:02d}.png')
    if mappings:
        for directory in best_dir.glob('part_*'):
            shutil.copytree(directory, out/'final_parts'/directory.name)
    return result
