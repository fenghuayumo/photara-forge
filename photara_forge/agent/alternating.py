"""Alternate layout and shape blocks with scene-level transactional acceptance."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from photara_forge.agent.controller import ControllerConfig, GeometryAgentController
from photara_forge.agent.layout import optimize_parameter_block
from photara_forge.evaluator.report import evaluate_scene, score_report
from photara_forge.scene.graph import SceneGraph


@dataclass
class AlternatingConfig:
    rounds: int = 4
    layout_evaluations: int = 60
    shape_evaluations: int = 60
    patience: int = 2
    spatial_weight: float = 10.
    max_repair_score_drop: float = .01

    def validate(self):
        for name in ('rounds', 'layout_evaluations', 'shape_evaluations', 'patience'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not np.isfinite(self.spatial_weight) or self.spatial_weight <= 0:
            raise ValueError('spatial_weight must be positive and finite')
        if not np.isfinite(self.max_repair_score_drop) or self.max_repair_score_drop < 0:
            raise ValueError('max_repair_score_drop must be finite and nonnegative')


def _scopes(scene):
    available = set()
    for part in scene.parts.values():
        for key in part.modifiable_parameters:
            if key in part.protected_parameters:
                continue
            if key not in part.parameter_bounds:
                raise ValueError(f'{part.id}.{key} requires bounds')
            low, high = part.parameter_bounds[key]
            value = part.get_value(key)
            if not np.isfinite([low, high, value]).all() or not low <= value <= high:
                raise ValueError(f'invalid bounds or initial value for {part.id}.{key}')
            if key.startswith('transform.scale.') and low <= 0:
                raise ValueError('scale bounds must be positive')
            if high > low:
                available.add('layout' if key.startswith('transform.') else 'shape')
    return available


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def align_alternating(scene, reference, *, out_dir, config=None, acceptance_config=None):
    """Use fixed cameras and one evaluator for every block and final acceptance.

    Layout candidates keep shapes fixed. Shape candidates keep transforms fixed,
    then get a layout repair before any scene is committed. Failed proposals
    never become the starting state of the next round. An unaccepted initial
    scene may improve before it meets absolute image thresholds; hard geometry
    must pass at each commit. Final success always requires absolute acceptance.
    """
    config = config or AlternatingConfig()
    config.validate()
    out = Path(out_dir).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('alternating output directory must be new or empty')
    if not reference:
        raise ValueError('at least one reference view is required')
    current = scene.clone()
    errors = current.validate()
    if errors:
        raise ValueError('invalid scene: ' + '; '.join(errors))
    scopes = _scopes(current)
    if not scopes:
        raise ValueError('no bounded modifiable shape or layout variables')
    gate_config = acceptance_config or ControllerConfig(capture=False, surface_sample_count=200)

    def evaluate(candidate):
        report = evaluate_scene(candidate, reference, capture=False,
            surface_sample_count=gate_config.surface_sample_count).report
        score = score_report(report)
        if not np.isfinite(score):
            raise ValueError('nonfinite scene score')
        return report, float(score)

    # Validate the initial scene before creating run artifacts.
    current_report, current_score = evaluate(current)
    controller = GeometryAgentController(current, reference, run_dir=out/'validation',
                                         config=gate_config)
    initial_score = current_score
    initial_report = current_report
    initial_acceptance = controller._acceptance(current, current_report)
    current.save(out/'initial_scene.json')
    current_report.save(out/'initial_report.json')
    snapshots = out/'checkpoints'
    snapshots.mkdir()
    current.save(snapshots/'0000_scene.json')
    current_report.save(snapshots/'0000_report.json')
    history = []
    accepted_count = 0
    stale_rounds = 0
    rounds_run = 0
    stop_reason = 'max_rounds'
    evaluation_count = 1

    def block(seed, scope, directory):
        nonlocal evaluation_count
        result = optimize_parameter_block(seed, reference, out_dir=directory,
            parameter_scope=scope, selection='proposal', config=gate_config,
            max_evaluations=(config.layout_evaluations if scope == 'layout' else config.shape_evaluations),
            spatial_weight=(0. if scope == 'shape' and 'layout' in scopes else config.spatial_weight))
        evaluation_count += result['evaluations']
        if 'scene' not in result:
            raise ValueError(f'{scope} search produced no evaluable scene')
        return SceneGraph.load(result['scene'])

    def save_result():
        # Only committed states reach these top-level artifacts.
        current.save(out/'scene.json')
        current_report.save(out/'report.json')
        acceptance = controller._acceptance(current, current_report)
        result = {'status': 'passed' if acceptance['passed'] else 'failed',
            'stop_reason': stop_reason, 'rounds_run': rounds_run,
            'accepted_count': accepted_count, 'evaluations': evaluation_count,
            'initial_score': initial_score, 'image_score': current_score,
            'initial_acceptance': initial_acceptance, 'acceptance': acceptance,
            'spatial': current_report.spatial, 'history': history,
            'config': asdict(config), 'acceptance_config': asdict(gate_config),
            'available_scopes': sorted(scopes),
            'scene': str(out/'scene.json'), 'report': str(out/'report.json'),
            'scope': 'Fixed reference cameras; declared editable parameters and spatial contracts only.'}
        _write(out/'alternating_result.json', result)
        return result

    save_result()
    for round_index in range(1, config.rounds+1):
        rounds_run = round_index
        round_accepted = 0
        for scope in ('layout', 'shape'):
            if scope not in scopes:
                continue
            directory = out/'rounds'/f'{round_index:03d}'/scope
            before_score = current_score
            entry = {'round': round_index, 'stage': scope, 'score_before': before_score,
                     'accepted': False, 'parent_checkpoint': accepted_count,
                     'directory': str(directory)}
            try:
                candidate = block(current, scope, directory/'proposal')
                if scope == 'shape' and 'layout' in scopes:
                    candidate = block(candidate, 'layout', directory/'layout_repair')
                evaluation_count += 1
                report, score = evaluate(candidate)
                violations = controller._hard_violations(candidate, report)
                restoring = (bool(controller._hard_violations(current, current_report))
                             and not violations)
                allowed, reason = controller._judge(current_report, report, violations,
                    current_score, score, require_improvement=not restoring)
                # Bound the cost of restoring physical validity; ordinary updates
                # must improve the score, so accepted rounds cannot drift freely.
                if allowed and restoring and score < current_score-config.max_repair_score_drop:
                    allowed, reason = False, 'physical repair exceeded image score regression budget'
                if allowed:
                    # Also guard against cumulative depth/normal/part regressions
                    # relative to the initial reference fit, not just one step.
                    allowed, reason = controller._judge(initial_report, report, violations,
                        initial_score, score, require_improvement=False)
                acceptance = controller._acceptance(candidate, report)
                if (allowed and controller._acceptance(current, current_report)['passed']
                        and not acceptance['passed']):
                    allowed, reason = False, 'candidate lost previously achieved final acceptance'
                entry.update(score_after=score, reason=reason, violations=violations,
                             acceptance=acceptance, spatial=report.spatial)
                candidate.save(directory/'candidate_scene.json')
                report.save(directory/'candidate_report.json')
                if allowed:
                    candidate.parent_version = current.version
                    candidate.version = current.version+1
                    report.scene_version = candidate.version_label
                    current, current_report, current_score = candidate, report, score
                    accepted_count += 1
                    round_accepted += 1
                    entry.update(accepted=True, checkpoint=accepted_count,
                        reason='restored hard geometry constraints' if restoring else reason)
                    current.save(snapshots/f'{accepted_count:04d}_scene.json')
                    current_report.save(snapshots/f'{accepted_count:04d}_report.json')
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                entry.update(reason=f'{type(exc).__name__}: {exc}', execution_status='failed')
            history.append(entry)
            save_result()
        stale_rounds = 0 if round_accepted else stale_rounds+1
        if stale_rounds >= config.patience:
            stop_reason = 'no_improvement'
            break
        if current_score >= 1.-1e-8 and controller._acceptance(current, current_report)['passed']:
            stop_reason = 'reference_matched'
            break
    return save_result()
