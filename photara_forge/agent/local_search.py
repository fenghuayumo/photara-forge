"""Bounded, reproducible inner search for visual parameter proposals."""
from __future__ import annotations

import numpy as np

from photara_forge.evaluator.report import score_report


def search_actions(scene, actions, controller, baseline, *, budget=5):
    """Try the proposal and backtracking steps from the same historical best.

    Never relax the controller's geometry or regression gates. Failed candidates
    remain in the receipt; no intermediate candidate mutates the input scene.
    """
    from photara_forge.agent.visual_loop import apply_actions

    if type(budget) is not int or not 1 <= budget <= 16:
        raise ValueError('search budget must be an integer in 1..16')
    apply_actions(scene, actions)  # validate the entire proposal before searching
    identities = [(a['part_id'], a['parameter']) for a in actions]
    if len(set(identities)) != len(identities):
        raise ValueError('duplicate parameter actions')
    start_score = score_report(baseline)
    winner = None
    records = []
    for index in range(budget):
        fraction = 0.5 ** index
        trial = []
        for action in actions:
            current = scene.part(action['part_id']).get_value(action['parameter'])
            trial.append({**action, 'value': current + fraction * (action['value'] - current)})
        try:
            candidate = apply_actions(scene, trial)
            outcome = controller._evaluate(candidate)
            score = score_report(outcome.report)
            eligible, reason = controller._judge(
                baseline, outcome.report, controller._hard_violations(candidate, outcome.report),
                start_score, score)
            record = dict(index=index, fraction=fraction, actions=trial,
                          score=float(score) if np.isfinite(score) else None,
                          eligible=eligible, reason=reason)
            if eligible and (winner is None or score > winner['score']):
                winner = dict(scene=candidate, outcome=outcome, score=score,
                              actions=trial, index=index, reason=reason)
        except Exception as exc:
            record = dict(index=index, fraction=fraction, actions=trial,
                          eligible=False, score=None, reason=f'{type(exc).__name__}: {exc}')
        records.append(record)
    return winner, {'budget': budget, 'candidates': records,
                    'selected_index': winner['index'] if winner else None}
