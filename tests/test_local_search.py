from types import SimpleNamespace

import pytest

from photara_forge.agent.local_search import search_actions
from photara_forge.datasets.fixtures import make_mug_scene


def test_backtracking_recovers_overshoot_and_preserves_input(monkeypatch):
    scene = make_mug_scene()
    start = scene.part('body').get_value('outer_radius')
    target = start + .002
    monkeypatch.setattr('photara_forge.agent.local_search.score_report', lambda report: report.score)

    class Controller:
        def _evaluate(self, candidate):
            radius = candidate.part('body').get_value('outer_radius')
            return SimpleNamespace(report=SimpleNamespace(score=-abs(radius-target)))

        def _hard_violations(self, candidate, report):
            return candidate.validate()

        def _judge(self, before, after, violations, old, new):
            return (not violations and new > old, 'measured improvement')

    actions = [dict(part_id='body', parameter='outer_radius', value=start+.008)]
    winner, receipt = search_actions(scene, actions, Controller(), SimpleNamespace(score=-.002), budget=4)
    assert winner['actions'][0]['value'] == pytest.approx(target)
    assert receipt['selected_index'] == 2
    assert not receipt['candidates'][0]['eligible']
    assert scene.part('body').get_value('outer_radius') == start


def test_shell_evidence_does_not_hide_inverted_component():
    import trimesh
    from photara_forge.evaluator.mesh_quality import mesh_quality, aggregate_mesh_quality, hard_constraint_violations
    large = trimesh.creation.box(extents=[3, 3, 3])
    small = trimesh.creation.box()
    small.invert()
    small.apply_translation([5, 0, 0])
    quality = mesh_quality(trimesh.util.concatenate([large, small]))
    assert quality['volume'] > 0
    assert any(shell['signed_volume'] < 0 for shell in quality['shells'])
    broken = large.copy()
    broken.faces[0] = broken.faces[0][::-1]
    assert 'inconsistent_winding' in hard_constraint_violations(aggregate_mesh_quality({'body': broken}))


def test_visual_search_replays_winner_and_requires_next_review(tmp_path):
    from photara_forge.agent.visual_loop import run_visual_alignment
    from photara_forge.datasets.fixtures import create_reference_bundle, make_reference_cameras
    scene = make_mug_scene()
    target = scene.clone()
    radius = scene.part('body').get_value('outer_radius')
    target.set_parameter('body', 'outer_radius', radius + .002)
    scene.save(tmp_path / 'scene.json')
    create_reference_bundle(target, make_reference_cameras(32, 32), tmp_path / 'reference')

    def review(request):
        return dict(diagnosis='increase body radius', done=False,
                    actions=[dict(part_id='body', parameter='outer_radius', value=radius+.008)])

    result = run_visual_alignment(tmp_path/'scene.json', tmp_path/'reference'/'bundle.json',
                                  tmp_path/'run', review=review, rounds=1,
                                  resolution=32, search_budget=4)
    assert result['history'][0]['accepted']
    assert result['history'][0]['actions'][0]['value'] == pytest.approx(radius+.002)
    assert result['status'] == 'needs_review'
    assert not result['visual_approved']
    assert (tmp_path/'run'/'round_000'/'search.json').exists()
    assert all(len(image['sha256']) == 64 for image in result['images'])
