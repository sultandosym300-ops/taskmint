import pytest

from research.intelligence import choose_next, fallback_decision, infer_hypotheses


def test_hypothesis_requires_replication_before_support():
    rows = [{'hypothesis_id': 'lower_decay', 'seed': 2, 'validation_gain': .2,
             'interval_low': .1, 'interval_high': .3, 'completed': True}]
    result = infer_hypotheses(rows)
    assert result[0]['status'] == 'INCONCLUSIVE'
    assert result[0]['replicates'] == 1


def test_hypothesis_detects_conflicting_seed_evidence():
    rows = [{'hypothesis_id': 'lower_decay', 'seed': seed, 'validation_gain': gain,
             'interval_low': low, 'interval_high': high, 'completed': True}
            for seed, gain, low, high in [(1, .2, .05, .3), (2, -.1, -.2, .01), (3, .15, .03, .27)]]
    assert infer_hypotheses(rows)[0]['status'] == 'CONFLICTING_EVIDENCE'


def test_next_decision_explores_unseen_candidate_and_replays_deterministically():
    candidates = [{'lr': .001}, {'lr': .01}]
    history = [{'params': {'lr': .001}, 'validation_gain': .02, 'cpu_seconds': 1., 'seed': 3, 'completed': True}]
    a = choose_next(candidates, history, remaining_budget=1., seed=19)
    b = choose_next(candidates, history, remaining_budget=1., seed=19)
    assert a == b
    assert a['chosen'] == {'lr': .01}
    assert a['information_value'] > 0
    assert a['alternatives']


def test_next_decision_stops_at_zero_budget_and_refuses_test_leakage():
    assert choose_next([{'lr': .01}], [], remaining_budget=0)['chosen'] is None
    with pytest.raises(ValueError, match='test'):
        choose_next([{'lr': .01}], [{'params': {'lr': .01}, 'validation_gain': 1, 'test_loss': .1}], 1)


def test_next_decision_stops_when_estimated_candidate_cost_exceeds_budget():
    candidate = {'lr': .01, 'estimated_cost_seconds': 5.}
    decision = choose_next([candidate], [], remaining_budget=1.)
    assert decision['chosen'] is None
    assert decision['stop_reason'] == 'estimated_cost_exceeds_remaining_budget'


def test_seeded_ties_do_not_systematically_lock_one_learning_rate_family():
    candidates = [{'lr': lr, 'decay': .0001} for lr in (.0005, .003, .015)]
    first_choices = [choose_next(candidates, [], remaining_budget=10., seed=seed)['chosen']['lr']
                     for seed in range(30)]
    assert len(set(first_choices)) == 3


def test_next_decision_uses_validation_evidence_from_related_parameters():
    candidates = [{'lr': .0005, 'decay': .02}, {'lr': .015, 'decay': .02}]
    history = [
        {'params': {'lr': .0005, 'decay': .0001}, 'validation_gain': -.2, 'cpu_seconds': .2, 'seed': 1},
        {'params': {'lr': .0005, 'decay': .0002}, 'validation_gain': -.1, 'cpu_seconds': .2, 'seed': 2},
        {'params': {'lr': .015, 'decay': .0001}, 'validation_gain': .3, 'cpu_seconds': .2, 'seed': 1},
    ]
    decision = choose_next(candidates, history, remaining_budget=1., seed=0)
    assert decision['chosen']['lr'] == .015
    assert decision['family_evidence']['lr']['0.0005']['mean_validation_gain'] == pytest.approx(-.15)
    assert decision['family_evidence']['lr']['0.015']['mean_validation_gain'] == pytest.approx(.3)


def test_fallback_stops_only_after_declared_non_improvement_streak():
    assert fallback_decision([{'validation_gain': -.1}, {'validation_gain': 0.}, {'validation_gain': -.2}])['fallback']
    assert not fallback_decision([{'validation_gain': -.1}, {'validation_gain': .01}, {'validation_gain': -.2}])['fallback']


def test_corrupted_history_is_rejected_and_ablation_variants_are_deterministic():
    with pytest.raises(ValueError, match='finite'):
        choose_next([{'lr': .003}], [{'params': {'lr': .003}, 'validation_gain': float('nan')}], 1.)
    candidates = [{'lr': .003}, {'lr': .015}]
    first = choose_next(candidates, [], 1., seed=6, variant='validation_only')
    replay = choose_next(candidates, [], 1., seed=6, variant='validation_only')
    assert first == replay
    with pytest.raises(ValueError, match='variant'):
        choose_next(candidates, [], 1., variant='unknown')
