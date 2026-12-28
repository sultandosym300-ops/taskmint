import pytest

from research.design import validate_protocol
from research.validation import analyze_paired_continuous, holm_adjust, paired_t_required_sample_size
from research.hypotheses import evaluate_hypothesis_status


def protocol():
    return {
        'design_type': 'controlled', 'datasets': ['wine'], 'seeds': [1, 2, 3, 4, 5],
        'methods': ['taskmint_cold', 'optuna'], 'baseline': 'taskmint_cold',
        'metric': 'log_loss', 'trials': 2, 'epochs': 4, 'seconds': 5.,
        'analysis': {'template': 'paired_continuous_t_v1', 'primary_arm': 'optuna', 'control_arm': 'taskmint_cold',
                     'alpha': .05, 'family': ['optuna'], 'practical_effect_threshold': .01,
                     'power_target': .8, 'variance_evidence_id': 'prior-variance', 'multiplicity': 'none_predeclared_single_comparison'},
        'max_retries': 1, 'dependencies': [], 'test_evaluation': 'sealed_once_after_freeze'
        , 'source_manifest': {'source_snapshot_id': 'snapshot', 'sha256': 'a' * 64},
        'dataset_manifest': {'dataset': 'wine', 'sha256': 'b' * 64}
    }


def test_protocol_rejects_test_fields_and_missing_analysis_or_controls():
    value = protocol()
    assert validate_protocol(value, snapshot_available=True, available_variance_evidence_ids={'prior-variance'})['valid']
    leaked = protocol() | {'test_loss': .1}
    assert not validate_protocol(leaked, snapshot_available=True)['valid']
    missing = protocol() | {'baseline': None}
    assert not validate_protocol(missing, snapshot_available=True)['valid']


def test_paired_analysis_requires_complete_independent_pairs_and_returns_effect_interval():
    values = [{'replicate_id': str(i), 'arm': arm, 'value': val}
              for i, pair in enumerate([(1., .8), (1.2, .9), (.9, .7), (1.1, .9), (1.3, 1.)])
              for arm, val in [('control', pair[0]), ('candidate', pair[1])]]
    result = analyze_paired_continuous(values, 'control', 'candidate', .01)
    assert result['status'] == 'ANALYZED'
    assert result['n_pairs'] == 5
    assert result['effect']['mean_candidate_minus_control'] < 0
    assert len(result['interval_95']) == 2
    assert analyze_paired_continuous(values[:8], 'control', 'candidate', .01)['status'] == 'INSUFFICIENT_DATA'


def test_retries_do_not_count_as_replicates_and_raw_rows_cannot_confirm():
    result = evaluate_hypothesis_status({'required_replicates': 5, 'expected_direction': 'lower', 'practical_effect_threshold': .05},
        [{'replicate_id': str(i), 'attempt_id': 'retry-' + str(i), 'candidate_minus_control': -.2, 'ci_low': -.3, 'ci_high': -.1, 'valid_design': True} for i in range(4)])
    assert result['status'] == 'INCONCLUSIVE'
    rows = [{'replicate_id': str(i), 'attempt_id': 'attempt-' + str(i), 'candidate_minus_control': -.2, 'ci_low': -.3, 'ci_high': -.1, 'valid_design': True} for i in range(5)]
    rows.append({'replicate_id': '0', 'attempt_id': 'attempt-retry', 'candidate_minus_control': -.2, 'ci_low': -.3, 'ci_high': -.1, 'valid_design': True})
    assert evaluate_hypothesis_status({'required_replicates': 5, 'expected_direction': 'lower', 'practical_effect_threshold': .05}, rows)['status'] == 'INSUFFICIENT_DATA'


def test_forged_rows_cannot_create_a_supported_hypothesis():
    rows = [{'replicate_id': str(i), 'attempt_id': 'attempt-' + str(i),
             'candidate_minus_control': -.2, 'ci_low': -.3, 'ci_high': -.1,
             'valid_design': True, 'independent_unit': f'unit-{i}',
             'variance_verified': True, 'power_verified': True}
            for i in range(5)]
    result = evaluate_hypothesis_status(
        {'required_replicates': 5, 'expected_direction': 'lower',
         'practical_effect_threshold': .05, 'valid_design': True}, rows)
    assert result['status'] in {'INCONCLUSIVE', 'INSUFFICIENT_DATA'}


def test_holm_adjustment_is_deterministic_and_monotone_in_sorted_order():
    adjusted = holm_adjust([.04, .001, .02])
    assert adjusted == pytest.approx([.04, .003, .04])


def test_paired_sample_size_uses_predeclared_effect_variance_alpha_and_power():
    basis = paired_t_required_sample_size(.2, .5, alpha=.05, power=.8)
    assert basis['required_pairs'] > 5
    assert basis['achieved_power'] >= .8
    assert basis['method'] == 'noncentral paired-t two-sided'
    with pytest.raises(ValueError):
        paired_t_required_sample_size(.2, 0)
