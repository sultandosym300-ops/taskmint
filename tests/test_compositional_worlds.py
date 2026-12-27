import pytest

from worlds.compositional import generate, solve, verify, twin, practice, benchmark


@pytest.mark.parametrize('family', ['logistics', 'laboratory', 'arithmetic', 'physics'])
def test_generated_worlds_have_verified_compositional_solutions(family):
    for seed in range(24):
        task = generate(family, seed)
        result = verify(task, solve(task))
        assert result['passed'], (task, result)
        assert len(solve(task)) >= 3
        assert not verify(task, ['override'] + solve(task))['passed']
        assert not verify(task, solve(task)[1:])['passed']
        other = twin(task)
        assert other['id'] != task['id']
        assert verify(other, solve(other))['passed']


def test_verifier_does_not_accept_partial_or_repeated_completion():
    task = generate('physics', 71)
    assert not verify(task, solve(task)[:-1])['passed']
    assert not verify(task, solve(task) + ['commit'])['passed']
    broken = solve(task).copy()
    broken[1] = 'answer:999999'
    assert not verify(task, broken)['passed']


def test_practice_targets_measured_skill_without_using_evaluation_seeds():
    task = generate('laboratory', 2)
    failed = verify(task, ['commit'])
    rows = practice([failed], seed=13, count=8)
    assert all(row['target_skill'] == 'inspection' for row in rows)
    assert len({row['task']['id'] for row in rows}) == 8
    study = benchmark(seed=11, episodes=12)
    assert study['training_seeds_disjoint']
    assert study['policy_type'] == 'learned procedural rule selection; no language model training'
    assert all(row['candidate_passes'] == 12 for row in study['transfer'].values())
