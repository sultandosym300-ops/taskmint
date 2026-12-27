"""Paired equal-interaction-budget study with untouched final test worlds."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import platform
from importlib.metadata import version
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worlds10.engine import WorldSpec
from worlds10.learning import Policy, STRATEGIES, train, evaluate, INFERENCE_CODE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=4096)
    parser.add_argument('--seeds', type=int, nargs='+', default=[11, 23, 37])
    parser.add_argument('--output', type=Path, default=Path('examples/worlds10/benchmark'))
    parser.add_argument('--include-sb3', action='store_true', help='Also run optional installed Stable-Baselines3 PPO')
    parser.add_argument('--sb3-only', action='store_true', help='Append SB3 results to an existing completed four-strategy report')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    spec = WorldSpec(obstacles=5, horizon=120)
    rows, runs = [], []
    final_seeds = [2_000_001, 2_000_019, 2_000_043, 2_000_079]
    started = time.monotonic()
    prior_seconds = 0.
    if args.sb3_only:
        previous = json.loads((args.output/'report.json').read_text(encoding='utf-8'))
        if previous['training_steps_per_run'] != args.steps or previous['training_seeds'] != args.seeds:
            raise ValueError('SB3 extension must match original steps and seeds')
        runs = [r for r in previous['runs'] if r['strategy'] != 'sb3_ppo']
        with (args.output/'episodes.csv').open(encoding='utf-8') as source:
            rows = [row for row in csv.DictReader(source) if row['strategy'] != 'sb3_ppo']
        prior_seconds = previous['total_seconds']
    strategies = ('sb3_ppo',) if args.sb3_only else (*STRATEGIES, 'sb3_ppo') if args.include_sb3 else STRATEGIES
    if (args.sb3_only or args.include_sb3) and args.steps % 256:
        raise ValueError('SB3 comparison requires a budget divisible by 256 for exactly equal learning steps')
    for seed in args.seeds:
        initial = evaluate(spec, Policy(seed), final_seeds)
        for strategy in strategies:
            directory = args.output/f'{strategy}-{seed}'
            if strategy == 'sb3_ppo':
                from worlds10.sb3_baseline import run_sb3
                result = run_sb3(spec, args.steps, seed, final_seeds, directory)
                final = result['final']
            else:
                result = train(spec, args.steps, seed, strategy, directory)
                policy = Policy.from_dict(result['policy'])
                (directory/'policy.json').write_text(json.dumps(result['policy'], indent=2), encoding='utf-8')
                (directory/'inference.py').write_text(INFERENCE_CODE, encoding='utf-8')
                final = evaluate(spec, policy, final_seeds)
            record = {'seed': seed, 'strategy': strategy, 'training_steps': result['training_steps'],
                      'validation_steps': result['validation_steps'], 'seconds': result['training_seconds'],
                      'initial_success_rate': initial['success_rate'], 'initial_return': initial['mean_return'],
                      'success_rate': final['success_rate'], 'mean_return': final['mean_return'],
                      'mean_collisions': final['mean_collisions']}
            runs.append(record)
            rows.extend(dict(row, training_seed=seed, strategy=strategy, split='held_out_final_test') for row in final['rows'])
            print(json.dumps(record), flush=True)
    comparisons = []
    adaptive = {r['seed']: r for r in runs if r['strategy'] == 'adaptive'}
    all_strategies = list(dict.fromkeys(r['strategy'] for r in runs))
    for strategy in [name for name in all_strategies if name != 'adaptive']:
        differences = [adaptive[r['seed']]['success_rate']-r['success_rate'] for r in runs if r['strategy'] == strategy]
        bootstrap = np.random.default_rng(73).choice(differences, (10000,len(differences)), replace=True).mean(axis=1)
        comparisons.append({'baseline': strategy, 'paired_success_difference': float(np.mean(differences)),
                            'paired_differences': differences, 'sample_count': len(differences),
                            'paired_bootstrap_95_interval': np.quantile(bootstrap,[.025,.975]).tolist()})
    report = {'protocol': 'worlds10-real-mujoco-v1', 'spec': spec.model_dump(), 'training_seeds': args.seeds,
              'final_test_seeds': final_seeds, 'training_seed_range': [0,999999], 'validation_seed_range': [1000000,1999999],
              'training_steps_per_run': args.steps, 'strategies': all_strategies, 'runs': runs,
              'paired_comparisons': comparisons, 'total_seconds': prior_seconds+time.monotonic()-started,
              'environment': {'python':platform.python_version(),'mujoco':version('mujoco'),'numpy':np.__version__,'device':'CPU',
                              'stable_baselines3':version('stable-baselines3') if 'sb3_ppo' in all_strategies else None},
              'final_test_used_for_curriculum': False,
              'conclusion': 'Observed small local study; adaptive superiority is not established. See paired measurements.',
              'limitations': ['Ground sliding-body navigation only', 'Linear policy', 'Small seed sample',
                              'Generated distributions share a scene compiler', 'Simulation does not establish real robot safety',
                              'SB3 uses standard clipped Gaussian actions and trainable variance; custom policy uses tanh and fixed variance',
                              'SB3 receives equal learning steps but no curriculum validation; CPU/wall time is not matched',
                              'Three-seed bootstrap intervals are exploratory; concurrent local work affects wall timings']}
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (args.output/'episodes.csv').open('w', newline='', encoding='utf-8') as source:
        writer = csv.DictWriter(source, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (args.output/'runs.csv').open('w', newline='', encoding='utf-8') as source:
        writer = csv.DictWriter(source, fieldnames=list(runs[0])); writer.writeheader(); writer.writerows(runs)


if __name__ == '__main__': main()
