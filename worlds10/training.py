"""Supervised-job bridge for Core's explicitly simulated navigation requests."""
import io
import json
import zipfile
import hashlib
import numpy as np

from .engine import WorldSpec, plan_world
from .learning import Policy, train, evaluate, INFERENCE_CODE, CONDITIONS


def promotion_gate(before, after, validation_passed):
    """One frozen candidate, paired worlds clustered by generator seed.

    Conditions for a seed share geometry/randomness and must never count as
    independent evidence. Six seeds provide only a conditional exploratory gate.
    """
    def index(report):
        result = {}
        for row in report['rows']:
            key = (int(row['seed']), row['condition'])
            if key in result: raise ValueError('Duplicate final-test pair')
            if not np.isfinite([row['return'], row['success']]).all():
                raise ValueError('Nonfinite final-test measurements')
            result[key] = row
        return result
    left, right = index(before), index(after)
    if set(left) != set(right): raise ValueError('Final-test worlds must be exactly paired')
    seeds = sorted({key[0] for key in left})
    if not seeds or any({key[1] for key in left if key[0] == seed} != set(CONDITIONS) for seed in seeds):
        raise ValueError('Each final-test seed must cover every predefined condition')
    gains = np.array([np.mean([right[seed,condition]['return']-left[seed,condition]['return'] for condition in CONDITIONS]) for seed in seeds])
    draws = np.random.default_rng(731).choice(gains, (4000,len(gains)), replace=True).mean(axis=1)
    interval = np.quantile(draws,[.025,.975]).tolist()
    guards = []
    for condition in CONDITIONS:
        baseline = float(np.mean([left[seed,condition]['return'] for seed in seeds]))
        candidate = float(np.mean([right[seed,condition]['return'] for seed in seeds]))
        success_delta = float(np.mean([right[seed,condition]['success']-left[seed,condition]['success'] for seed in seeds]))
        # Predeclared descriptive non-regression margin, not a simultaneous
        # confidence claim about five individual condition populations.
        margin = max(.25, .05*abs(baseline))
        guards.append({'condition':condition,'baseline_return':baseline,'candidate_return':candidate,
                       'return_gain':candidate-baseline,'return_regression_margin':margin,
                       'success_rate_change':success_delta,
                       'regression': bool(candidate < baseline-margin or success_delta < 0)})
    accepted = bool(validation_passed and len(seeds) >= 6 and interval[0] > 0 and not any(g['regression'] for g in guards))
    return {'accepted':accepted,'validation_passed':bool(validation_passed),'clusters':len(seeds),
            'episodes':len(left),'cluster_unit':'procedural_world_seed','paired_seed_return_gains':gains.tolist(),
            'mean_return_gain':float(gains.mean()),'interval':interval,'confidence':.95,'bootstrap_resamples':4000,
            'conditions':guards,'comparisons':1,'candidate_frozen_before_test':True,
            'final_test_used_for_selection':False,'final_test_used_for_promotion':True,
            'final_test_used_for_curriculum':False,
            'method':'Paired seed-cluster percentile bootstrap; one frozen candidate; condition return/success guards',
            'status':'conditional_exploratory_six_seed_simulation_gate',
            'reason':'Frozen candidate passed validation, independent gain and condition guards' if accepted else 'Independent improvement not confirmed; original retained',
            'statement':'Conditional exploratory evidence on this simulated seed bank; not general superiority, simultaneous condition confidence or real-world safety.'}


def bundle(policy, spec, evidence):
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('policy.json', json.dumps(policy.to_dict(), indent=2))
        archive.writestr('inference.py', INFERENCE_CODE)
        archive.writestr('world-spec.json', spec.model_dump_json(indent=2))
        archive.writestr('evidence.json', json.dumps(evidence, indent=2))
        archive.writestr('requirements.txt', 'numpy>=2.1,<3\n')
        archive.writestr('README.txt', 'TaskMint simulated planar-force navigation controller. Only numpy is needed for inference. Sensor order and units are in policy.json. Load Controller from inference.py and call predict(observation). No real robot validation is claimed.\n')
    return output.getvalue()


def run_task(config, emit=lambda event: None):
    prompt = config.get('request', config.get('prompt', 'Simulate warehouse navigation'))
    plan = plan_world(prompt)
    if not plan['supported']: raise ValueError('Unsupported physical-control family')
    spec = WorldSpec.model_validate(config.get('world_spec', config.get('spec', plan['spec'])))
    seed = int(config.get('seed', 42))
    if not 0 <= seed <= 999999: raise ValueError('World training seed must be in 0–999999')
    seconds = float(config.get('seconds', 20))
    if not 1 <= seconds <= 180: raise ValueError('World job budget must be in 1–180 seconds')
    baseline = Policy(seed)
    emit({'type': 'world_plan_validated', 'plan': plan, 'engine': 'MuJoCo'})
    trained = train(spec, budget_steps=int(config.get('budget_steps', 4096)), seed=seed,
                    strategy=config.get('strategy', 'fixed'), seconds=max(.2, seconds*.65),
                    emit=lambda update: emit({'type': 'world_learning', **update}))
    candidate = Policy.from_dict(trained['policy'])
    candidate_digest = hashlib.sha256(json.dumps(candidate.to_dict(),sort_keys=True,allow_nan=False).encode()).hexdigest()
    emit({'type':'world_candidate_frozen','sha256':candidate_digest,'comparisons':1})
    # Candidate creation and curriculum have finished. Validation checks this
    # one frozen candidate; the untouched final bank may reject its promotion.
    selection_seeds = [1_500_001, 1_500_019]
    before_valid = evaluate(spec, baseline, selection_seeds)
    after_valid = evaluate(spec, candidate, selection_seeds)
    validation_passed = after_valid['mean_return'] > before_valid['mean_return'] and after_valid['success_rate'] >= before_valid['success_rate']
    final_seeds = [2_100_001+seed*101+offset for offset in (0,18,42,78,112,168)]
    before = evaluate(spec, baseline, final_seeds)
    after = evaluate(spec, candidate, final_seeds)
    if hashlib.sha256(json.dumps(candidate.to_dict(),sort_keys=True,allow_nan=False).encode()).hexdigest() != candidate_digest:
        raise ValueError('Frozen controller changed during final testing')
    proof = promotion_gate(before, after, validation_passed)
    def summary(report): return {key:value for key,value in report.items() if key != 'rows'}
    result = {'version': '10.0', 'task': 'simulated_ground_navigation', 'plan': plan,
              'baseline': summary(before), 'candidate': summary(after),
              'metrics': {'baseline': summary(before), 'candidate': summary(after)},
              'proof': {**proof, 'selection_split': 'validation_only', 'candidate_sha256':candidate_digest,
                        'validation_baseline': summary(before_valid), 'validation_candidate': summary(after_valid),
                        'final_test_used_for_selection': False},
              'training': {key:value for key,value in trained.items() if key not in ('policy','rng','validations')},
              'test_rows': {'baseline': before['rows'], 'candidate': after['rows']},
              'seed_ranges': {'training': [0,999999], 'curriculum_validation': [1000000,1499999],
                              'selection_validation': selection_seeds, 'final_test': final_seeds},
              'knowledge': {'source': 'procedural numeric scene compiler', 'status': 'local_simulation_only'},
              'limitations': plan['limitations'] + ['Linear actor and critic', 'Small held-out sample',
                  'Shared-process live-world API has cooperative limits; Core jobs additionally use the process supervisor'],
              'memory_cases': []}
    result['artifact_blobs'] = [{'role': role, 'filename': f'taskmint-world-{role}.zip', 'format': 'zip',
                                 'payload': bundle(policy, spec, result)} for role,policy in [('original', baseline), ('candidate', candidate)]]
    emit({'type': 'export_ready', 'selected': 'candidate' if proof['accepted'] else 'original'})
    return result
