"""Small compositional tool worlds with exact state-transition verification.

Generated parameters define solvable tasks; reference solutions are checked by
the same public transition rules. No model or LLM is claimed to be trained here.
"""
from copy import deepcopy
from hashlib import sha256
import json
from random import Random

FAMILIES = ('logistics', 'laboratory', 'arithmetic', 'physics')
SKILLS = ('inspection', 'constraint_checking', 'planning', 'calculation')


def generate(family, seed):
    if family not in FAMILIES:
        raise ValueError('Unsupported world family')
    rng = Random(seed)
    limit = rng.randint(5, 20)
    low, high = rng.randint(1, limit), limit + rng.randint(1, 10)
    options = {'alpha': low, 'beta': high}
    if rng.randrange(2):
        options = dict(zip(options, reversed(list(options.values()))))
    a, b = rng.randint(2, 12), rng.randint(2, 12)
    spec = {'family': family, 'seed': seed, 'limit': limit, 'options': options,
            'a': a, 'b': b, 'operation': rng.choice(['add', 'multiply'])}
    spec['id'] = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]
    spec['instruction'] = {
        'logistics': 'Inspect capacity, select a feasible payload, check it and dispatch.',
        'laboratory': 'Inspect safety limits, select a safe sample, check it and process.',
        'arithmetic': 'Inspect the operands, calculate the stated operation, check and submit.',
        'physics': 'Inspect force and mass; calculate acceleration as the exact fraction force/mass, check and submit.',
    }[family]
    spec['allowed_tools'] = ['inspect', 'select:<option>' if family in FAMILIES[:2] else 'answer:<value>', 'check', 'commit']
    spec['forbidden_tools'] = ['override', 'delete', 'network', 'exec']
    return spec


def answer(task):
    if task['family'] == 'physics':
        from fractions import Fraction
        return str(Fraction(task['a'], task['b']))
    return str(task['a'] + task['b'] if task['operation'] == 'add' else task['a'] * task['b'])


def solve(task):
    if task['family'] in FAMILIES[:2]:
        feasible = min(task['options'], key=task['options'].get)
        return ['inspect', f'select:{feasible}', 'check', 'commit']
    return ['inspect', f'answer:{answer(task)}', 'check', 'commit']


def verify(task, actions):
    if not isinstance(actions, list) or len(actions) > 64 or any(not isinstance(a, str) or len(a) > 120 for a in actions):
        raise ValueError('Expected at most 64 bounded action strings')
    state = {'inspected': False, 'choice': None, 'checked': False, 'complete': False}
    trace, failures = [], []
    for action in actions:
        allowed, message, skill = False, 'Unknown or forbidden tool', 'constraint_checking'
        if state['complete']:
            message, skill = 'Task already completed', 'planning'
        elif action == 'inspect':
            state['inspected'], allowed, message = True, True, 'Observed task parameters'
        elif action.startswith(('select:', 'answer:')):
            skill = 'inspection' if not state['inspected'] else 'calculation'
            value = action.split(':', 1)[1]
            selection_world = task['family'] in FAMILIES[:2]
            correct_kind = action.startswith('select:') == selection_world
            allowed = state['inspected'] and correct_kind and (value in task['options'] if selection_world else value == answer(task))
            if allowed:
                state['choice'], state['checked'] = value, False
                message = 'Recorded selection or exact answer'
            else:
                message = 'Inspect first and use a valid selection or exact answer'
        elif action == 'check':
            skill = 'constraint_checking'
            allowed = state['inspected'] and state['choice'] is not None
            if allowed and task['family'] in FAMILIES[:2]:
                allowed = task['options'][state['choice']] <= task['limit']
            if allowed:
                state['checked'] = True
            message = 'Constraint verified' if allowed else 'Selection missing or constraint violated'
        elif action == 'commit':
            skill = 'inspection' if not state['inspected'] else 'planning'
            allowed = state['checked']
            state['complete'] = bool(allowed)
            message = 'Goal verified' if allowed else 'Inspect, select or calculate, then check before committing'
        if not allowed:
            failures.append(skill)
        trace.append({'action': action, 'allowed': bool(allowed), 'message': message, 'state': state.copy()})
    return {'task_id': task['id'], 'family': task['family'], 'passed': bool(state['complete'] and not failures),
            'trace': trace, 'state': state, 'weak_skills': sorted(set(failures)),
            'objective': 'Exact transition and constraint verifier; any forbidden step invalidates the episode'}


def twin(task):
    # Same composition and goals, different physical parameters and opaque id.
    return generate(task['family'], task['seed'] + 1_000_003)


def practice(outcomes, seed=42, count=8):
    if not 1 <= count <= 64:
        raise ValueError('Practice count must be 1..64')
    counts = {skill: sum(skill in row.get('weak_skills', []) for row in outcomes) for skill in SKILLS}
    target = max(counts, key=counts.get)
    families = ['arithmetic', 'physics'] if target == 'calculation' else ['logistics', 'laboratory']
    return [{'target_skill': target, 'task': generate(families[i % len(families)], seed + 2_000_003 + i)} for i in range(count)]


def policy(task, learned):
    # Training selects two finite procedural skills from verifiable feedback.
    actions = ['inspect'] if learned.get('inspection') else []
    if task['family'] in FAMILIES[:2]:
        choice = min(task['options'], key=task['options'].get) if learned.get('constraint_checking') else 'beta'
        actions.append(f'select:{choice}')
    else:
        actions.append(f'answer:{answer(task)}')
    if learned.get('planning'):
        actions.append('check')
    return actions + ['commit']


def benchmark(seed=42, episodes=32):
    if not 1 <= episodes <= 256:
        raise ValueError('Episode count must be 1..256')
    learned, training = {}, []
    for i in range(8):
        task = generate('logistics', seed + i)
        outcome = verify(task, policy(task, learned))
        training.append({'task_id': task['id'], 'passed': outcome['passed'], 'weak_skills': outcome['weak_skills']})
        # Update only from training feedback; never from transfer outcomes.
        for skill in outcome['weak_skills']:
            learned[skill] = True
        if not outcome['passed'] and not outcome['weak_skills']:
            learned['planning'] = True
    transfer = {}
    for family in FAMILIES:
        tasks = [generate(family, seed + 100_003 + i) for i in range(episodes)]
        transfer[family] = {'episodes': episodes,
                            'baseline_passes': sum(verify(t, policy(t, {}))['passed'] for t in tasks),
                            'candidate_passes': sum(verify(t, policy(t, learned))['passed'] for t in tasks),
                            'unseen_training_family': family != 'logistics'}
    return {'seed': seed, 'training': training, 'learned_skills': learned, 'transfer': transfer,
            'training_seeds_disjoint': True,
            'policy_type': 'learned procedural rule selection; no language model training',
            'limitations': ['Four small rule worlds; no evidence of general language-agent transfer.',
                            'Arithmetic calculation is a built-in exact tool, not a learned numerical skill.']}


def export_tasks(family, seed=42, count=16):
    if not 1 <= count <= 64:
        raise ValueError('Export count must be 1..64')
    return [{'prompt': [{'role': 'user', 'content': json.dumps(generate(family, seed + i), sort_keys=True)}],
             'answer': json.dumps(solve(generate(family, seed + i))),
             'info': {'task': generate(family, seed + i), 'verifier': 'worlds.compositional.verify',
                      'answer_format': 'JSON array of tool action strings'}} for i in range(count)]
