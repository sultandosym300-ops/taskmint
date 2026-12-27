"""Small, auditable Gaussian PPO implementation using only numeric arrays.

Linear actor and critic deliberately keep CPU training and standalone inference
cheap. Checkpoints contain numeric JSON and generator state; no pickle loaders.
"""
from pathlib import Path
import json
import hashlib
import hmac
import time
import numpy as np
from .engine import PhysicsWorld, WorldSpec
from storage.atomic import AtomicArtifactStore

STRATEGIES = ('fixed', 'random', 'domain_randomization', 'adaptive')
CONDITIONS = ('nominal', 'heavy', 'slippery', 'noisy', 'rough')


class Policy:
    def __init__(self, seed=42):
        self.weights = np.random.default_rng(seed).normal(0, .015, (2, 16))
        self.critic = np.zeros(16)
        self.sigma = .65

    def action(self, observation):
        obs = np.asarray(observation, dtype=float)
        if obs.shape != (16,) or not np.isfinite(obs).all():
            raise ValueError('Expected 16 finite observation values')
        return np.tanh(self.weights @ obs)

    def to_dict(self):
        return {'format': 'taskmint-linear-gaussian-ppo-v1', 'weights': self.weights.tolist(),
                'critic': self.critic.tolist(), 'sigma': self.sigma,
                'observation': ['goal_dx/size', 'goal_dy/size', 'vx/10', 'vy/10',
                    'ray_0/size', 'ray_45/size', 'ray_90/size', 'ray_135/size',
                    'ray_180/size', 'ray_225/size', 'ray_270/size', 'ray_315/size',
                    'friction/2', 'mass/10', 'terrain_height', 'bias'],
                'action': 'tanh(weights @ observation), two normalized planar forces'}

    @classmethod
    def from_dict(cls, data):
        if data.get('format') != 'taskmint-linear-gaussian-ppo-v1':
            raise ValueError('Unsupported policy format')
        result = cls()
        result.weights = np.asarray(data['weights'], dtype=float)
        result.critic = np.asarray(data['critic'], dtype=float)
        result.sigma = float(data['sigma'])
        if result.weights.shape != (2, 16) or result.critic.shape != (16,) or not np.isfinite(result.weights).all() or not np.isfinite(result.critic).all() or not .1 <= result.sigma <= 2:
            raise ValueError('Invalid policy arrays')
        return result


def condition_spec(spec, condition, seed, difficulty=None):
    changes = {'seed': int(seed)}
    if condition == 'heavy': changes['mass'] = min(10, spec.mass*3)
    if condition == 'slippery': changes['friction'] = .025
    if condition == 'noisy': changes['sensor_noise'] = .08
    if condition == 'rough': changes.update(family='rough_terrain', terrain_height=.12)
    if difficulty is not None: changes['difficulty'] = difficulty
    return WorldSpec.model_validate(spec.model_dump() | changes)


def evaluate(spec, policy, seeds, episodes=None, conditions=CONDITIONS):
    rows = []
    for seed in list(seeds)[:episodes]:
        for condition in conditions:
            env = PhysicsWorld(condition_spec(spec, condition, seed))
            total = 0.
            while not (env.terminated or env.truncated):
                _, reward, _, _, _ = env.step(policy.action(env.observation()))
                total += reward
            rows.append({'seed': seed, 'condition': condition, 'success': int(env.terminated),
                         'return': total, 'collisions': env.collisions, 'energy': env.energy, 'steps': env.steps})
    return {'episodes': len(rows), 'success_rate': float(np.mean([r['success'] for r in rows])),
            'mean_return': float(np.mean([r['return'] for r in rows])),
            'mean_collisions': float(np.mean([r['collisions'] for r in rows])), 'rows': rows}


def _ppo_update(policy, rollout):
    obs = np.array([r[0] for r in rollout])
    raw = np.array([r[1] for r in rollout])
    rewards = np.array([r[2] for r in rollout])
    dones = np.array([r[3] for r in rollout])
    old_mean = obs @ policy.weights.T
    old_logp = -np.sum((raw-old_mean)**2, axis=1)/(2*policy.sigma**2)
    values = obs @ policy.critic
    next_value = rollout[-1][4] @ policy.critic if not dones[-1] else 0.
    advantages = np.zeros(len(obs))
    carry = 0.
    for t in range(len(obs)-1, -1, -1):
        following = next_value if t == len(obs)-1 else values[t+1]
        delta = rewards[t] + .98*following*(1-dones[t])-values[t]
        carry = delta + .98*.95*(1-dones[t])*carry
        advantages[t] = carry
    targets = advantages+values
    advantages = (advantages-advantages.mean())/(advantages.std()+1e-8)
    for _ in range(6):
        mean = obs @ policy.weights.T
        logp = -np.sum((raw-mean)**2, axis=1)/(2*policy.sigma**2)
        ratio = np.exp(np.clip(logp-old_logp, -15, 15))
        active = ~(((advantages >= 0) & (ratio > 1.2)) | ((advantages < 0) & (ratio < .8)))
        score = (raw-mean)/policy.sigma**2
        grad = (score*(ratio*advantages*active)[:, None]).T @ obs / len(obs)
        norm = np.linalg.norm(grad)
        policy.weights += .035*grad/max(1., norm)
        error = np.clip(targets - obs@policy.critic, -10, 10)
        policy.critic += .015*(obs.T@error)/len(obs)


def _atomic_json(path, value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    AtomicArtifactStore(path.parent).atomic_write(path, payload, stage='checkpoint')


def _checkpoint_payload(value):
    """Return a canonical payload and seal for integrity checked recovery."""
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return payload, hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _read_checkpoint(path):
    try:
        saved = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError('World checkpoint is missing or corrupt; the previous confirmed state is retained') from exc
    required = {'policy', 'spec', 'seed', 'strategy', 'training_steps', 'validation_steps',
                'validations', 'difficulty', 'weak', 'rng'}
    if not isinstance(saved, dict) or not required.issubset(saved):
        raise ValueError('World checkpoint is incomplete; the previous confirmed state is retained')
    seal = saved.get('checkpoint_sha256')
    if seal is not None:
        unsigned = dict(saved)
        unsigned.pop('checkpoint_sha256')
        _, actual = _checkpoint_payload(unsigned)
        if not isinstance(seal, str) or not hmac.compare_digest(seal, actual):
            raise ValueError('World checkpoint integrity check failed; the previous confirmed state is retained')
    if (type(saved['training_steps']) is not int or not 0 <= saved['training_steps'] <= 100000
            or type(saved['validation_steps']) is not int or saved['validation_steps'] < 0
            or not isinstance(saved['validations'], list)):
        raise ValueError('World checkpoint counters are invalid; the previous confirmed state is retained')
    return saved


def train(spec, budget_steps=4096, seed=42, strategy='adaptive', directory=None, resume=False,
          cancelled=lambda: False, emit=lambda value: None, seconds=60):
    if strategy not in STRATEGIES or not 128 <= budget_steps <= 100000:
        raise ValueError('Choose a supported strategy and 128–100000 physics steps')
    if not np.isfinite(seconds) or not .2 <= seconds <= 180:
        raise ValueError('Training wall time must be between .2 and 180 seconds')
    spec = WorldSpec.model_validate(spec)
    directory = Path(directory) if directory is not None else None
    if directory: directory.mkdir(parents=True, exist_ok=True)
    rng, policy = np.random.default_rng(seed), Policy(seed)
    step, validation_steps, validations, difficulty, weak = 0, 0, [], .35, 'nominal'
    training_seconds = 0.
    if resume:
        if not directory: raise ValueError('Resume requires a checkpoint directory')
        saved = _read_checkpoint(directory/'checkpoint.json')
        if saved['spec'] != spec.model_dump() or saved['seed'] != seed or saved['strategy'] != strategy:
            raise ValueError('Resume configuration must match the checkpoint')
        policy = Policy.from_dict(saved['policy']); rng.bit_generator.state = saved['rng']
        step = saved['training_steps']; validation_steps = saved['validation_steps']
        validations = saved['validations']; difficulty = saved['difficulty']; weak = saved['weak']
        training_seconds = saved.get('training_seconds', 0.)
    started = time.monotonic()
    user_cancelled = cancelled
    def cancelled():
        return user_cancelled() or time.monotonic()-started >= seconds
    def save(status):
        result = {'status': status, 'algorithm': 'linear Gaussian PPO with GAE, clipped surrogate, numeric JSON checkpoint',
            'policy': policy.to_dict(), 'spec': spec.model_dump(), 'seed': seed, 'strategy': strategy,
            'training_steps': step, 'validation_steps': validation_steps, 'validations': validations,
            'difficulty': difficulty, 'weak': weak, 'rng': rng.bit_generator.state,
            'training_seconds': training_seconds + time.monotonic()-started,
            'wall_time_limit_seconds': seconds,
            'final_test_used_for_curriculum': False}
        if directory:
            _, result['checkpoint_sha256'] = _checkpoint_payload(result)
            _atomic_json(directory/'checkpoint.json', result)
        emit({k: result[k] for k in ('status', 'training_steps', 'validation_steps', 'difficulty', 'weak', 'training_seconds')})
        return result
    while step < budget_steps:
        if cancelled(): return save('paused')
        rollout = []
        while len(rollout) < min(256, budget_steps-step):
            condition = 'nominal'
            d = spec.difficulty
            if strategy == 'random': d = float(rng.uniform(.15, 1))
            if strategy == 'domain_randomization': condition = str(rng.choice(CONDITIONS))
            if strategy == 'adaptive':
                condition = weak if rng.random() < .65 else str(rng.choice(CONDITIONS))
                d = difficulty
            env = PhysicsWorld(condition_spec(spec, condition, rng.integers(0, 1_000_000), d))
            obs = env.observation()
            while not (env.terminated or env.truncated) and len(rollout) < min(256, budget_steps-step):
                if cancelled():
                    # Finish update of already observed transitions before saving.
                    if rollout: _ppo_update(policy, rollout); step += len(rollout)
                    return save('paused')
                raw = policy.weights@obs + rng.normal(0, policy.sigma, 2)
                following, reward, done, trunc, _ = env.step(np.tanh(raw))
                rollout.append((obs, raw, reward, bool(done or trunc), following))
                obs = following
        _ppo_update(policy, rollout)
        step += len(rollout)
        # Every strategy receives identical validation budget. Seeds do not
        # overlap training draws (<1M) or final test seeds (>=2M).
        validation_spec = WorldSpec.model_validate(spec.model_dump() | {'difficulty': difficulty}) if strategy == 'adaptive' else spec
        report = evaluate(validation_spec, policy, [1_000_000+(seed % 400000)+len(validations)], conditions=CONDITIONS)
        validation_steps += sum(row['steps'] for row in report['rows'])
        validations.append({'training_steps': step, 'success_rate': report['success_rate'], 'difficulty': validation_spec.difficulty, 'rows': report['rows']})
        if strategy == 'adaptive':
            weakest = min(report['rows'], key=lambda row: row['return'])
            weak = weakest['condition']
            difficulty = min(1., difficulty+.08) if report['success_rate'] >= .6 else max(.2, difficulty-.02)
        save('running')
    return save('completed')


INFERENCE_CODE = '''"""Standalone TaskMint controller. Requires only numpy; no TaskMint import."""
import json
import numpy as np

class Controller:
    def __init__(self, path="policy.json"):
        with open(path, encoding="utf-8") as source:
            policy = json.load(source)
        if policy["format"] != "taskmint-linear-gaussian-ppo-v1":
            raise ValueError("Unsupported policy format")
        self.weights = np.asarray(policy["weights"], dtype=float)
        if self.weights.shape != (2,16) or not np.isfinite(self.weights).all():
            raise ValueError("Invalid controller")

    def predict(self, observation):
        observation = np.asarray(observation, dtype=float)
        if observation.shape != (16,) or not np.isfinite(observation).all():
            raise ValueError("Expected 16 finite sensor values; see policy.json observation order")
        return np.tanh(self.weights @ observation).tolist()
'''
