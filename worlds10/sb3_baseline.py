"""Optional real Stable-Baselines3 reference with the same physics interface."""
import json
import time
import numpy as np

from .engine import PhysicsWorld, WorldSpec
from .learning import evaluate


def run_sb3(spec, steps, seed, final_seeds, directory):
    # These optional research dependencies are not imported by the server.
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    from gymnasium import spaces

    class Navigation(gym.Env):
        metadata = {'render_modes': []}
        def __init__(self):
            self.action_space = spaces.Box(-1, 1, (2,), dtype=np.float32)
            self.observation_space = spaces.Box(-2, 2, (16,), dtype=np.float32)
            self.world = None

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            scenario_seed = int(self.np_random.integers(0, 1000000))
            self.world = PhysicsWorld(WorldSpec.model_validate(spec.model_dump() | {'seed': scenario_seed}))
            return self.world.observation().astype(np.float32), self.world.state()

        def step(self, action):
            obs, reward, done, trunc, info = self.world.step(np.clip(action, -1, 1))
            return obs.astype(np.float32), reward, done, trunc, info

    torch.set_num_threads(1)
    started = time.monotonic()
    model = PPO('MlpPolicy', Navigation(), seed=seed, device='cpu',
                n_steps=256, batch_size=64, n_epochs=6, learning_rate=.003,
                gamma=.98, gae_lambda=.95, clip_range=.2,
                policy_kwargs={'net_arch': dict(pi=[], vf=[]), 'log_std_init': float(np.log(.65)), 'ortho_init': False},
                verbose=0)
    model.learn(total_timesteps=steps)
    elapsed = time.monotonic()-started
    class Adapter:
        def action(self, obs):
            action, _ = model.predict(np.asarray(obs, dtype=np.float32), deterministic=True)
            return np.clip(action, -1, 1)
    final = evaluate(spec, Adapter(), final_seeds)
    numeric = {'format': 'sb3-linear-gaussian-ppo-v1',
               'action_weight': model.policy.action_net.weight.detach().numpy().tolist(),
               'action_bias': model.policy.action_net.bias.detach().numpy().tolist(),
               'critic_weight': model.policy.value_net.weight.detach().numpy().tolist(),
               'critic_bias': model.policy.value_net.bias.detach().numpy().tolist(),
               'log_std': model.policy.log_std.detach().numpy().tolist(),
               'inference': 'clip(action_weight @ observation + action_bias,-1,1)',
               'observation_schema': 'same 16 sensors as taskmint-linear-gaussian-ppo-v1'}
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'policy.json').write_text(json.dumps(numeric, indent=2), encoding='utf-8')
    (directory/'inference.py').write_text('''import json
import numpy as np
class Controller:
    def __init__(self, path="policy.json"):
        with open(path, encoding="utf-8") as source: state=json.load(source)
        if state["format"] != "sb3-linear-gaussian-ppo-v1": raise ValueError("Invalid format")
        self.weight=np.asarray(state["action_weight"],dtype=float)
        self.bias=np.asarray(state["action_bias"],dtype=float)
        if self.weight.shape!=(2,16) or self.bias.shape!=(2,) or not np.isfinite(self.weight).all() or not np.isfinite(self.bias).all(): raise ValueError("Invalid numeric weights")
    def predict(self, observation):
        obs=np.asarray(observation,dtype=float)
        if obs.shape!=(16,) or not np.isfinite(obs).all(): raise ValueError("Expected 16 finite sensor values")
        return np.clip(self.weight@obs+self.bias,-1,1).tolist()
''', encoding='utf-8')
    return {'training_steps': int(model.num_timesteps), 'validation_steps': 0, 'training_seconds': elapsed,
            'policy': numeric, 'final': final,
            'algorithm': 'stable-baselines3 PPO; linear actor/critic; clipped Gaussian actions; CPU thread1'}
