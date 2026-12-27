"""Data-only scene compiler and actual headless MuJoCo physics.

This is a sliding mobile body benchmark, not a legged robot simulator. No world
configuration is evaluated as code and no XML or filesystem paths are accepted.
"""
from typing import Literal
import math
import re
import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class WorldSpec(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    family: Literal['warehouse', 'maze', 'rough_terrain', 'mobile_robot'] = 'warehouse'
    seed: int = Field(default=42, ge=0, le=2**31-1)
    size: float = Field(default=10, ge=6, le=20)
    obstacles: int = Field(default=5, ge=0, le=24)
    friction: float = Field(default=.35, ge=.01, le=2)
    mass: float = Field(default=1, ge=.3, le=10)
    sensor_noise: float = Field(default=0, ge=0, le=.15)
    terrain_height: float = Field(default=.06, ge=0, le=.18)
    horizon: int = Field(default=160, ge=32, le=400)
    goal_radius: float = Field(default=.65, ge=.35, le=1)
    difficulty: float = Field(default=1, ge=.1, le=1)


def plan_world(prompt: str):
    if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 2000:
        raise ValueError('Describe the desired world in 1–2000 characters')
    text = prompt.lower().replace('ё', 'е')
    unsupported = next((name for name, words in {
        'drone': ('drone', 'дрон', 'quadcopter'),
        'manipulator': ('manipulat', 'манипулятор', 'robot arm'),
        'road_vehicle': ('road', 'автомобил', 'traffic', 'car driving'),
    }.items() if any(word in text for word in words)), None)
    if unsupported:
        return {'supported': False, 'requested_family': unsupported, 'spec': None,
                'limitations': ['This installation supports ground navigation only; this task requires a different dynamics and control model.']}
    family = 'mobile_robot'
    for name, words in [('warehouse', ('warehouse', 'склад', 'logistic')),
                        ('maze', ('maze', 'лабиринт')),
                        ('rough_terrain', ('terrain', 'пересеч', 'неровн'))]:
        if any(word in text for word in words):
            family = name
            break
    changes = {'family': family}
    numeric_fields = {
        'seed': r'(?:seed|сид)', 'obstacles': r'(?:obstacles|препятств\w*)',
        'friction': r'(?:friction|трени\w*)', 'mass': r'(?:mass|масс\w*)',
        'sensor_noise': r'(?:sensor[ _]noise|noise|шум\w*)',
        'size': r'(?:world[ _]size|размер\w*)',
        'terrain_height': r'(?:terrain[ _]height|высот\w*)',
    }
    for field, term in numeric_fields.items():
        match = re.search(term+r'\s*[:=]?\s*(-?\d+(?:[.,]\d+)?)', text)
        if match:
            value = float(match.group(1).replace(',', '.'))
            changes[field] = int(value) if field in ('seed','obstacles') and value.is_integer() else value
    spec = WorldSpec.model_validate(changes)
    return {'supported': True, 'spec': spec.model_dump(), 'planner': 'deterministic validated family selection',
            'objective': 'Reach the goal with low collision count and energy use',
            'metrics': ['success_rate', 'return', 'collisions', 'energy', 'steps'],
            'limitations': ['Rigid sliding body with two planar force actuators. No wheels, legs, grasping, flight or real-world safety guarantee.']}


class PhysicsWorld:
    """Units are meters, kilograms, seconds; control interval is 0.05 seconds."""
    def __init__(self, spec: WorldSpec):
        import mujoco
        self.mj = mujoco
        self.spec = WorldSpec.model_validate(spec)
        self.rng = np.random.default_rng(spec.seed)
        self.steps = self.collisions = 0
        self.energy = 0.
        self.last_reward = 0.
        self.terminated = self.truncated = False
        self.last_action = [0., 0.]
        size, rng = spec.size, self.rng
        self.start = np.array([1., rng.uniform(1.3, size-1.3), .3])
        self.goal = np.array([1. + (size-2)*spec.difficulty, rng.uniform(1.3, size-1.3), .3])
        self.obstacles, self.terrain = [], []
        # A guaranteed straight corridor remains open; sampled obstacles still
        # require collision avoidance when the controller deviates from it.
        for _ in range(spec.obstacles):
            for _attempt in range(80):
                x, y = rng.uniform(2, size-2, 2)
                half = rng.uniform(.25, .55)
                width = half*2 if spec.family != 'warehouse' else min(1.5, half*3)
                line = self.goal[:2]-self.start[:2]
                fraction = np.clip(np.dot(np.array([x,y])-self.start[:2], line)/np.dot(line,line), 0, 1)
                clearance = np.linalg.norm(np.array([x,y])-(self.start[:2]+fraction*line))
                if clearance > math.hypot(width/2, half)+.5:
                    self.obstacles.append({'position': [float(x), float(y), .5], 'size': [float(width), float(half*2), 1.]})
                    break
        if spec.family == 'rough_terrain':
            for _ in range(18):
                x, y = rng.uniform(1.5, size-1.5, 2)
                h = rng.uniform(0, spec.terrain_height)
                self.terrain.append({'position': [float(x), float(y), float(h/2)], 'size': [.65, .65, float(h)]})
        if spec.family == 'maze':
            # Partition walls with openings along a traversable corridor. This
            # is a corridor maze, not a perfect topological maze generator.
            self.obstacles = []
            for x in np.linspace(2, size-2, spec.obstacles):
                fraction = (x-self.start[0]) / max(.01, self.goal[0]-self.start[0])
                door = self.start[1] + np.clip(fraction, 0, 1)*(self.goal[1]-self.start[1])
                slope = abs((self.goal[1]-self.start[1])/max(.01,self.goal[0]-self.start[0]))
                gap = 1.6 + .25*slope
                bottom, top = max(0., door-gap/2), min(size, door+gap/2)
                if bottom > .1:
                    self.obstacles.append({'position': [float(x), float(bottom/2), .5], 'size': [.25, float(bottom), 1.]})
                if size-top > .1:
                    self.obstacles.append({'position': [float(x), float((size+top)/2), .5], 'size': [.25, float(size-top), 1.]})
        geoms = []
        for index, box in enumerate(self.obstacles + self.terrain):
            pos = ' '.join(str(v) for v in box['position'])
            half = ' '.join(str(max(.001, v/2)) for v in box['size'])
            geoms.append(f'<geom name="box{index}" type="box" pos="{pos}" size="{half}"/>')
        walls = [(size/2, -.15, size/2, .15), (size/2, size+.15, size/2, .15),
                 (-.15, size/2, .15, size/2), (size+.15, size/2, .15, size/2)]
        for index, (x,y,sx,sy) in enumerate(walls):
            geoms.append(f'<geom name="wall{index}" type="box" pos="{x} {y} .5" size="{sx} {sy} .5"/>')
        start = ' '.join(str(v) for v in self.start)
        xml = f'''<mujoco model="taskmint_navigation"><option timestep="0.01" gravity="0 0 -9.81"/>
        <default><geom friction="{spec.friction} .005 .001" condim="3"/></default>
        <worldbody><geom name="ground" type="plane" size="20 20 .1"/>{''.join(geoms)}
        <body name="agent" pos="{start}"><joint name="x" type="slide" axis="1 0 0" damping="1"/>
        <joint name="y" type="slide" axis="0 1 0" damping="1"/><joint name="z" type="slide" axis="0 0 1" damping=".1"/>
        <geom name="agent_geom" type="sphere" size=".25" mass="{spec.mass}"/></body></worldbody>
        <actuator><motor joint="x" gear="15" ctrllimited="true" ctrlrange="-1 1"/>
        <motor joint="y" gear="15" ctrllimited="true" ctrlrange="-1 1"/></actuator></mujoco>'''
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.agent_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'agent')
        self.agent_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'agent_geom')
        self.ground = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'ground')
        mujoco.mj_forward(self.model, self.data)

    def observation(self):
        pos = self.data.xpos[self.agent_id]
        delta = (self.goal[:2] - pos[:2]) / self.spec.size
        rays = []
        for angle in np.arange(8)*math.pi/4:
            ray = np.array([math.cos(angle), math.sin(angle), 0.])
            distance = self.mj.mj_ray(self.model, self.data, pos, ray, None, 1, self.agent_id, np.zeros(1, dtype=np.int32))
            rays.append(min(self.spec.size, distance if distance >= 0 else self.spec.size)/self.spec.size)
        obs = np.array([*delta, *(self.data.qvel[:2]/10), *rays,
                        self.spec.friction/2, self.spec.mass/10, self.spec.terrain_height, 1.], dtype=np.float64)
        if self.spec.sensor_noise:
            obs[:12] += self.rng.normal(0, self.spec.sensor_noise, 12)
        return np.clip(obs, -2, 2)

    def step(self, action):
        values = np.asarray(action, dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all() or np.abs(values).max() > 1:
            raise ValueError('Action must contain two finite forces in [-1,1]')
        if self.terminated or self.truncated:
            return self.observation(), 0., self.terminated, self.truncated, self.state()
        old_distance = np.linalg.norm(self.goal[:2]-self.data.xpos[self.agent_id, :2])
        self.data.ctrl[:] = values
        collision = False
        for _ in range(5):
            self.mj.mj_step(self.model, self.data)
            for contact in self.data.contact:
                ids = {int(contact.geom1), int(contact.geom2)}
                if self.agent_geom in ids and self.ground not in ids:
                    collision = True
        self.steps += 1
        self.collisions += int(collision)
        self.last_action = values.tolist()
        self.energy += float(np.dot(values, values))*.05
        distance = np.linalg.norm(self.goal[:2]-self.data.xpos[self.agent_id, :2])
        self.terminated = bool(distance < self.spec.goal_radius)
        self.truncated = self.steps >= self.spec.horizon
        self.last_reward = float((old_distance-distance)*3 - .015 - .004*np.dot(values, values) - .15*collision + 5*self.terminated)
        return self.observation(), self.last_reward, self.terminated, self.truncated, self.state()

    def state(self):
        return {'engine': 'MuJoCo rigid-body dynamics', 'family': self.spec.family,
                'position': self.data.xpos[self.agent_id].tolist(), 'velocity': self.data.qvel.tolist(),
                'goal': self.goal.tolist(), 'obstacles': self.obstacles, 'terrain': self.terrain,
                'size': self.spec.size, 'agent_radius': .25, 'step': self.steps, 'dt': .05,
                'reward': self.last_reward, 'collisions': self.collisions, 'energy': self.energy,
                'success': self.terminated, 'terminated': self.terminated, 'truncated': self.truncated,
                'action': self.last_action, 'seed': self.spec.seed}
