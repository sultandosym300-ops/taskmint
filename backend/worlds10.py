"""Owner-isolated live physics sessions and bounded local learning jobs."""
import io
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Annotated, Literal
from uuid import uuid4
import zipfile
import weakref

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from worlds10.engine import WorldSpec, PhysicsWorld, plan_world
from worlds10.learning import Policy, train, INFERENCE_CODE, _read_checkpoint

Identifier = Annotated[str, Field(pattern=r'^[a-f0-9]{32}$')]
Force = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
_SERVICES = weakref.WeakValueDictionary()
_SERVICES_LOCK = threading.Lock()


class Plan(BaseModel):
    model_config = ConfigDict(extra='forbid')
    prompt: str = Field(min_length=1, max_length=2000)


class SessionCreate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    spec: WorldSpec = Field(default_factory=WorldSpec)


class Step(BaseModel):
    model_config = ConfigDict(extra='forbid')
    action: list[Force] | None = Field(default=None, min_length=2, max_length=2)
    policy_id: Identifier | None = None
    steps: int = Field(default=1, ge=1, le=32)

    @model_validator(mode='after')
    def source(self):
        if (self.action is None) == (self.policy_id is None):
            raise ValueError('Provide either action or policy_id')
        return self


class Training(BaseModel):
    model_config = ConfigDict(extra='forbid')
    spec: WorldSpec = Field(default_factory=WorldSpec)
    budget_steps: int = Field(default=4096, ge=128, le=100000)
    seed: int = Field(default=42, ge=0, le=999999)
    strategy: Literal['fixed', 'random', 'domain_randomization', 'adaptive'] = 'fixed'
    seconds: float = Field(default=60, ge=.2, le=180, allow_inf_nan=False)


class Resume(BaseModel):
    model_config = ConfigDict(extra='forbid')
    budget_steps: int = Field(default=8192, ge=128, le=100000)


class WorldService:
    def __init__(self, store):
        self.store = store
        store.path.parent.mkdir(parents=True, exist_ok=True)
        self.directory = store.path.parent/'worlds10'
        self.sessions = {}
        self.lock = threading.RLock()
        self.worker = None
        self.stopping = threading.Event()
        with store.conn() as db:
            db.execute('CREATE TABLE IF NOT EXISTS worlds10_jobs (id TEXT PRIMARY KEY, owner TEXT NOT NULL, config TEXT NOT NULL, state TEXT NOT NULL, progress TEXT NOT NULL, error TEXT, created REAL NOT NULL)')
            # A process interruption leaves a resumable last atomic checkpoint.
            db.execute("UPDATE worlds10_jobs SET state='paused' WHERE state IN ('queued','running')")

    def get(self, owner, ident):
        with self.store.conn() as db:
            row = db.execute('SELECT * FROM worlds10_jobs WHERE id=? AND owner=?', (ident, owner)).fetchone()
        if not row: raise KeyError('World training job not found')
        result = dict(row)
        result['config'] = json.loads(result['config']); result['progress'] = json.loads(result['progress'])
        result.pop('owner')
        return result

    def checkpoint(self, owner, ident):
        job = self.get(owner, ident)
        path = self.directory/ident/'checkpoint.json'
        if not path.is_file(): raise ValueError('No completed learning update has been saved yet')
        return job, _read_checkpoint(path)

    def update(self, ident, state, progress=None, error=None):
        with self.store.conn() as db:
            if progress is None:
                db.execute('UPDATE worlds10_jobs SET state=?,error=? WHERE id=?', (state, error, ident))
            else:
                db.execute('UPDATE worlds10_jobs SET state=?,progress=?,error=? WHERE id=?', (state, json.dumps(progress), error, ident))

    def start(self, owner, config, ident=None):
        with self.lock:
            if self.worker is not None and self.worker.is_alive():
                raise ValueError('One world learning job can run locally at a time; pause it first')
            resume = ident is not None
            self.stopping.clear()
            if ident:
                job, saved = self.checkpoint(owner, ident)
                if config.budget_steps <= saved['training_steps']:
                    raise ValueError('Resume budget must exceed saved training steps')
                with self.store.conn() as db:
                    db.execute('UPDATE worlds10_jobs SET config=?,state=? WHERE id=? AND owner=?', (config.model_dump_json(), 'queued', ident, owner))
            else:
                ident = uuid4().hex
                with self.store.conn() as db:
                    db.execute('INSERT INTO worlds10_jobs VALUES (?,?,?,?,?,?,?)', (ident, owner, config.model_dump_json(), 'queued', '{}', None, time.time()))
            def run():
                try:
                    with self.store.conn() as db:
                        db.execute("UPDATE worlds10_jobs SET state='running' WHERE id=? AND state='queued'", (ident,))
                    def cancelled():
                        return self.stopping.is_set() or self.get(owner, ident)['state'] == 'pausing'
                    def progress(value):
                        # Preserve cancellation until the trainer acknowledges it.
                        state = self.get(owner, ident)['state']
                        self.update(ident, 'pausing' if state == 'pausing' and value['status'] == 'running' else value['status'], value)
                    train(config.spec, config.budget_steps, config.seed, config.strategy,
                          self.directory/ident, resume=resume, cancelled=cancelled, emit=progress, seconds=config.seconds)
                except Exception as exc:
                    self.update(ident, 'failed', error=f'{type(exc).__name__}: Local world training failed; inspect the local log.')
            self.worker = threading.Thread(target=run, name='worlds10-training', daemon=True)
            self.worker.start()
            return self.get(owner, ident)

    def session(self, owner, ident):
        with self.lock:
            entry = self.sessions.get(ident)
            if not entry or entry['owner'] != owner: raise KeyError('World session not found')
            entry['touched'] = time.monotonic()
            return entry


def shutdown(store):
    """Called from the host lifespan so an orderly stop saves its last update."""
    with _SERVICES_LOCK:
        service = _SERVICES.get(str(store.path))
    if service:
        service.stopping.set()
        if service.worker: service.worker.join(timeout=3)


def router(store):
    # Reuse a live service when test clients or embedded app instances share a
    # database, so constructing a second app cannot pause another app's worker.
    with _SERVICES_LOCK:
        service = _SERVICES.get(str(store.path))
        if service is None:
            service = WorldService(store)
            _SERVICES[str(store.path)] = service
    routes = APIRouter(prefix='/api/v1/worlds10', tags=['physical worlds'])
    def owner(request):
        session = getattr(request.state, 'session', None)
        if not session: raise HTTPException(401, 'Sign in to continue')
        return session['id']

    @routes.get('/capabilities')
    def capabilities(request: Request):
        owner(request)
        return {'engine': 'MuJoCo', 'supported': ['warehouse', 'maze', 'rough_terrain', 'mobile_robot'],
                'unsupported': ['drone', 'manipulator', 'road_vehicle'], 'spec_schema': WorldSpec.model_json_schema(),
                'algorithm': 'linear Gaussian PPO', 'max_training_steps': 100000, 'parallel_training_jobs': 1,
                'wall_time_limit_seconds': 180,
                'limitations': 'Sliding rigid body with planar force actuators; no wheel/leg/flight/grasping dynamics.'}

    @routes.post('/demo',status_code=201)
    def published_demo(request:Request):
        account=owner(request)
        with service.lock:
            with store.conn() as db:
                prior=db.execute("SELECT id FROM worlds10_jobs WHERE owner=? AND json_extract(progress,'$.published_example')=1 LIMIT 1",(account,)).fetchone()
            if prior:
                return service.get(account,prior['id'])
            source=Path(__file__).resolve().parents[1]/'examples/worlds10/benchmark/fixed-11/checkpoint.json'
            if not source.is_file():
                raise ValueError('The published example is missing; train a local policy instead')
            raw=source.read_bytes()
            checkpoint=json.loads(raw)
            Policy.from_dict(checkpoint['policy'])
            spec=WorldSpec.model_validate(checkpoint['spec'])
            ident=uuid4().hex
            directory=service.directory/ident
            directory.mkdir(parents=True,exist_ok=False)
            (directory/'checkpoint.json').write_bytes(raw)
            config=Training(spec=spec,budget_steps=checkpoint['training_steps'],seed=11,strategy='fixed')
            progress={key:checkpoint.get(key) for key in ('training_steps','validation_steps','training_seconds','difficulty')}
            progress.update({'published_example':True,'source':'examples/worlds10/benchmark/fixed-11/checkpoint.json',
                             'source_sha256':hashlib.sha256(raw).hexdigest(),
                             'note':'Previously trained published checkpoint; this import performs no new training. Playback executes fresh physics.'})
            with store.conn() as db:
                db.execute('INSERT INTO worlds10_jobs VALUES (?,?,?,?,?,?,?)',(ident,account,config.model_dump_json(),'completed',json.dumps(progress),None,time.time()))
            return service.get(account,ident)

    @routes.post('/plan')
    def plan(body: Plan, request: Request):
        owner(request)
        return plan_world(body.prompt)

    @routes.post('/sessions', status_code=201)
    def create_session(body: SessionCreate, request: Request):
        account = owner(request)
        with service.lock:
            expired = [key for key, item in service.sessions.items() if time.monotonic()-item['touched'] > 1800]
            for key in expired: del service.sessions[key]
            if sum(e['owner'] == account for e in service.sessions.values()) >= 8 or len(service.sessions) >= 32:
                raise ValueError('Close a live world before opening another')
            env = PhysicsWorld(body.spec)
            ident = uuid4().hex
            service.sessions[ident] = {'owner': account, 'env': env, 'touched': time.monotonic(), 'lock': threading.Lock()}
        return {'id': ident, 'spec': body.spec.model_dump(), 'state': env.state(), 'observation': env.observation().tolist()}

    @routes.post('/sessions/{ident}/step')
    def step(ident: Identifier, body: Step, request: Request):
        account = owner(request)
        entry = service.session(account, ident)
        policy = None
        if body.policy_id:
            _, checkpoint = service.checkpoint(account, body.policy_id)
            policy = Policy.from_dict(checkpoint['policy'])
        env, states = entry['env'], []
        with entry['lock']:
            for _ in range(body.steps):
                action = policy.action(env.observation()) if policy else body.action
                observation, reward, done, truncated, state = env.step(action)
                states.append(state)
                if done or truncated: break
        return {'id': ident, 'state': state, 'states': states, 'observation': observation.tolist(),
                'policy_id': body.policy_id, 'reward': sum(s['reward'] for s in states)}

    @routes.delete('/sessions/{ident}')
    def close_session(ident: Identifier, request: Request):
        service.session(owner(request), ident)
        with service.lock: service.sessions.pop(ident, None)
        return {'closed': True}

    @routes.post('/train', status_code=201)
    def create_training(body: Training, request: Request):
        return service.start(owner(request), body)

    @routes.get('/jobs')
    def list_jobs(request: Request):
        account = owner(request)
        with store.conn() as db:
            ids = [row[0] for row in db.execute('SELECT id FROM worlds10_jobs WHERE owner=? ORDER BY created DESC LIMIT 50', (account,))]
        return [service.get(account, ident) for ident in ids]

    @routes.get('/jobs/{ident}')
    def detail(ident: Identifier, request: Request):
        return service.get(owner(request), ident)

    @routes.post('/jobs/{ident}/cancel')
    def cancel(ident: Identifier, request: Request):
        account = owner(request)
        with service.lock:
            job = service.get(account, ident)
            if job['state'] in ('queued', 'running'): service.update(ident, 'pausing')
        return service.get(account, ident)

    @routes.post('/jobs/{ident}/resume')
    def resume(ident: Identifier, body: Resume, request: Request):
        account = owner(request)
        job = service.get(account, ident)
        config = Training.model_validate(job['config'] | {'budget_steps': body.budget_steps})
        return service.start(account, config, ident)

    @routes.get('/jobs/{ident}/export')
    def export(ident: Identifier, request: Request):
        job, checkpoint = service.checkpoint(owner(request), ident)
        if checkpoint['training_steps'] == 0:
            raise ValueError('Complete at least one learning update before exporting a trained controller')
        output = io.BytesIO()
        with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('policy.json', json.dumps(checkpoint['policy'], indent=2))
            archive.writestr('inference.py', INFERENCE_CODE)
            archive.writestr('world-spec.json', json.dumps(checkpoint['spec'], indent=2))
            archive.writestr('training-evidence.json', json.dumps({k:v for k,v in checkpoint.items() if k not in ('policy','rng')}, indent=2))
            archive.writestr('requirements.txt', 'numpy>=2.1,<3\n')
            archive.writestr('README.txt', 'Independent planar force controller. Use Controller.predict(observation). Sensor order and units are in policy.json. Requires numpy only. Simulation-trained; not validated for physical robot deployment.\n')
        return Response(output.getvalue(), media_type='application/zip',
                        headers={'Content-Disposition': f'attachment; filename="taskmint-world-{ident}.zip"'})

    return routes
