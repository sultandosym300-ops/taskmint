"""Bounded benchmark contract, durable owner-scoped jobs, and HTTP routes."""
import hashlib
import json
import re
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.store import now
from backend.published_reports import has_published_json, load_json

DatasetName = Literal['diabetes', 'breast_cancer', 'wine']
MethodName = Literal['original', 'finetune', 'optuna', 'taskmint_cold', 'taskmint_full', 'taskmint_no_targeting', 'taskmint_explore', 'research_intelligence']
Identifier = Annotated[str, Field(pattern=r'^[a-f0-9]{32}$')]


class BenchmarkConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    datasets: list[DatasetName] = Field(default_factory=lambda: ['diabetes', 'breast_cancer', 'wine'], min_length=1, max_length=3)
    seeds: list[Annotated[int, Field(ge=0, le=1000000)]] = Field(default_factory=lambda: [11, 23, 37], min_length=1, max_length=10)
    methods: list[MethodName] = Field(default_factory=lambda: ['original', 'finetune', 'optuna', 'taskmint_cold', 'taskmint_full', 'taskmint_no_targeting'], min_length=2, max_length=7)
    trials: int = Field(default=4, ge=1, le=12)
    epochs: int = Field(default=15, ge=2, le=100)
    seconds: float = Field(default=5, ge=.2, le=30, allow_inf_nan=False)
    hidden: Literal[16, 32] = 16
    metric: Literal['auto', 'mae', 'rmse', 'log_loss', 'error_rate'] = 'auto'
    memory_warmup: bool = True
    device: Literal['cpu', 'cuda'] = 'cpu'

    @model_validator(mode='after')
    def coherent(self):
        for key in ('datasets', 'seeds', 'methods'):
            values = getattr(self, key)
            if len(values) != len(set(values)):
                raise ValueError(f'{key} must not contain duplicates')
        if self.metric != 'auto':
            if ('diabetes' in self.datasets) != (self.metric in ('mae', 'rmse')):
                raise ValueError('Choose auto for mixed tasks, or a metric matching the dataset task')
            if 'diabetes' in self.datasets and len(self.datasets) > 1:
                raise ValueError('Mixed tasks require auto metric')
        if len(self.datasets) * len(self.seeds) * (len(self.methods) + int(self.memory_warmup)) * self.seconds > 1800:
            raise ValueError('Total configured research ceiling exceeds 30 minutes')
        return self


SCHEMA = '''
CREATE TABLE IF NOT EXISTS research_runs (
 id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES users(id), state TEXT NOT NULL,
 config TEXT NOT NULL, memory_snapshot TEXT NOT NULL, result TEXT, error TEXT,
 created TEXT NOT NULL, updated TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS research_owner ON research_runs(owner,created);
CREATE TABLE IF NOT EXISTS research_events (
 seq INTEGER PRIMARY KEY, run TEXT NOT NULL REFERENCES research_runs(id), at TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS research_event_run ON research_events(run,seq);
CREATE TABLE IF NOT EXISTS research_decisions (
nid INTEGER PRIMARY KEY, run TEXT NOT NULL REFERENCES research_runs(id), decision_id TEXT NOT NULL, at TEXT NOT NULL, payload TEXT NOT NULL, sha256 TEXT NOT NULL, UNIQUE(run,decision_id), UNIQUE(run,nid));
CREATE INDEX IF NOT EXISTS research_decision_run ON research_decisions(run,nid);
CREATE TRIGGER IF NOT EXISTS research_decisions_no_update BEFORE UPDATE ON research_decisions
BEGIN SELECT RAISE(ABORT, 'research decision records are immutable'); END;
CREATE TRIGGER IF NOT EXISTS research_decisions_no_delete BEFORE DELETE ON research_decisions
BEGIN SELECT RAISE(ABORT, 'research decision records are immutable'); END;
CREATE TABLE IF NOT EXISTS research_memory (
 run TEXT NOT NULL REFERENCES research_runs(id), owner TEXT NOT NULL REFERENCES users(id),
 case_id TEXT NOT NULL, entry TEXT NOT NULL, PRIMARY KEY(run,case_id)
);
'''


class Benchmarks:
    def __init__(self, store, protocol='benchmark2'):
        self.store = store
        self.protocol = protocol

    def setup(self):
        with self.store.conn() as db:
            db.executescript(SCHEMA)

    def create(self, config):
        ident, at = uuid4().hex, now()
        with self.store.conn() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute("SELECT COUNT(*) FROM research_runs WHERE state IN ('queued','running')").fetchone()[0] >= 4:
                raise ValueError('The research queue is full')
            memory = [json.loads(row[0]) for row in db.execute(
                """SELECT m.entry FROM research_memory m JOIN research_runs r ON r.id=m.run
                WHERE m.owner=? AND COALESCE(json_extract(r.config,'$.protocol'),'benchmark2')=?
                ORDER BY m.rowid DESC LIMIT 2000""", (self.store.owner, self.protocol))]
            db.execute('INSERT INTO research_runs VALUES (?,?,?,?,?,?,?,?,?)',
                       (ident, self.store.owner, 'queued', json.dumps(config), json.dumps(memory), None, None, at, at))
        return self.get(ident)

    def list(self):
        with self.store.conn() as db:
            return [dict(row) | {'config': json.loads(row['config'])} for row in db.execute(
                """SELECT id,state,config,error,created,updated FROM research_runs WHERE owner=?
                AND COALESCE(json_extract(config,'$.protocol'),'benchmark2')=? ORDER BY created DESC LIMIT 50""",
                (self.store.owner, self.protocol))]

    def get(self, ident):
        with self.store.conn() as db:
            row = db.execute("""SELECT id,state,config,result,error,created,updated FROM research_runs WHERE id=? AND owner=?
                AND COALESCE(json_extract(config,'$.protocol'),'benchmark2')=?""",
                             (ident, self.store.owner, self.protocol)).fetchone()
            if row is None:
                raise KeyError('Benchmark not found')
            events = [{'seq': e['seq'], 'at': e['at'], **json.loads(e['payload'])} for e in db.execute(
                'SELECT * FROM research_events WHERE run=? ORDER BY seq DESC LIMIT 250', (ident,))]
        with self.store.conn() as db:
            decisions = [dict(item) for item in db.execute('SELECT nid,decision_id,at,payload,sha256 FROM research_decisions WHERE run=? ORDER BY nid', (ident,))]
        for decision in decisions:
            digest = hashlib.sha256(decision['payload'].encode('utf-8')).hexdigest()
            if digest != decision['sha256']:
                raise ValueError('Research decision audit hash mismatch')
            decision['payload'] = json.loads(decision['payload'])
        return dict(row) | {'config': json.loads(row['config']), 'result': json.loads(row['result']) if row['result'] else None,
                            'events': list(reversed(events)), 'decisions': decisions}

    def cancel(self, ident):
        self.get(ident)
        with self.store.conn() as db:
            db.execute("UPDATE research_runs SET state='cancelled',updated=? WHERE id=? AND owner=? AND state IN ('queued','running')",
                       (now(), ident, self.store.owner))
        return self.get(ident)

    def recover(self):
        with self.store.conn() as db:
            db.execute("UPDATE research_runs SET state='failed',error='Service stopped before benchmark finished',updated=? WHERE state='running'", (now(),))

    def claim(self):
        with self.store.conn() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT * FROM research_runs WHERE state='queued' ORDER BY created,id LIMIT 1").fetchone()
            if row is None:
                return None
            db.execute("UPDATE research_runs SET state='running',updated=? WHERE id=?", (now(), row['id']))
        return dict(row) | {'config': json.loads(row['config']), 'memory_snapshot': json.loads(row['memory_snapshot'])}

    def state(self, ident):
        with self.store.conn() as db:
            return db.execute('SELECT state FROM research_runs WHERE id=?', (ident,)).fetchone()[0]

    @staticmethod
    def _contains_test_outcome(value):
        if isinstance(value, dict):
            for key, item in value.items():
                lowered = str(key).lower()
                if lowered == 'test_data_used' and item is False:
                    continue
                if re.search(r'(^|_)test($|_)', lowered) or Benchmarks._contains_test_outcome(item):
                    return True
            return False
        if isinstance(value, (list, tuple)):
            return any(Benchmarks._contains_test_outcome(item) for item in value)
        return False

    @staticmethod
    def _record_decision_db(db, ident, record, timestamp=None):
        if not isinstance(record, dict) or not isinstance(record.get('decision_id'), str) or not record['decision_id'] or len(record['decision_id']) > 128:
            raise ValueError('Research decision requires a bounded decision_id')
        if Benchmarks._contains_test_outcome(record):
            raise ValueError('Research decision cannot include test data or outcomes')
        try:
            payload = json.dumps(record, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError('Research decision must be finite JSON data') from exc
        if len(payload.encode('utf-8')) > 1_000_000:
            raise ValueError('Research decision exceeds the audit record limit')
        sha = hashlib.sha256(payload.encode('utf-8')).hexdigest()
        state = db.execute('SELECT state FROM research_runs WHERE id=?', (ident,)).fetchone()
        if state is None:
            raise KeyError('Research run not found')
        if state['state'] != 'running':
            raise InterruptedError('Research run is no longer active')
        prior = db.execute('SELECT payload,sha256 FROM research_decisions WHERE run=? AND decision_id=?',(ident,record['decision_id'])).fetchone()
        if prior:
            if prior['payload'] == payload and prior['sha256'] == sha:
                return {'decision_id':record['decision_id'],'sha256':sha,'replayed':True}
            raise ValueError('Research decision_id already exists with different content')
        seq = db.execute('SELECT COALESCE(MAX(nid),0)+1 FROM research_decisions WHERE run=?',(ident,)).fetchone()[0]
        db.execute('INSERT INTO research_decisions(run,decision_id,at,payload,sha256) VALUES (?,?,?,?,?)',
                   (ident,record['decision_id'],timestamp or now(),payload,sha))
        return {'decision_id':record['decision_id'],'sha256':sha,'seq':seq,'replayed':False}

    def record_decision(self, ident, record):
        with self.store.conn() as db:
            db.execute('BEGIN IMMEDIATE')
            return self._record_decision_db(db, ident, record)

    def emit(self, ident, event):
        with self.store.conn() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT state FROM research_runs WHERE id=?', (ident,)).fetchone()[0] != 'running':
                raise InterruptedError('Benchmark cancelled')
            timestamp = now()
            if event.get('type') == 'research_decision':
                self._record_decision_db(db, ident, event.get('decision'), timestamp)
            db.execute('INSERT INTO research_events(run,at,payload) VALUES (?,?,?)', (ident, timestamp, json.dumps(event, allow_nan=False)))

    def finish(self, ident, result=None, error=None):
        with self.store.conn() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT state,owner FROM research_runs WHERE id=?', (ident,)).fetchone()
            if row['state'] != 'running':
                return
            db.execute('UPDATE research_runs SET state=?,result=?,error=?,updated=? WHERE id=?',
                       ('failed' if error else 'completed', json.dumps(result, allow_nan=False) if result else None, error, now(), ident))
            if result:
                for index, case in enumerate(result.get('memory_cases', [])):
                    db.execute('INSERT INTO research_memory VALUES (?,?,?,?)', (ident, row['owner'], str(index), json.dumps(case, allow_nan=False)))


def router(store):
    routes = APIRouter(prefix='/api/v1/benchmarks', tags=['Research Benchmark'])

    def owned(request):
        return Benchmarks(store.scoped(request.state.session['id']))

    @routes.get('')
    def listing(request: Request):
        return owned(request).list()

    @routes.post('', status_code=201)
    def create(config: BenchmarkConfig, request: Request):
        if config.device == 'cuda':
            from research.torch_engine import ensure_cuda
            try:
                ensure_cuda()
            except RuntimeError as exc:
                raise ValueError(str(exc)) from exc
        jobs = owned(request)
        try:
            from backend.independent_benchmark import IndependentBenchmarkController
            IndependentBenchmarkController(store, jobs)._check_ready()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return jobs.create(config.model_dump())

    @routes.post('/reference', status_code=201)
    def reference(request: Request):
        path = Path(__file__).resolve().parents[1] / 'examples/research-benchmark/report.json'
        if not has_published_json(path):
            raise KeyError('The published reference study is not installed')
        result = load_json(path)
        result['source_report'] = 'published_primary_study'
        jobs = owned(request)
        ident, at = uuid4().hex, now()
        with store.conn() as db:
            db.execute('INSERT INTO research_runs VALUES (?,?,?,?,?,?,?,?,?)',
                       (ident, jobs.store.owner, 'completed', json.dumps(result['config']), '[]', json.dumps(result), None, at, at))
            db.execute('INSERT INTO research_events(run,at,payload) VALUES (?,?,?)',
                       (ident, at, json.dumps({'type': 'published_study_loaded', 'note': 'Recorded reference results; no new training was requested.'})))
        return jobs.get(ident)

    @routes.get('/{ident}')
    def detail(ident: Identifier, request: Request):
        return owned(request).get(ident)

    @routes.post('/{ident}/cancel')
    def cancel(ident: Identifier, request: Request):
        return owned(request).cancel(ident)

    @routes.get('/{ident}/export/{format}')
    def export(ident: Identifier, format: Literal['json', 'csv', 'pdf'], request: Request):
        from research.reporting import export_report
        run = owned(request).get(ident)
        if run['result'] is None:
            raise ValueError('Complete the benchmark before exporting a scientific report')
        content, media = export_report(run['result'] | {'id': ident}, format)
        return Response(content, media_type=media, headers={'Content-Disposition': f'attachment; filename="taskmint-{ident}.{format}"'})

    return routes
