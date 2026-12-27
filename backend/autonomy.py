"""Owner-scoped safe uploads, durable autonomous jobs and retained model versions."""
import hashlib
import json
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.benchmarks import Benchmarks, Identifier
from backend.store import now

SCHEMA = '''
CREATE TABLE IF NOT EXISTS autonomy_holdouts (
 owner TEXT NOT NULL REFERENCES users(id), key TEXT NOT NULL, run TEXT NOT NULL REFERENCES research_runs(id),
 PRIMARY KEY(owner,key)
);
CREATE TABLE IF NOT EXISTS autonomy_versions (
 run TEXT NOT NULL REFERENCES research_runs(id), owner TEXT NOT NULL REFERENCES users(id),
 role TEXT NOT NULL, format TEXT NOT NULL, filename TEXT NOT NULL, payload BLOB NOT NULL,
 sha TEXT NOT NULL, PRIMARY KEY(run,role)
);
'''


class Controls(BaseModel):
    model_config = ConfigDict(extra='forbid')
    metric: Literal['mae','rmse','log_loss','error_rate'] = 'mae'
    seed: int = Field(default=42,ge=0,le=2**31-2)
    seconds: float = Field(default=20,ge=.2,le=180,allow_inf_nan=False)
    trials: int = Field(default=4,ge=1,le=12)
    epochs: int = Field(default=15,ge=1,le=100)
    max_risk: float = Field(default=.3,ge=0,le=1,allow_inf_nan=False)
    max_regression: float = Field(default=.07,ge=0,le=.3,allow_inf_nan=False)
    allowed_interventions: list[str] = Field(default_factory=lambda:['fine_tune','learning_rate','regularize','robust','balance','calibrate'],min_length=1,max_length=14)
    memory_enabled: bool = False
    advisory_actions: list[str] = Field(default_factory=list,max_length=14)

    @model_validator(mode='after')
    def actions(self):
        from repair3.engine import ACTION_DEFINITIONS
        allowed = {item[0] for item in ACTION_DEFINITIONS}
        if len(set(self.allowed_interventions)) != len(self.allowed_interventions) or set(self.allowed_interventions)-allowed:
            raise ValueError('Unsupported or repeated intervention')
        if len(set(self.advisory_actions)) != len(self.advisory_actions) or set(self.advisory_actions)-allowed:
            raise ValueError('Unsupported or repeated advisory intervention')
        return self


class JobConfig(Controls):
    model: Identifier
    dataset: Identifier


class AutonomyJobs(Benchmarks):
    def __init__(self,store,protocol='autonomy'):
        super().__init__(store,protocol)

    def create(self, config, keys=()):
        if config.get('protocol') != self.protocol:
            raise ValueError('Job protocol mismatch')
        ident, at = uuid4().hex, now()
        with self.store.conn() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute("SELECT COUNT(*) FROM research_runs WHERE state IN ('queued','running')").fetchone()[0] >= 4:
                raise ValueError('The research queue is full')
            if db.execute("SELECT 1 FROM research_runs WHERE owner=? AND state IN ('queued','running')",(self.store.owner,)).fetchone():
                raise ValueError('An experiment is already active for this owner')
            key_json = json.dumps(list(keys))
            if keys and (db.execute('SELECT 1 FROM autonomy_holdouts WHERE owner=? AND key IN (SELECT value FROM json_each(?)) LIMIT 1',(self.store.owner,key_json)).fetchone()
                         or db.execute('SELECT 1 FROM proof_rows WHERE owner=? AND key IN (SELECT value FROM json_each(?)) LIMIT 1',(self.store.owner,key_json)).fetchone()
                         or db.execute("SELECT 1 FROM runs r JOIN artifacts a ON a.id=r.dataset,json_each(a.metadata,'$._holdout_keys') k WHERE r.owner=? AND r.state IN ('queued','running') AND k.value IN (SELECT value FROM json_each(?)) LIMIT 1",(self.store.owner,key_json)).fetchone()):
                raise ValueError('Held-out examples were reserved or consumed. Supply fresh labeled examples.')
            memory = [json.loads(row[0]) for row in db.execute("SELECT m.entry FROM research_memory m JOIN research_runs r ON r.id=m.run WHERE m.owner=? AND json_extract(r.config,'$.protocol')=? ORDER BY m.rowid DESC LIMIT 64",(self.store.owner,self.protocol))] if config.get('memory_enabled',False) else []
            db.execute('INSERT INTO research_runs VALUES (?,?,?,?,?,?,?,?,?)',(ident,self.store.owner,'queued',json.dumps(config),json.dumps(memory),None,None,at,at))
            db.executemany('INSERT INTO autonomy_holdouts VALUES (?,?,?)',((self.store.owner,key,ident) for key in keys))
        return self.get(ident)

    def versions(self, ident):
        job = self.get(ident)
        # Version rows and the proof result are finalized in one transaction.
        # Legacy/orphaned rows attached to a failed run stay hidden pending an
        # integrity audit; they are not treated as a published candidate.
        if job['state'] != 'completed' or job.get('result') is None:
            return []
        with self.store.conn() as db:
            return [dict(row) for row in db.execute('SELECT role,format,filename,sha,length(payload) AS bytes FROM autonomy_versions WHERE run=? AND owner=? ORDER BY role',(ident,self.store.owner))]

    def memory_snapshot(self):
        with self.store.conn() as db:
            return [json.loads(row[0]) for row in db.execute("SELECT m.entry FROM research_memory m JOIN research_runs r ON r.id=m.run WHERE m.owner=? AND json_extract(r.config,'$.protocol')=? ORDER BY m.rowid DESC LIMIT 64",(self.store.owner,self.protocol))]

    def download(self, ident, version):
        job = self.get(ident)
        role = ('candidate' if (job.get('result') or {}).get('proof',{}).get('accepted') else 'original') if version == 'selected' else 'original'
        with self.store.conn() as db:
            row = db.execute('SELECT * FROM autonomy_versions WHERE run=? AND owner=? AND role=?',(ident,self.store.owner,role)).fetchone()
        if row is None:
            if role == 'original' and 'model' in job['config']:
                artifact = self.store.get_artifact(job['config']['model'],'autonomy_model')
                return artifact['payload'], 'original-model.json', 'application/json'
            raise KeyError('Model version not available')
        media = {'json':'application/json','zip':'application/zip'}.get(row['format'],'application/octet-stream')
        return row['payload'],row['filename'],media


def publish_versions(store, ident, owner, blobs, result, finalize=False):
    """Atomically and idempotently publish a run's immutable version set.

    All bytes and lineage are validated before acquiring the SQLite write lock;
    insertion is one transaction. Existing rows are never replaced. Exact
    replays succeed, while conflicting replays fail without changing storage.
    """
    if not isinstance(blobs, list) or not blobs:
        raise ValueError('At least one model artifact is required')
    checked = {}
    for blob in blobs:
        if (not isinstance(blob, dict) or blob.get('role') not in ('original', 'candidate')
                or not isinstance(blob.get('payload'), bytes) or not blob['payload']
                or len(blob['payload']) > 100_000_000
                or not isinstance(blob.get('filename'), str) or not blob['filename']
                or not isinstance(blob.get('format'), str) or not blob['format']):
            raise ValueError('Invalid bounded model artifact')
        role = blob['role']
        if role in checked:
            raise ValueError('Duplicate model artifact role')
        checked[role] = {'role': role, 'format': blob['format'], 'filename': blob['filename'],
                         'payload': blob['payload'], 'sha': hashlib.sha256(blob['payload']).hexdigest()}

    lineage = result.get('lineage') if isinstance(result, dict) else None
    if lineage is not None:
        if not isinstance(lineage, dict) or lineage.get('format') != 'taskmint.repair-lineage/1':
            raise ValueError('Candidate lineage format is invalid')
        if {'original', 'candidate'} - checked.keys():
            raise ValueError('Lineage requires both original and candidate artifacts')
        def canonical_hash(payload):
            try:
                value = json.loads(payload)
                return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError('Lineage-bound artifact is not valid JSON') from exc
        if canonical_hash(checked['original']['payload']) != lineage.get('baseline_payload_sha256'):
            raise ValueError('Original artifact does not match candidate lineage')
        if canonical_hash(checked['candidate']['payload']) != lineage.get('candidate_artifact_sha256'):
            raise ValueError('Candidate artifact does not match candidate lineage')
        if lineage.get('candidate_parent_sha256') != lineage.get('baseline_adapter_sha256'):
            raise ValueError('Candidate parent does not match the baseline lineage')

    with store.conn() as db:
        db.execute('BEGIN IMMEDIATE')
        job = db.execute('SELECT state,owner FROM research_runs WHERE id=?', (ident,)).fetchone()
        if job is None or job['owner'] != owner:
            raise KeyError('Research job not found')
        prior = {row['role']: dict(row) for row in db.execute(
            'SELECT role,format,filename,payload,sha FROM autonomy_versions WHERE run=? AND owner=?',
            (ident, owner))}
        if prior:
            if prior.keys() != checked.keys() or any(
                    any(prior[role][key] != checked[role][key] for key in ('format', 'filename', 'payload', 'sha'))
                    for role in prior):
                raise ValueError('A different artifact set has already been published for this run')
            if finalize and job['state'] != 'completed':
                raise ValueError('Artifacts exist without a completed publication; manual integrity review is required')
            return sorted(prior)
        if job['state'] != 'running':
            raise InterruptedError('Research job is no longer active; artifacts were not published')
        for role in ('original', 'candidate'):
            if role not in checked:
                continue
            item = checked[role]
            db.execute('INSERT INTO autonomy_versions VALUES (?,?,?,?,?,?,?)',
                       (ident, owner, role, item['format'], item['filename'], item['payload'], item['sha']))
        if finalize:
            published = [{key: item[key] for key in ('role', 'format', 'filename', 'sha')}
                         | {'bytes': len(item['payload'])} for item in checked.values()]
            final_result = dict(result)
            final_result['versions'] = sorted(published, key=lambda item: item['role'])
            changed = db.execute("UPDATE research_runs SET state='completed',result=?,error=NULL,updated=? "
                                 "WHERE id=? AND owner=? AND state='running'",
                                 (json.dumps(final_result, allow_nan=False), now(), ident, owner)).rowcount
            if not changed:
                raise InterruptedError('Research job changed before artifact publication committed')
            for index, case in enumerate(final_result.get('memory_cases', [])):
                db.execute('INSERT INTO research_memory VALUES (?,?,?,?)',
                           (ident, owner, str(index), json.dumps(case, allow_nan=False)))
    return sorted(checked)


def execute_job(store, ident, config, memory, emit):
    """Called only inside the supervised child. No owner identifier is accepted from HTTP."""
    with store.conn() as db:
        owner = db.execute('SELECT owner FROM research_runs WHERE id=?',(ident,)).fetchone()[0]
    scoped = store.scoped(owner)
    if config.get('protocol') == 'platform10':
        from platform10.core import run_task
        result = run_task(config,emit)
        blobs = result.pop('artifact_blobs',[])
    elif config.get('protocol') == 'worlds10':
        from worlds10.training import run_task
        result = run_task(config,emit)
        blobs = result.pop('artifact_blobs',[])
    elif config.get('domain') in ('vision','transformer'):
        if config['domain']=='vision':
            from domains.vision import run_experiment
        else:
            from domains.transformer import run_experiment
        result = run_experiment(config,emit)
        blobs = result.pop('artifact_blobs',[])
    else:
        from autonomy.runner import run_uploaded
        model = scoped.get_artifact(config['model'],'autonomy_model')
        dataset = scoped.get_artifact(config['dataset'],'autonomy_dataset')
        result, candidate = run_uploaded(json.loads(model['payload']),dataset['payload'],config,memory,emit)
        blobs = [{'role':'original','filename':'original-model.json','format':'json','payload':model['payload']},
                 {'role':'candidate','filename':'candidate-model.json','format':'json','payload':json.dumps(candidate,allow_nan=False).encode()}]
    publish_versions(store, ident, owner, blobs, result, finalize=True)
    result['versions'] = AutonomyJobs(scoped,config.get('protocol','autonomy')).versions(ident)
    return result


def router(store):
    routes = APIRouter(prefix='/api/v1/autonomy',tags=['Autonomous Improvement'])
    def owned(request):
        return store.scoped(request.state.session['id'])

    @routes.get('/adapters')
    def adapters():
        from autonomy.registry import catalogue
        return catalogue()

    @routes.get('/memory')
    def memory(request:Request,model:Identifier|None=None,dataset:Identifier|None=None):
        from reliable.memory import advise
        scoped=owned(request)
        cases=AutonomyJobs(scoped).memory_snapshot()
        if bool(model) != bool(dataset):
            raise ValueError('Provide both target model and dataset for transfer exclusions')
        advice=None
        if model:
            from autonomy.tabular import prepare
            item=scoped.get_artifact(model,'autonomy_model')
            data=scoped.get_artifact(dataset,'autonomy_dataset')
            if data['metadata']['model'] != model:
                raise ValueError('Dataset belongs to a different model')
            adapter,_,observed,_,_=prepare(json.loads(item['payload']),data['payload'],42)
            context={'source_id':observed.source_id,'task':adapter.task,'metric':'mae' if adapter.task=='regression' else 'log_loss',
                     'classes':adapter.classes,'family':adapter.family,'features':len(observed.data.features),
                     'rows':len(observed.data.x),'feature_keys':observed.metadata['feature_keys']}
            advice=advise(context,cases)
        exclusions=[]
        for index,row in enumerate(cases):
            assessment=advise({**row,'source_id':'explorer-unspecified-target','feature_keys':[]},[row])
            exclusions.append({'index':index,'source_id':row.get('source_id'),'action':row.get('action'),
                               'reasons':[entry['reason'] for entry in assessment['rejected']]})
        return {'cases':cases,'exclusions':exclusions,'target_advice':advice,'enabled_by_default':False,
                'scope':'Validation-only accumulated evidence. Select model and dataset to inspect target compatibility; at least three independent positive sources are required.'}

    @routes.post('/imports/model',status_code=201)
    async def model(request:Request,name:Annotated[str,Query(min_length=1,max_length=80)]='Uploaded model'):
        from backend.main import read_body
        from autonomy.tabular import load_package
        raw = await read_body(request,1_000_000)
        try:
            payload = json.loads(raw)
        except (ValueError,UnicodeDecodeError) as exc:
            raise ValueError('Model must be UTF-8 numeric JSON') from exc
        adapter,meta = load_package(payload)
        return owned(request).artifact('autonomy_model',name,raw,{'task':adapter.task,'family':adapter.family,'features':meta['features'],'parameters':adapter.parameter_count(),'format':payload.get('format',payload.get('version'))})

    @routes.post('/imports/dataset',status_code=201)
    async def dataset(request:Request,model:Identifier,name:Annotated[str,Query(min_length=1,max_length=80)]='Uploaded data'):
        from backend.main import read_body
        from autonomy.tabular import prepare
        scoped = owned(request)
        item = scoped.get_artifact(model,'autonomy_model')
        raw = await read_body(request,8_000_000)
        _,_,_,_,manifest = prepare(json.loads(item['payload']),raw,42)
        return scoped.artifact('autonomy_dataset',name,raw,{'model':model,'rows':manifest['rows'],'fingerprint':manifest['fingerprint'],'_holdout_keys':manifest['holdout_keys']})

    @routes.post('/examples/{task}',status_code=201)
    def example(task:Literal['regression','classification'],request:Request):
        from backend.demo import synthetic
        from autonomy.tabular import prepare
        raw_model,raw_data = synthetic(task)
        payload = json.loads(raw_model)
        adapter,meta,_,_,manifest = prepare(payload,raw_data,42)
        scoped = owned(request)
        model = scoped.artifact('autonomy_model','Example '+task,raw_model,{'task':task,'family':adapter.family,'features':meta['features'],'synthetic':True})
        dataset = scoped.artifact('autonomy_dataset','Example data',raw_data,{'model':model['id'],'rows':manifest['rows'],'fingerprint':manifest['fingerprint'],'_holdout_keys':manifest['holdout_keys'],'synthetic':True})
        return {'model':model,'dataset':dataset}

    @routes.post('/examples/{domain}/run',status_code=201)
    def domain_example(domain:Literal['vision','transformer'],controls:Controls,request:Request):
        return AutonomyJobs(owned(request)).create({**controls.model_dump(),'protocol':'autonomy','domain':domain})

    @routes.post('/jobs',status_code=201)
    def create(config:JobConfig,request:Request):
        from autonomy.tabular import prepare
        scoped = owned(request)
        model = scoped.get_artifact(config.model,'autonomy_model')
        dataset = scoped.get_artifact(config.dataset,'autonomy_dataset')
        if dataset['metadata']['model'] != config.model:
            raise ValueError('Dataset was validated for a different model')
        adapter,_,_,_,manifest = prepare(json.loads(model['payload']),dataset['payload'],config.seed)
        if config.metric not in (('mae','rmse') if adapter.task=='regression' else ('log_loss','error_rate')):
            raise ValueError('Metric does not match model task')
        keys = [] if dataset['metadata'].get('synthetic') else manifest['holdout_keys']
        return AutonomyJobs(scoped).create({**config.model_dump(),'protocol':'autonomy'},keys)

    @routes.get('/jobs')
    def listing(request:Request):
        return AutonomyJobs(owned(request)).list()

    @routes.get('/jobs/{ident}')
    def get(ident:Identifier,request:Request):
        return AutonomyJobs(owned(request)).get(ident)

    @routes.post('/jobs/{ident}/cancel')
    def cancel(ident:Identifier,request:Request):
        return AutonomyJobs(owned(request)).cancel(ident)

    @routes.get('/jobs/{ident}/report')
    def report(ident:Identifier,request:Request):
        result = AutonomyJobs(owned(request)).get(ident)['result']
        if result is None:
            raise KeyError('Report not ready')
        return Response(json.dumps(result,allow_nan=False),media_type='application/json',headers={'Content-Disposition':'attachment; filename="taskmint-proof.json"'})

    @routes.get('/jobs/{ident}/versions')
    def versions(ident:Identifier,request:Request):
        return AutonomyJobs(owned(request)).versions(ident)

    @routes.get('/jobs/{ident}/download')
    def download(ident:Identifier,request:Request,version:Literal['original','selected']='selected'):
        payload,filename,media = AutonomyJobs(owned(request)).download(ident,version)
        return Response(payload,media_type=media,headers={'Content-Disposition':f'attachment; filename="{filename}"'})
    return routes
