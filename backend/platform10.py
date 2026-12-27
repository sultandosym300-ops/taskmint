"""Authenticated request-to-model endpoints; owner scope comes from session only."""
from pathlib import Path
import json
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from backend.autonomy import AutonomyJobs
from backend.benchmarks import Identifier
from platform10.core import plan_request


class AudioRecord(BaseModel):
    model_config = ConfigDict(extra='forbid')
    label: str = Field(min_length=1, max_length=80)
    wav_base64: str = Field(min_length=20, max_length=2_700_000)


class RequestConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    request: str = Field(min_length=3, max_length=2000)
    seed: int = Field(default=17, ge=0, le=1000000)
    seconds: float = Field(default=20, ge=1, le=180, allow_inf_nan=False)
    epochs: int = Field(default=6, ge=1, le=40)
    dataset: Literal['wine', 'csv', 'audio', 'spoken_digits'] | None = None
    csv_text: str | None = Field(default=None, max_length=1_000_000)
    target: str | None = Field(default=None, max_length=100)
    audio_records: list[AudioRecord] | None = Field(default=None, max_length=300)
    rights_confirmed: bool = False
    use_local_planner: bool = False


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: Literal['commons','openverse','huggingface','openstax','gutenberg','arxiv']
    query: str = Field(min_length=2,max_length=150)
    limit: int = Field(default=3,ge=1,le=5)


class AcquireConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str = Field(pattern='^[a-f0-9]{64}$')


def router(store):
    routes = APIRouter(prefix='/api/v1/platform10', tags=['Local Model Creation'])

    def jobs(request):
        return AutonomyJobs(store.scoped(request.state.session['id']), protocol='platform10')

    def engine(request):
        from platform10.knowledge import KnowledgeEngine
        # Cache is owner-scoped to avoid revealing the owner's queries/materials.
        return KnowledgeEngine(Path(store.path).parent / 'knowledge-cache' / request.state.session['id'])

    @routes.post('/plan')
    def plan(config: RequestConfig, request: Request):
        return plan_request(**config.model_dump())

    @routes.get('/local-planner')
    def local_planner_status(request: Request):
        from platform10.local_planner import resource_status
        return resource_status()

    @routes.post('/local-planner/prepare')
    def prepare_local_planner(request: Request):
        from platform10.local_planner import prepare_resources
        return prepare_resources()

    @routes.post('/jobs', status_code=201)
    def create(config: RequestConfig, request: Request):
        payload = config.model_dump(exclude_none=True)
        plan = plan_request(**payload)
        if not plan['executable']:
            raise ValueError(plan.get('reason','Supply the requested labeled data'))
        keys = []
        if plan['adapter'] not in ('wine','digits','sms','world') and not plan.get('builtin_audio') and not plan.get('builtin_series'):
            if not payload['rights_confirmed']:
                raise ValueError('Confirm you have rights to use the supplied data and labels')
            from platform10.data import prepare
            manifest = prepare(plan,payload)['manifest']
            keys = manifest['holdout_keys']
            with store.conn() as db:
                if db.execute('SELECT 1 FROM autonomy_holdouts WHERE owner=? AND key IN (SELECT value FROM json_each(?)) LIMIT 1',
                              (jobs(request).store.owner,json.dumps(manifest['all_row_keys']))).fetchone():
                    raise ValueError('Some supplied features were previously reserved for independent testing; supply fresh data')
        return jobs(request).create(payload | {'protocol':'platform10'}, keys)

    @routes.get('/jobs')
    def listing(request: Request):
        return jobs(request).list()

    @routes.get('/jobs/{ident}')
    def detail(ident: Identifier, request: Request):
        return jobs(request).get(ident)

    @routes.post('/jobs/{ident}/cancel')
    def cancel(ident: Identifier, request: Request):
        return jobs(request).cancel(ident)

    @routes.post('/jobs/{ident}/resume',status_code=201)
    def resume(ident: Identifier, request: Request):
        job = jobs(request).get(ident)
        if job['state'] not in ('cancelled','failed'):
            raise ValueError('Only interrupted or failed training can resume')
        if any(event.get('type') in ('selection_frozen','export_ready') for event in job['events']):
            raise ValueError('Final evaluation may have started; use fresh independent data')
        checkpoints = [event['checkpoint'] for event in job['events'] if event.get('type') == 'checkpoint']
        if not checkpoints:
            raise ValueError('No completed candidate checkpoint is available; start a new run')
        with store.conn() as db:
            if db.execute("SELECT 1 FROM research_runs WHERE owner=? AND json_extract(config,'$.resume_from')=? LIMIT 1",
                          (jobs(request).store.owner,ident)).fetchone():
                raise ValueError('This checkpoint already has a continuation; resume that continuation if interrupted')
        # The old job keeps the original reservation. Resume uses that same owner data.
        return jobs(request).create(job['config'] | {'resume_from':ident, 'resume_checkpoint':checkpoints[-1]})

    @routes.get('/jobs/{ident}/export')
    def export(ident: Identifier, request: Request, version: Literal['selected','original','candidate']='selected'):
        owned = jobs(request)
        if version == 'candidate':
            owned.get(ident)
            with store.conn() as db:
                row = db.execute('SELECT payload,filename,format FROM autonomy_versions WHERE run=? AND owner=? AND role=?',(ident,owned.store.owner,'candidate')).fetchone()
            if row is None:
                raise KeyError('Candidate export is not ready')
            payload, filename, media = row['payload'], row['filename'], 'application/zip' if row['format']=='zip' else 'application/octet-stream'
        else:
            payload,filename,media = owned.download(ident,version)
        return Response(payload,media_type='application/zip' if filename.endswith('.zip') else media,
                        headers={'Content-Disposition':f'attachment; filename="{filename}"'})

    @routes.post('/knowledge/search')
    def search(config: SearchConfig, request: Request):
        return engine(request).search(**config.model_dump())

    @routes.post('/knowledge/acquire')
    def acquire(config: AcquireConfig, request: Request):
        return engine(request).acquire(config.id)

    return routes
