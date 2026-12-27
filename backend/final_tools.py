"""Authenticated procedural environments and opt-in aggregate-only advice."""
import json
from typing import Annotated, Literal

from fastapi import Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field
from scientist.advisor import advise
from worlds.compositional import FAMILIES, generate, verify, solve, twin, practice, benchmark, export_tasks

Family = Literal['logistics', 'laboratory', 'arithmetic', 'physics']


class Actions(BaseModel):
    model_config = ConfigDict(extra='forbid')
    family: Family
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    actions: list[Annotated[str, Field(max_length=120)]] = Field(max_length=64)


class AdvisoryRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    provider: Literal['ollama', 'gemini'] = 'ollama'
    model: str = Field(default='', max_length=100)
    api_key: str | None = Field(default=None, max_length=256, repr=False)
    consent: bool = False
    summary: dict = Field(default_factory=dict)


def register_final_tools(app, workspace):
    @app.get('/api/v1/resources')
    def resources(request: Request):
        workspace(request)
        import importlib.util
        import psutil
        memory = psutil.virtual_memory()
        result = {'device': 'cpu', 'logical_cpus': psutil.cpu_count(), 'physical_cpus': psutil.cpu_count(logical=False),
                  'ram_total_bytes': memory.total, 'ram_available_bytes': memory.available,
                  'deep_runtime_installed': importlib.util.find_spec('torch') is not None,
                  'cloud_gpu_required': False, 'gpu_tested': False}
        if result['deep_runtime_installed']:
            import torch
            result.update({'torch_version': torch.__version__, 'cuda_available': torch.cuda.is_available(),
                           'cuda_devices': torch.cuda.device_count() if torch.cuda.is_available() else 0})
        return result

    @app.get('/api/v1/agent-lab/worlds')
    def worlds(request: Request):
        workspace(request)
        return {'families': list(FAMILIES), 'limits': {'actions': 64, 'export_tasks': 64},
                'policy': 'Exact procedural simulation; no arbitrary code or network tools'}

    @app.get('/api/v1/agent-lab/tasks/{family}/{seed}')
    def task(family: Family, seed: int, request: Request):
        workspace(request)
        if not 0 <= seed <= 2**31 - 1:
            raise ValueError('Seed is out of range')
        generated = generate(family, seed)
        other = twin(generated)
        return {'task': generated, 'reference': solve(generated), 'twin': other, 'twin_reference': solve(other)}

    @app.post('/api/v1/agent-lab/verify')
    def check(body: Actions, request: Request):
        workspace(request)
        outcome = verify(generate(body.family, body.seed), body.actions)
        return {'outcome': outcome, 'practice': practice([outcome], seed=body.seed)}

    @app.get('/api/v1/agent-lab/transfer')
    def transfer(request: Request):
        workspace(request)
        return benchmark()

    @app.get('/api/v1/agent-lab/export/{family}')
    def export(family: Family, request: Request):
        workspace(request)
        rows = export_tasks(family)
        return Response('\n'.join(json.dumps(row, sort_keys=True) for row in rows) + '\n',
                        media_type='application/x-ndjson',
                        headers={'Content-Disposition': f'attachment; filename="taskmint-{family}.jsonl"'})

    @app.post('/api/v1/scientist/advice')
    def advice(body: AdvisoryRequest, request: Request):
        workspace(request)
        return advise(body.summary, provider=body.provider, model=body.model, api_key=body.api_key, consent=body.consent)
