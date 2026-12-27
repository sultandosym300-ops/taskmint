"""Authenticated repair-science study contract; no executable user inputs."""
import json
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.benchmarks import Benchmarks, Identifier
from backend.published_reports import has_published_json, load_json
from backend.store import now

Issue = Literal['label_noise', 'class_imbalance', 'overfitting', 'underfitting', 'distribution_shift',
                'missing_features', 'optimization', 'poor_calibration', 'data_leakage', 'preprocessing', 'clean']
Method = Literal['original', 'finetune', 'optuna', 'data_centric', 'taskmint2', 'repair3_cold', 'repair3_full', 'specialist']


class RepairConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    protocol: Literal['repair3'] = 'repair3'
    suite: Literal['controlled', 'natural', 'both'] = 'natural'
    datasets: list[Literal['diabetes','breast_cancer','wine']] = Field(default_factory=lambda: ['diabetes','breast_cancer','wine'], min_length=1, max_length=3)
    issues: list[Issue] = Field(default_factory=lambda: ['label_noise','class_imbalance','overfitting','underfitting','distribution_shift','missing_features','optimization'], min_length=1, max_length=11)
    controlled_tasks: list[Literal['regression','classification']] = Field(default_factory=lambda:['regression','classification'], min_length=1, max_length=2)
    families: list[Literal['mlp','linear']] = Field(default_factory=lambda:['mlp','linear'], min_length=1, max_length=2)
    seeds: list[Annotated[int, Field(ge=0, le=1000000)]] = Field(default_factory=lambda:[101,211,307], min_length=1, max_length=5)
    methods: list[Method] = Field(default_factory=lambda:['original','finetune','optuna','data_centric','taskmint2','repair3_cold','repair3_full'], min_length=2, max_length=8)
    trials: int = Field(default=3, ge=1, le=8)
    epochs: int = Field(default=12, ge=2, le=60)
    seconds: float = Field(default=3, ge=.2, le=15, allow_inf_nan=False)
    hidden: Literal[8,16,32] = 16
    metric: Literal['auto','mae','rmse','log_loss','error_rate'] = 'auto'
    memory_warmup: bool = True
    device: Literal['cpu'] = 'cpu'
    include_scheduler: bool = False

    @model_validator(mode='after')
    def coherent(self):
        for name in ('datasets','issues','controlled_tasks','families','seeds','methods'):
            values=getattr(self,name)
            if len(values)!=len(set(values)):
                raise ValueError(f'{name} must not contain duplicates')
        if self.metric!='auto':
            tasks=set(self.controlled_tasks) if self.suite in ('controlled','both') else set()
            if self.suite in ('natural','both'):
                tasks.update('regression' if name=='diabetes' else 'classification' for name in self.datasets)
            if any(self.metric not in (('mae','rmse') if task=='regression' else ('log_loss','error_rate')) for task in tasks):
                raise ValueError('Metric does not match all requested task types; choose auto')
        from repair3.runner import estimate_case_count
        count=estimate_case_count(self.model_dump())
        donors=4*len(self.families) if self.memory_warmup else 0
        if (count*len(self.methods)+donors)*self.seconds>1800:
            raise ValueError('Configured study ceiling exceeds 30 minutes; reduce cases, seeds or per-arm cap')
        return self


def router(store):
    routes=APIRouter(prefix='/api/v1/repair-studies',tags=['Repair Scientist 3.0'])

    def owned(request):
        return Benchmarks(store.scoped(request.state.session['id']), protocol='repair3')

    @routes.get('')
    def listing(request:Request):
        return owned(request).list()

    @routes.post('',status_code=201)
    def create(config:RepairConfig,request:Request):
        return owned(request).create(config.model_dump())

    @routes.post('/reference',status_code=201)
    def reference(request:Request):
        path=Path(__file__).resolve().parents[1]/'examples/repair-scientist/report.json'
        if not has_published_json(path):
            raise KeyError('The published 3.0 study is not installed')
        result=load_json(path)
        result['source_report']='published_repair3_study'
        jobs=owned(request)
        ident,at=uuid4().hex,now()
        with store.conn() as db:
            db.execute('INSERT INTO research_runs VALUES (?,?,?,?,?,?,?,?,?)',
                       (ident,jobs.store.owner,'completed',json.dumps(result['config']),'[]',json.dumps(result,allow_nan=False),None,at,at))
            db.execute('INSERT INTO research_events(run,at,payload) VALUES (?,?,?)',
                       (ident,at,json.dumps({'type':'published_study_loaded','note':'Recorded 3.0 evidence; no new training requested.'})))
        return jobs.get(ident)

    @routes.get('/{ident}')
    def detail(ident:Identifier,request:Request):
        return owned(request).get(ident)

    @routes.post('/{ident}/cancel')
    def cancel(ident:Identifier,request:Request):
        return owned(request).cancel(ident)

    @routes.get('/{ident}/export/{format}')
    def export(ident:Identifier,format:Literal['json','csv','pdf'],request:Request):
        from repair3.reporting import export_report
        run=owned(request).get(ident)
        if run['result'] is None:
            raise ValueError('Complete the study before exporting its evidence')
        content,media=export_report(run['result']|{'id':ident},format)
        return Response(content,media_type=media,headers={'Content-Disposition':f'attachment; filename="taskmint3-{ident}.{format}"'})

    return routes
