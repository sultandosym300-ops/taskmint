"""Authenticated API for durable Phase 5 research sessions."""
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from research.session import SessionRepository
from research.orchestrator import Orchestrator
from research.gaps import detect_gaps
from research.planner import AutonomousResearchPlanner

SessionId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class SessionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    goal: str = Field(min_length=1, max_length=2000)
    constraints: dict[str, Any] = Field(default_factory=dict)
    budget: dict[str, Any] | None = None
    mode: Literal["ASSISTED", "SUPERVISED_AUTONOMY", "BOUNDED_AUTONOMY"] = "ASSISTED"


class SessionTransition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_state: str
    target_state: str
    event_id: str = Field(min_length=1, max_length=128)
    payload: dict[str, Any] = Field(default_factory=dict)


class HypothesisCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assertion: str = Field(min_length=1, max_length=2000)
    independent_variable: str = Field(min_length=1, max_length=500)
    dependent_variable: str = Field(min_length=1, max_length=500)
    control: str = Field(min_length=1, max_length=500)
    expected_direction: Literal["lower", "higher"]
    practical_effect_threshold: float = Field(gt=0, allow_inf_nan=False)
    alternative_explanations: list[str] = Field(default_factory=list, max_length=20)
    required_replicates: int = Field(default=5, ge=5, le=100)
    supersedes: str | None = None


class ProtocolCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    protocol: dict[str, Any]
    hypothesis: str | None = None
    source_snapshot_id: str | None = None
    idempotency_key: str | None = Field(default=None, max_length=128)


class EvidenceCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["DIRECT_OBSERVATION", "STATISTICAL_RESULT", "REPRODUCIBILITY_RESULT", "INTERPRETATION", "EXTERNAL_EVIDENCE", "UNVERIFIED_CLAIM"]
    payload: dict[str, Any]


class HypothesisTransition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["PROPOSED", "APPROVED", "TESTING", "SUPPORTED", "REJECTED", "INCONCLUSIVE", "CONFLICTING_EVIDENCE", "ABANDONED"]
    evidence: dict[str, Any] = Field(default_factory=dict)


def router(store):
    routes = APIRouter(prefix="/api/v1/research/sessions", tags=["Autonomous Research"])

    def owned(request):
        return SessionRepository(store.scoped(request.state.session["id"]))

    @routes.post("", status_code=201)
    def create(body: SessionCreate, request: Request):
        return owned(request).create(body.goal, body.constraints, body.budget, body.mode)

    @routes.get("")
    def listing(request: Request):
        return owned(request).list()

    @routes.get("/{ident}")
    def detail(ident: SessionId, request: Request):
        repo = owned(request)
        return repo.get(ident) | {"events": repo.events(ident)}

    @routes.post("/{ident}/transition")
    def transition(ident: SessionId, body: SessionTransition, request: Request):
        return owned(request).transition(ident, body.expected_state, body.target_state, body.payload,
                                         event_id=body.event_id)

    @routes.post("/{ident}/hypotheses", status_code=201)
    def create_hypothesis(ident: SessionId, body: HypothesisCreate, request: Request):
        return Orchestrator(request_store(request)).add_hypothesis(ident, body.assertion, body.independent_variable,
            body.dependent_variable, body.control, body.expected_direction, body.practical_effect_threshold,
            body.alternative_explanations, body.required_replicates, supersedes=body.supersedes)

    @routes.get("/{ident}/hypotheses")
    def list_hypotheses(ident: SessionId, request: Request):
        return Orchestrator(request_store(request)).hypotheses(ident)

    @routes.post("/{ident}/hypotheses/{hypothesis}/transition")
    def transition_hypothesis(ident: SessionId, hypothesis: SessionId, body: HypothesisTransition, request: Request):
        repo = Orchestrator(request_store(request))
        if not any(row["id"] == hypothesis for row in repo.hypotheses(ident)):
            raise KeyError("Hypothesis not found")
        return repo.transition_hypothesis(hypothesis, body.status, body.evidence)

    @routes.post("/{ident}/experiments", status_code=201)
    def create_experiment(ident: SessionId, body: ProtocolCreate, request: Request):
        repo = Orchestrator(request_store(request))
        available = False
        if body.source_snapshot_id:
            repo.source_snapshot(ident, body.source_snapshot_id)
            available = True
        return repo.create_experiment(ident, body.protocol, available, body.hypothesis, body.idempotency_key)

    @routes.post("/{ident}/source-snapshots", status_code=201)
    def capture_source(ident: SessionId, request: Request):
        from pathlib import Path
        return Orchestrator(request_store(request)).capture_source(ident, Path(__file__).resolve().parents[1])

    @routes.get("/{ident}/gaps")
    def gaps(ident: SessionId, request: Request):
        scoped = request_store(request)
        return {"session": ident, "gaps": detect_gaps(scoped, ident)}

    @routes.get("/{ident}/plan")
    def plan(ident: SessionId, request: Request):
        return AutonomousResearchPlanner(request_store(request)).plan_next(ident)

    @routes.get("/{ident}/evidence")
    def evidence(ident: SessionId, request: Request):
        return Orchestrator(request_store(request)).evidence(ident)

    @routes.post("/{ident}/evidence", status_code=201)
    def add_evidence(ident: SessionId, body: EvidenceCreate, request: Request):
        return Orchestrator(request_store(request)).add_evidence(ident, body.kind, body.payload)

    @routes.get("/{ident}/report/{format}")
    def report(ident: SessionId, format: Literal["json", "md", "csv"], request: Request):
        from research.session_reporting import export_session_report, session_report
        content, media_type = export_session_report(session_report(request_store(request), ident), format)
        return Response(content, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="taskmint-research-{ident}.{format}"'})

    def request_store(request):
        return store.scoped(request.state.session["id"])

    return routes
