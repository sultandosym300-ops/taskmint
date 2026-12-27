"""Loopback HTTP boundary and static Studio server."""
import secrets
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from adapters.tabular import Model, read_dataset
from backend.demo import synthetic
from backend.auth import Auth, Credentials, Registration, PasswordChange, SessionInfo, SignedOut
from backend.store import Store
from ml.metrics import METRICS
from workers.supervisor import Supervisor
from worlds.lab import WORLDS, episode, transfer

ROOT = Path(__file__).resolve().parents[1]
API = "/api/v1"
Task = Literal["regression", "classification"]
Identifier = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Name = Annotated[str, Query(min_length=1, max_length=80)]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: Identifier
    dataset: Identifier
    metric: Literal["mae", "rmse", "log_loss", "error_rate"]
    trials: int = Field(default=3, ge=1, le=4)
    epochs: int = Field(default=32, ge=5, le=100)
    seconds: int = Field(default=45, ge=5, le=180)
    tolerance: float = Field(default=.07, ge=0, le=.3, allow_inf_nan=False)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)


class Rename(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80)


class EpisodeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actions: list[Annotated[str, Field(max_length=64)]] = Field(max_length=32)


async def read_body(request, cap):
    if request.headers.get("content-length", "").isdigit() and int(request.headers["content-length"]) > cap:
        raise HTTPException(413, f"Upload limit is {cap} bytes")
    buffer = bytearray()
    async for chunk in request.stream():
        if len(buffer) + len(chunk) > cap:
            raise HTTPException(413, f"Upload limit is {cap} bytes")
        buffer.extend(chunk)
    return bytes(buffer)


def model_meta(model, sample=False):
    return {"task": model.task, "format": model.version, "features": model.features, "synthetic": sample,
            "output": "positive-class probability" if model.task == "classification" else "numeric estimate",
            "parameters": sum(len(layer.bias) * (len(layer.weights) + 1) for layer in model.layers),
            "layers": [len(layer.bias) for layer in model.layers],
            "limitations": "Numeric features, one scalar output and ReLU hidden layers.",
            "interventions": ["fine-tuning", "nonlinear refit", "regularized refit", "group-balanced refit"]}


def dataset_meta(raw, model, sample=False):
    data = read_dataset(raw, model)
    return {**data.profile(), "task": model.task, "schema": model.features, "synthetic": sample,
            "fingerprint": data.fingerprint, "_holdout_keys": data.holdout_keys}


def create_app(db_path=None, serve_frontend=True):
    store = Store(db_path or os.environ.get("TASKMINT_DB", ROOT / "data/taskmint.sqlite3"))

    auth = Auth(store, secure=os.environ.get("TASKMINT_ENV") == "production")

    @asynccontextmanager
    async def lifespan(_app):
        supervisor = Supervisor(store)
        supervisor.start()
        try:
            yield
        finally:
            from backend.worlds10 import shutdown as shutdown_worlds
            shutdown_worlds(store)
            supervisor.close()

    app = FastAPI(title="TaskMint API", version="1.1.0", lifespan=lifespan, openapi_url=f"{API}/schema")
    from backend.benchmarks import router as benchmark_router
    app.include_router(benchmark_router(store))
    from backend.research_api import router as research_router
    app.include_router(research_router(store))
    from backend.repair_studies import router as repair_router
    app.include_router(repair_router(store))
    from backend.autonomy import router as autonomy_router
    app.include_router(autonomy_router(store))
    from backend.worlds10 import router as worlds10_router
    app.include_router(worlds10_router(store))
    from backend.platform10 import router as platform10_router
    app.include_router(platform10_router(store))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=os.environ.get(
        "TASKMINT_ALLOWED_HOSTS", "localhost,127.0.0.1,testserver"
    ).split(","))

    @app.middleware("http")
    async def origin_and_bounds(request, next_handler):
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD", "OPTIONS") and origin:
            try:
                parsed = urlsplit(origin)
                same_origin = parsed.scheme == request.url.scheme and parsed.netloc == request.headers.get("host")
            except ValueError:
                same_origin = False
            if not same_origin:
                dev_origin = os.environ.get("TASKMINT_DEV_ORIGIN")
                if not dev_origin or origin != dev_origin:
                    return JSONResponse({"detail": "Cross-origin write blocked"}, status_code=403)

        if request.method in ("POST", "PATCH") and not request.url.path.startswith((f"{API}/imports/",f"{API}/autonomy/imports/")):
            try:
                cap = 8_000_000 if request.url.path in {f"{API}/platform10/jobs", f"{API}/platform10/plan"} else 16_384
                body = await read_body(request, cap)
            except HTTPException as exc:
                return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
            request._body = body
        path = request.url.path
        private_page = path.rstrip("/") in {"/studio", "/account"}
        public_api = path in {
            f"{API}/health", f"{API}/schema", f"{API}/auth/register",
            f"{API}/auth/login", f"{API}/auth/session",
        } or (request.method == "GET" and path.startswith(f"{API}/samples/"))
        private_api = path.startswith(API + "/") and not public_api
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "Cross-site write blocked"}, status_code=403)
            if path in {f"{API}/auth/login", f"{API}/auth/register"} and not request.headers.get(
                "content-type", ""
            ).startswith("application/json"):
                return JSONResponse({"detail": "Use an application/json request"}, status_code=415)
        session = None
        if private_page or path.startswith(API + "/"):
            session = await run_in_threadpool(auth.session, request)
            request.state.session = session
        if private_page and session is None:
            target = path + ("?" + request.url.query if request.url.query else "")
            return RedirectResponse("/login/?next=" + quote(target, safe=""), status_code=303)
        if private_api and session is None:
            return JSONResponse({"detail": "Sign in to continue."}, status_code=401)
        if private_api and request.method not in ("GET", "HEAD", "OPTIONS"):
            token = request.headers.get("X-CSRF-Token", "")
            if not secrets.compare_digest(token, session["csrf"]):
                return JSONResponse({"detail": "Your session changed. Reload the page and try again."}, status_code=403)
        response = await next_handler(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith(API) or private_page:
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.exception_handler(RequestValidationError)
    async def bad_request(_request, exc):
        return JSONResponse({"detail": [
            {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]}, status_code=422)

    @app.exception_handler(KeyError)
    async def missing(_request, exc):
        return JSONResponse({"detail": exc.args[0]}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(_request, exc):
        if exc.__class__.__module__.startswith("pydantic"):
            details = [error["msg"] for error in exc.errors(include_input=False, include_url=False)]
            return JSONResponse({"detail": "; ".join(details)}, status_code=422)
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.get(f"{API}/health")
    def health():
        return {"status": "ready", "engine": "local-cpu", "api": "v1"}

    @app.get(f"{API}/auth/session", response_model=SessionInfo)
    def current_session(request: Request):
        session = request.state.session
        if session is None:
            return {"user": None, "csrfToken": None, "expiresAt": None}
        return {"user": {key: session[key] for key in ("id", "email", "created")},
                "csrfToken": session["csrf"], "expiresAt": session["expires"]}

    @app.post(f"{API}/auth/register", status_code=201, response_model=SessionInfo)
    def register(body: Registration, response: Response, request: Request):
        return auth.register(body, response, request)

    @app.post(f"{API}/auth/login", response_model=SessionInfo)
    def login(body: Credentials, response: Response, request: Request):
        return auth.login(body, response, request)

    @app.post(f"{API}/auth/logout", response_model=SignedOut)
    def logout(response: Response, request: Request):
        return auth.logout(request.state.session, response)

    @app.post(f"{API}/auth/password", response_model=SessionInfo)
    def password(body: PasswordChange, response: Response, request: Request):
        return auth.change_password(body, request.state.session, response, request)

    def workspace(request):
        return store.scoped(request.state.session["id"])

    @app.get(f"{API}/artifacts")
    def artifacts(request: Request):
        return workspace(request).artifacts()

    @app.patch(f"{API}/artifacts/{{ident}}")
    def rename(ident: Identifier, body: Rename, request: Request):
        return workspace(request).rename(ident, body.name)

    @app.post(f"{API}/imports/model", status_code=201)
    async def import_model(request: Request, name: Name = "Uploaded model"):
        raw = await read_body(request, 250_000)

        def register():
            model = Model.model_validate_json(raw)
            return workspace(request).artifact("model", name, raw, model_meta(model))

        return await run_in_threadpool(register)

    @app.post(f"{API}/imports/dataset", status_code=201)
    async def import_dataset(request: Request, model_id: Identifier, name: Name = "Uploaded dataset"):
        raw = await read_body(request, 8_000_000)

        def register():
            model = Model.model_validate_json(workspace(request).get_artifact(model_id, "model")["payload"])
            return workspace(request).artifact("dataset", name, raw, dataset_meta(raw, model))

        return await run_in_threadpool(register)

    @app.get(f"{API}/samples/{{task}}/{{kind}}")
    def sample(task: Task, kind: Literal["model", "dataset"]):
        raw, csv = synthetic(task)
        ext = "json" if kind == "model" else "csv"
        return Response(raw if kind == "model" else csv, media_type="application/octet-stream",
                        headers={"Content-Disposition": f'attachment; filename="synthetic-{task}.{ext}"'})

    @app.post(f"{API}/samples/{{task}}", status_code=201)
    def register_sample(task: Task, request: Request):
        raw, csv = synthetic(task)
        model = Model.model_validate_json(raw)
        dataset = workspace(request).artifact("dataset", f"Synthetic {task} dataset", csv, dataset_meta(csv, model, True))
        row = workspace(request).artifact("model", f"Synthetic {task} baseline", raw, model_meta(model, True))
        return {"model": row, "dataset": dataset}

    @app.get(f"{API}/runs")
    def runs(request: Request):
        return workspace(request).runs()

    @app.post(f"{API}/runs", status_code=202)
    def launch(settings: Settings, request: Request):
        owned = workspace(request)
        model = owned.get_artifact(settings.model, "model")
        dataset = owned.get_artifact(settings.dataset, "dataset")
        kind = model["metadata"]["task"]
        if settings.metric not in METRICS[kind]:
            raise ValueError("Metric does not match the model task")
        if dataset["metadata"]["task"] != kind or dataset["metadata"]["schema"] != model["metadata"]["features"]:
            raise ValueError("The dataset schema or task does not match this model")
        return owned.create_run(model, dataset, settings.model_dump(exclude={"model", "dataset"}))

    @app.get(f"{API}/runs/{{ident}}")
    def run(ident: Identifier, request: Request, after: Annotated[int, Query(ge=0, le=2**62)] = 0):
        return workspace(request).run(ident, after)

    @app.post(f"{API}/runs/{{ident}}/cancel")
    def cancel(ident: Identifier, request: Request):
        owned = workspace(request)
        owned.run(ident)
        if not owned.transition(ident, "cancelled"):
            raise HTTPException(409, "The run is already finished")
        return owned.run(ident)

    @app.get(f"{API}/runs/{{ident}}/checkpoint")
    def checkpoint(ident: Identifier, request: Request):
        return JSONResponse(workspace(request).candidate(ident), headers={
            "Content-Disposition": f'attachment; filename="taskmint-{ident[:10]}.json"'
        })

    @app.get(f"{API}/runs/{{ident}}/report")
    def report(ident: Identifier, request: Request):
        row = workspace(request).run(ident, after=2**62)
        if row["report"] is None:
            raise KeyError("No proof report for this run")
        return JSONResponse(row["report"], headers={
            "Content-Disposition": f'attachment; filename="taskmint-report-{ident[:10]}.json"'
        })

    @app.get(f"{API}/memory")
    def memory(request: Request):
        return workspace(request).memory()

    @app.get(f"{API}/worlds")
    def worlds():
        return WORLDS

    @app.post(f"{API}/worlds/{{world}}")
    def play(world: Literal["shop", "dispatch"], request: EpisodeRequest):
        return episode(world, request.actions)

    @app.get(f"{API}/transfer")
    def compare():
        return transfer()

    from backend.final_tools import register_final_tools
    register_final_tools(app, workspace)

    build = ROOT / "frontend/out"
    if serve_frontend and build.is_dir():
        app.mount("/", StaticFiles(directory=build, html=True), name="frontend")
    return app


app = create_app()
