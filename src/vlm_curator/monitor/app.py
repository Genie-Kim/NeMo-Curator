"""Single-process ASGI monitor. All filesystem and checkpoint reads run off the event loop."""

import base64
import hmac
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from ..recipes.versions import named_path
from ..workflow.registry import catalog as node_catalog
from . import queries, recipes, trials
from .catalog import Catalog
from .controller import MAX_WORKERS, ConflictError, Controller
from .editor import Editor

STATIC = Path(__file__).with_name("static")
DATASET = "/api/datasets/{dataset}"
RUN = DATASET + "/runs/{run}"
MAX_CONTROL_BYTES = 8 * 1024
MAX_EDITOR_BYTES = 512 * 1024


class Stop(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, max_length=80)


class Start(Stop):
    resume: bool = False
    limit: int | None = Field(default=None, ge=1)
    workers: int | None = Field(default=None, ge=1, le=MAX_WORKERS)
    version: str | None = None
    profile: str | None = None


def failure(error, status):
    return JSONResponse({"error": error}, status_code=status)


def error_response(request: Request, exc: Exception):
    if isinstance(exc, ConflictError):
        return failure(str(exc), 409)
    if isinstance(exc, FileNotFoundError):
        return failure("데이터셋, 실행 기록 또는 파일을 찾지 못했습니다.", 404)
    if isinstance(exc, sqlite3.Error):
        return failure("체크포인트를 읽을 수 없습니다. 잠시 후 다시 시도하세요.", 503)
    if isinstance(exc, ValidationError):
        return failure("입력 항목 또는 데이터셋 설정을 확인하세요.", 400)
    if isinstance(exc, PermissionError):
        return failure("데이터셋 디렉터리 권한을 확인하세요.", 403)
    return failure("이름, 경로 또는 설정을 확인하세요.", 400)


def number(request, name, default, minimum=0, maximum=2**63 - 1):
    value = int(request.query_params.get(name, default))
    if not minimum <= value <= maximum:
        raise ValueError
    return value


async def bounded_body(request: Request, limit: int) -> bytearray | None:
    """Check the actual stream size before copying a chunk into the request buffer."""
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            return None
        body.extend(chunk)
    return body


def create_app(root: Path, *, token: str = "", read_only: bool = False):
    if not root.is_dir():
        raise FileNotFoundError(root)
    controller = Controller(root)
    catalog = Catalog(controller)
    editor = Editor()

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await run_in_threadpool(editor.shutdown)
            await run_in_threadpool(controller.shutdown)

    def overview(request):
        return JSONResponse(
            {
                "datasets": catalog.overview(),
                "read_only": read_only,
                "demo": (catalog.root / ".demo-port").is_file(),
            }
        )

    def detail(request):
        return JSONResponse(
            catalog.describe(
                request.path_params["dataset"], detail=True, run=request.query_params.get("run")
            )
        )

    def read_run(request):
        params = request.path_params
        if params.get("job", 0) > 2**63 - 1:
            raise FileNotFoundError
        ds = catalog.dataset(params["dataset"])
        path = catalog.run_path(params["dataset"], params["run"])
        q = request.query_params
        if "export" in params:
            kind = params["export"]
            if kind not in ("sft", "pretrain"):
                raise FileNotFoundError
            if kind not in catalog.run(ds, params["run"])["exports"]:
                raise FileNotFoundError
            return FileResponse(
                named_path(path, kind + ".jsonl"),
                media_type="application/x-ndjson",
                filename=f"{ds.root.name}-{path.name}-{kind}.jsonl",
            )
        if "index" in params:
            data, mime = queries.image_data(path, ds.data, params["job"], params["index"])
            return Response(data, media_type=mime)
        if "job" in params:
            return JSONResponse(queries.job_detail(path, params["job"]))
        limit = number(request, "limit", 25, 1, 100)
        if request.url.path.endswith("/throughput"):
            return JSONResponse(queries.throughput(path, number(request, "window", 0)))
        if request.url.path.endswith("/events"):
            return JSONResponse(
                queries.events(
                    path,
                    number(request, "before", 0),
                    limit,
                    number(request, "job", 0),
                    q.get("stage", ""),
                )
            )
        return JSONResponse(
            queries.jobs(
                path,
                q.get("status", ""),
                q.get("kind", ""),
                q.get("q", "").strip(),
                number(request, "offset", 0),
                limit,
            )
        )

    def read_recipe(request):
        ds = catalog.dataset(request.path_params["dataset"])
        return JSONResponse(recipes.describe(ds, request.query_params.get("version")))

    def choices(request):
        ds = catalog.dataset(request.path_params["dataset"])
        q = request.query_params
        return JSONResponse(
            trials.choices(
                ds,
                q.get("run"),
                q.get("q", "").strip(),
                q.get("kind", ""),
                number(request, "offset", 0),
                number(request, "limit", 25, 1, 100),
                version=q.get("version"),
            )
        )

    def preview_image(request):
        params = request.path_params
        if params["job"] > trials.MAX_PREVIEW_ID:
            raise FileNotFoundError
        ds = catalog.dataset(params["dataset"])
        data, mime = trials.test_image(
            ds, request.query_params.get("run"), params["job"], params["index"]
        )
        return Response(data, media_type=mime)

    def trial_status(request):
        params = request.path_params
        ds = catalog.dataset(params["dataset"])
        return JSONResponse(editor.status(ds, params.get("token"), stop=request.method == "POST"))

    def debug_status(request):
        params = request.path_params
        ds = catalog.dataset(params["dataset"])
        return JSONResponse(
            editor.status(ds, params["token"], stop=request.method == "POST", debug=True)
        )

    async def edit(request):
        body = await bounded_body(request, MAX_EDITOR_BYTES)
        if body is None:
            return failure("프롬프트와 설정은 512 KiB 이내로 작성하세요.", 413)
        action = request.url.path.rsplit("/", 1)[-1]
        ds = await run_in_threadpool(catalog.dataset, request.path_params["dataset"])
        result = await run_in_threadpool(editor.mutate, ds, action, body)
        return JSONResponse(result, status_code=202 if action in {"trials", "debug"} else 200)

    async def control(request):
        start = request.url.path.endswith("/start")
        body = await bounded_body(request, MAX_CONTROL_BYTES)
        if body is None:
            return failure("요청이 너무 큽니다.", 413)
        options = (Start if start else Stop).model_validate_json(body)
        action = controller.start if start else controller.stop
        result = await run_in_threadpool(
            action, request.path_params["dataset"], **options.model_dump()
        )
        return JSONResponse(result, status_code=202)

    def index(request):
        if not (STATIC / "index.html").is_file():
            return PlainTextResponse("Build web/ first: npm ci && npm run build", status_code=503)
        return FileResponse(STATIC / "index.html")

    routes = [
        Route("/healthz", lambda request: PlainTextResponse("ok")),
        Route("/api/overview", overview),
        Route("/api/registry", lambda request: JSONResponse(node_catalog())),
        Route(DATASET, detail),
        Route(DATASET + "/start", control, methods=["POST"]),
        Route(DATASET + "/stop", control, methods=["POST"]),
        Route(DATASET + "/recipe", read_recipe),
        Route(DATASET + "/choices", choices),
        Route(DATASET + "/choices/{job:int}/images/{index:int}", preview_image),
        Route(DATASET + "/trials", trial_status),
        Route(DATASET + "/trials/{token}", trial_status),
        Route(DATASET + "/trials/{token}/stop", trial_status, methods=["POST"]),
        Route(DATASET + "/debug/{token}", debug_status),
        Route(DATASET + "/debug/{token}/stop", debug_status, methods=["POST"]),
        *(
            Route(DATASET + suffix, edit, methods=["POST"])
            for suffix in (
                "/versions",
                "/activate",
                "/trials",
                "/debug",
                "/debug/inspect",
                "/debug/pin",
            )
        ),
        *(
            Route(RUN + suffix, read_run)
            for suffix in (
                "/jobs",
                "/events",
                "/throughput",
                "/jobs/{job:int}",
                "/jobs/{job:int}/images/{index:int}",
                "/export/{export}",
            )
        ),
        Route("/", index),
        Route(
            "/pretendard-license.txt",
            lambda request: FileResponse(STATIC / "pretendard-license.txt"),
        ),
        Mount("/assets", app=StaticFiles(directory=STATIC / "assets", check_dir=False)),
    ]
    app = Starlette(
        routes=routes,
        lifespan=lifespan,
        exception_handlers={key: error_response for key in (OSError, ValueError, sqlite3.Error)},
    )
    app.state.controller = controller
    expected = b"Basic " + base64.b64encode(("curator:" + token).encode())

    async def protect(request: Request, call_next):
        if request.url.path != "/healthz":
            if token:
                if not hmac.compare_digest(
                    request.headers.get("authorization", "").encode(), expected
                ):
                    return PlainTextResponse(
                        "Authentication required",
                        status_code=401,
                        headers={"WWW-Authenticate": 'Basic realm="VLM Curator", charset="UTF-8"'},
                    )
            elif request.url.hostname not in {"localhost", "127.0.0.1", "::1"}:
                return failure("원격 접속에는 VLM_MONITOR_TOKEN 설정이 필요합니다.", 403)
            if request.headers.get("sec-fetch-site") == "cross-site":
                return failure("외부 사이트 요청은 허용되지 않습니다.", 403)
            if request.method not in {"GET", "HEAD"}:
                if read_only or request.headers.get("x-curator") != "1":
                    return failure("이 작업을 실행할 권한이 없습니다.", 403)
                origin = request.headers.get("origin")
                if origin and urlsplit(origin).netloc != request.headers.get("host"):
                    return failure("요청 출처를 확인하세요.", 403)
        response = await call_next(request)
        response.headers["Cache-Control"] = (
            "private, max-age=86400" if request.url.path.startswith("/assets/") else "no-store"
        )
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        )
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    app.add_middleware(BaseHTTPMiddleware, dispatch=protect)
    return app
