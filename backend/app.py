import asyncio
import json
import logging
import os
from contextlib import ExitStack, asynccontextmanager, nullcontext
from datetime import date
from threading import Event, Lock
from mimetypes import guess_type
from pathlib import Path
import subprocess
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request
from av.error import FFmpegError
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import get_swagger_ui_html, get_swagger_ui_oauth2_redirect_html, get_redoc_html
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr, field_validator
from shutil import which
from importlib.util import find_spec
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import ConfigurationError, DEEPSEEK_MODEL, DEEPSEEK_URL, DIST_ROOT, ROOT, Settings, key
from .contracts import (AnswerEnvelope, Chapters, ErrorEnvelope, KnowledgeSnapshot, LibraryPage,
                        Processing, Readiness, SourceSummary, TranscriptPage, answer_contract, processing)
from .conversations import Conversations, HybridUnavailable, TurnChanged
from .chat_streams import ChatStreams
from . import credential_vault, recommended_models, required_models, setup_mcp, setup_profile, speech_models
from .conversational import converse
from .engine import BusyError, Engine, SourceChangedError
from .evidence import evidence_record
from .media import assert_original
from .original_frames import load_original_frame
from .playback_thumbnail import playback_thumbnail
from .preview import PreviewError, preview_playlist, preview_segment
from .projects import project_row
from .project_discovery import discovery, workspace_discovery
from .project_search import search_project
from .store import unpack_body
from .reasoner import BudgetExhausted, ModelError, RateLimited, TemporaryProviderError
from .audio_index import audio_state, speech_findings
from .readiness import ScopeNotReady, scope_readiness
from .runtime import capabilities, workspace_owner
from .paths import frozen


class Registration(BaseModel):
    path: str = Field(min_length=1, max_length=4096)

    @field_validator("path")
    @classmethod
    def absolute_path(cls, value):
        path = value.strip().strip('"')
        if not Path(path).is_absolute() or "\x00" in path:
            raise ValueError("Provide an absolute path to a local recording.")
        return path


class Question(BaseModel):
    query: str = Field(min_length=1, max_length=600)
    read_only: bool = False
    include_transcripts: bool = True
    investigate_visual: bool = False
    reason_over_text: bool = False
    expected_fingerprint: str | None = Field(default=None, min_length=64, max_length=64)

    @field_validator("query")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Enter a question about the video.")
        return value.strip()


class AudioRequest(BaseModel):
    tracks: list[int] | None = Field(default=None, max_length=32)
    limit_seconds: int | None = Field(default=None, ge=1, le=60)


class SpeechConsent(BaseModel):
    endpoint: str
    model: str
    version: str


class ContextPreview(BaseModel):
    max_windows: int = Field(default=3, ge=1, le=3)


class Consent(BaseModel):
    endpoint: str
    model: str
    version: str
    modalities: list[Literal["frames", "context", "transcripts"]] = Field(min_length=2, max_length=3)

    @field_validator("modalities")
    @classmethod
    def required_modalities(cls, value):
        if not {"frames", "context"}.issubset(value):
            raise ValueError("Cloud analysis requires authorization for frames and derived context.")
        return value


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=1000)
    auto_ingest: bool = True
    automatic_reasoning: bool = True

    @field_validator("name")
    @classmethod
    def name_required(cls, value):
        if not value.strip():
            raise ValueError("Enter a project name.")
        return value.strip()


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=1000)
    auto_ingest: bool | None = None
    automatic_reasoning: bool | None = None

    @field_validator("name")
    @classmethod
    def name_required(cls, value):
        return ProjectCreate.name_required(value) if value is not None else None


class LocalSelection(BaseModel):
    start_ingestion: bool | None = None
    processing: Literal["local", "enhanced"] = "local"


class ProjectImport(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=16)
    start_ingestion: bool | None = None
    processing: Literal["local", "enhanced"] = "local"

    @field_validator("paths")
    @classmethod
    def absolute_paths(cls, paths):
        return [Registration.absolute_path(path) for path in paths]


class Enhancement(BaseModel):
    video_ids: list[str] = Field(default_factory=list, max_length=500)


class ProjectMembership(BaseModel):
    video_id: str


class WorkspaceConsent(BaseModel):
    provider: str
    endpoint: str
    model: str
    version: str
    modalities: list[Literal["frames", "context", "transcripts"]] = Field(min_length=1, max_length=3)

    @field_validator("modalities")
    @classmethod
    def require_context(cls, value):
        if "context" not in value:
            raise ValueError("Workspace sharing requires consent for derived context.")
        return value


class WorkspaceConsentStatus(BaseModel):
    provider: str
    endpoint: str
    model: str
    version: str
    cloud_enabled: bool
    state: Literal["unset", "granted", "blocked"]
    modalities: list[str]
    effective_modalities: list[str]


class LocalImportResult(BaseModel):
    videos: list[SourceSummary]
    errors: list[dict]
    canceled: bool


def select_local_recordings():
    if os.name != "nt":
        raise ConfigurationError("The native picker requires an interactive Windows desktop.")
    try:
        chosen = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-STA", "-ExecutionPolicy", "Bypass",
             "-File", str(ROOT/"scripts/select_recordings.ps1")],
            stdin=subprocess.DEVNULL, capture_output=True, check=True, encoding="utf-8",
            timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
        paths = json.loads(chosen.stdout)
        if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
            raise ValueError
    except subprocess.TimeoutExpired:
        raise ConfigurationError("The recording picker timed out. Open it again to select files.") from None
    except (OSError, ValueError, subprocess.CalledProcessError):
        raise ConfigurationError("Could not open or read the Windows recording picker. Use advanced path import.") from None
    if len(paths) > 16:
        raise ValueError("Select at most 16 recordings per import.")
    return [Registration.absolute_path(path) for path in paths]


class RecordingDate(BaseModel):
    recorded_on: date | None


class ProjectOrder(BaseModel):
    video_ids: list[str]


class ProjectFocus(BaseModel):
    video_id: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class ProjectQuestion(BaseModel):
    query: str = Field(min_length=1, max_length=600)
    scope: Literal["video", "selected", "project"] = "project"
    video_ids: list[str] = Field(default_factory=list, max_length=500)
    include_transcripts: bool = True
    focus: ProjectFocus | None = None


class ConversationName(BaseModel):
    name: str = Field(min_length=1, max_length=100)

    @field_validator("name")
    @classmethod
    def name_required(cls, value):
        return ProjectCreate.name_required(value)


class ConversationCreate(ConversationName):
    scope: Literal["video", "selected", "project"] = "project"
    video_ids: list[str] = Field(default_factory=list, max_length=500)
    include_transcripts: bool = True


class ConversationAnchor(BaseModel):
    turn: int = Field(gt=0)
    index: int = Field(ge=0, lt=8)


class ConversationMessage(BaseModel):
    text: str = Field(min_length=1, max_length=600)
    anchor: ConversationAnchor | None = None
    cloud: bool | None = None
    request_id: str | None = Field(default=None, min_length=8, max_length=100, pattern=r"^[A-Za-z0-9._-]+$")
    longer_budget: bool = False


class StreamingMessage(ConversationMessage):
    request_id: str = Field(min_length=8, max_length=100, pattern=r"^[A-Za-z0-9._-]+$")
    retry_id: str | None = Field(default=None, min_length=8, max_length=100, pattern=r"^[A-Za-z0-9._-]+$")


class ConversationalQuestion(ProjectQuestion):
    cloud: bool | None = None
    read_only: bool = False


class ConversationScope(BaseModel):
    scope: Literal["video", "selected", "project"]
    video_ids: list[str] = Field(default_factory=list, max_length=64)
    include_transcripts: bool = True


class ProviderTest(BaseModel):
    authorize_network: bool = False


class SetupProgress(BaseModel):
    step: int = Field(ge=0, le=5)
    completed: bool = False
    default_mode: Literal["auto", "local"] = "auto"


class ProviderPrices(BaseModel):
    input: float | None = Field(default=None, ge=0, le=10000)
    cached_input: float | None = Field(default=None, ge=0, le=10000)
    output: float | None = Field(default=None, ge=0, le=10000)


class ProviderLimits(BaseModel):
    context_window: int | None = Field(default=None, ge=1024, le=10_000_000)
    max_output_tokens: int | None = Field(default=None, ge=1, le=1_000_000)
    prices_per_million: ProviderPrices | None = None


class SetupProvider(BaseModel):
    source: Literal["managed", "environment", "local"]
    provider: Literal["openai-compatible", "deepseek"] = "openai-compatible"
    endpoint: str | None = Field(default=None, max_length=350)
    model: str | None = Field(default=None, max_length=200)
    api_key: SecretStr | None = Field(default=None, min_length=1, max_length=1000)
    context_window: int | None = Field(default=None, ge=1024, le=10_000_000)
    max_output_tokens: int | None = Field(default=None, ge=1, le=1_000_000)
    prices_per_million: ProviderPrices | None = None
    prices: ProviderPrices | None = None
    limits: ProviderLimits | None = None


class SetupProbe(BaseModel):
    authorize_network: bool = False
    approve_paid_inference: bool = False


class SetupConnect(SetupProvider):
    authorize_sharing: bool = False
    approve_paid_inference: bool = False


class SetupSpeechModel(BaseModel):
    model: Literal["large-v3-turbo", "small", "ggml-large-v3-turbo-q5_0"]
    activate: bool = False


class OfflineModels(BaseModel):
    directory: str = Field(min_length=1, max_length=4096)
    speech_model: Literal["large-v3-turbo", "small", "ggml-large-v3-turbo-q5_0", "none"] = "large-v3-turbo"


class SetupPrivacy(BaseModel):
    cloud: bool
    transcripts: bool = False
    frames: bool = False


class SetupMCP(BaseModel):
    project: str
    sources: list[str] = Field(min_length=1, max_length=64)
    transcripts: bool = False
    frames: bool = False


class AgentScope(BaseModel):
    video_ids: list[str] = Field(min_length=1, max_length=8)
    fingerprints: dict[str, str] = Field(max_length=8)
    transcript_video_ids: list[str] = Field(default_factory=list, max_length=8)
    context: bool = False
    limit: int = Field(default=8, ge=1, le=20)
    focus: ProjectFocus | None = None


def create_app(settings=None):
    @asynccontextmanager
    async def lifespan(app):
        cfg = settings or Settings.environment()
        with workspace_owner(cfg.database):
            from .store import Store

            app.state.environment = cfg
            cfg = setup_profile.startup_settings(cfg, setup_profile.read(Store(cfg.database)))
            engine = Engine(cfg)
            app.state.engine = engine
            try:
                app.state.chat_streams = streams = ChatStreams(engine)
                try:
                    engine.start()
                    yield
                finally:
                    await streams.close()
            finally:
                engine.close()

    app = FastAPI(title="Local Video Index", version="1.0.0", lifespan=lifespan,
                  docs_url=None if frozen() else "/docs", redoc_url=None if frozen() else "/redoc",
                  responses={status: {"model": ErrorEnvelope} for status in (403, 404, 409, 422, 429, 502, 503)})
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    picker = Lock()
    setup_lock = Lock()

    def has_own_origin(request):
        origin = request.headers.get("origin")
        own = f"{request.scope['scheme']}://{request.headers.get('host', '')}"
        return bool(origin and origin.casefold() == own.casefold())

    def require_own_origin(request, *, browser_only=False):
        if (browser_only or request.headers.get("origin")) and not has_own_origin(request):
            raise HTTPException(403, "Use the application origin for this operation.")

    def failure(request, status, code, message, *, details=None, retryable=False, headers=None, legacy=None):
        request_id = request.state.request_id
        return JSONResponse({"detail": message if legacy is None else legacy,
                             "error": dict(code=code, message=message, retryable=retryable,
                                           request_id=request_id, details=details)},
                            status_code=status, headers=headers)

    @app.middleware("http")
    async def local_browser(request, call_next):
        request.state.request_id = uuid4().hex
        origin = request.headers.get("origin")
        cross_site = request.headers.get("sec-fetch-site") == "cross-site"
        # Vite forwards the browser-facing Host, including its port. Direct
        # browser requests from a different origin still require the same-origin proxy.
        allowed = origin is None or has_own_origin(request)
        runtime = getattr(getattr(request.app.state, "engine", None), "providers", None)
        changes_provider = request.method in {"PUT", "POST"} and request.url.path in {
            "/api/system/setup/provider", "/api/system/setup/provider-test", "/api/system/setup/connect",
        }
        with runtime.scope() if runtime and not changes_provider else nullcontext():
            response = (failure(request, 403, "forbidden", "This application is available to local browser origins.")
                        if cross_site or not allowed else await call_next(request))
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def malformed(request, error):
        details = [{name: item[name] for name in ("loc", "msg", "type")} for item in error.errors()]
        return failure(request, 422, "invalid_request", "The API request is invalid.", details=details, legacy=details)

    @app.exception_handler(StarletteHTTPException)
    async def rejected(request, error):
        code = {403: "forbidden", 404: "not_found", 409: "conflict", 422: "invalid_request",
                503: "provider_unavailable"}.get(error.status_code, "request_failed")
        return failure(request, error.status_code, code, str(error.detail), headers=error.headers)

    @app.exception_handler(Exception)
    async def unexpected(request, error):
        logging.getLogger(__name__).error("Backend request %s failed.", request.state.request_id, exc_info=error)
        return failure(request, 500, "internal_error", "The backend could not complete this request.",
                       headers={"X-Request-ID": request.state.request_id})

    @app.exception_handler(KeyError)
    async def unavailable_id(request, error):
        return failure(request, 404, "not_found", "Project, video or evidence was not found.")

    @app.exception_handler(ScopeNotReady)
    async def not_ready(request, error):
        return failure(request, 409, "scope_not_ready", str(error), details=error.status, retryable=error.retryable)

    @app.exception_handler(BusyError)
    @app.exception_handler(TurnChanged)
    async def busy(request, error):
        return failure(request, 409, "conflict", str(error), retryable=True)

    @app.exception_handler(SourceChangedError)
    async def changed_source(request, error):
        return failure(request, 409, "source_changed", str(error))

    @app.exception_handler(HybridUnavailable)
    async def hybrid_unavailable(request, error):
        unverified = error.cause == "unverified_output"
        return failure(request, 502 if unverified else 503, "hybrid_unverified" if unverified else "hybrid_unavailable",
                       str(error), details=error.execution | {"cause": error.cause}, retryable=error.retryable)

    @app.exception_handler(ConfigurationError)
    @app.exception_handler(ModelError)
    async def model_unavailable(request, error):
        if isinstance(error, RateLimited):
            return failure(request, 429, "rate_limited", str(error), retryable=True,
                           headers={"Retry-After": str(max(1, round(error.delay)))})
        if isinstance(error, BudgetExhausted):
            return failure(request, 429, "budget_exhausted", str(error))
        code = "configuration_required" if isinstance(error, ConfigurationError) else "provider_unavailable"
        return failure(request, 503, code, str(error), retryable=isinstance(error, TemporaryProviderError))

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return failure(request, 422, "invalid_request", str(error))

    def engine(request):
        return request.app.state.engine

    def contracted(request, result, ids, *, project=None, conversation=None, default_source=None):
        records = []
        for sid in ids:
            row = engine(request).store.source(sid)
            try:
                assert_original(row)
                row["original_available"] = True
            except (OSError, ValueError):
                row["original_available"] = False
            records.append(row)
        contract = answer_contract(result, records, request_id=request.state.request_id, project_id=project,
                                   conversation_id=conversation, message_id=result.get("turn"),
                                   default_source=default_source)
        return result | {"contract": contract.model_dump()}

    @app.get("/api/system/capabilities")
    def system_capabilities(request: Request):
        return capabilities(engine(request))

    @app.get("/api/system/cloud-consent", response_model=WorkspaceConsentStatus)
    def cloud_consent(request: Request):
        local = engine(request)
        settings = local.settings
        with local.store.connect() as db:
            grant = local.reasoner.workspace_grant(db)
        return dict(provider=settings.provider, endpoint=settings.reasoner_url, model=settings.reasoner_model,
                    version=settings.reasoner_version, cloud_enabled=settings.cloud_enabled,
                    state="unset" if grant is None else "granted" if grant else "blocked",
                    modalities=sorted(grant or ()),
                    effective_modalities=sorted(grant or ()) if settings.cloud_enabled and settings.api_key else [])

    @app.get("/api/system/setup")
    def setup_state(request: Request):
        local = engine(request)
        base = request.app.state.environment
        row = setup_profile.read(local.store)
        profile = setup_profile.profile_metadata(row)
        source = profile.get("source", "environment")
        message = None
        try:
            candidate = setup_profile.model_settings(base, profile)
        except ConfigurationError as error:
            candidate, message = local.settings, str(error)
        with local.store.connect() as db:
            grant = db.execute("""SELECT modalities FROM workspace_cloud_consent WHERE slot=1
                                  AND provider=? AND endpoint=? AND model=? AND version=?""",
                               (candidate.provider, candidate.reasoner_url.rstrip("/"),
                                candidate.reasoner_model, candidate.reasoner_version)).fetchone()
        active = local.settings
        resolved = setup_profile.resolved_profile(profile, candidate)
        return {
            "step": row["step"], "completed": bool(row["completed"]), "default_mode": row["default_mode"],
            "default_cloud": setup_profile.default_cloud(local),
            "secure_storage": credential_vault.supported(),
            "provider": {"source": source, "provider": candidate.provider, "endpoint": candidate.reasoner_url,
                         "model": candidate.reasoner_model, "has_key": bool(candidate.api_key) and not message,
                         "verified": setup_profile.verified(row, candidate) and not message, "problem": message,
                         "restart_required": setup_profile.identity(candidate) != setup_profile.identity(active)
                         or bool(candidate.cloud_enabled) != bool(active.cloud_enabled),
                         "active_provider": active.provider, "active_model": active.reasoner_model,
                         "capabilities": resolved["capabilities"], "limits": resolved["limits"]},
            "privacy": json.loads(grant[0]) if grant else [],
            "presets": [{"provider": "deepseek", "endpoint": DEEPSEEK_URL, "model": DEEPSEEK_MODEL}],
        }

    @app.put("/api/system/setup")
    def save_setup_progress(body: SetupProgress, request: Request):
        require_own_origin(request, browser_only=True)
        setup_profile.change_progress(engine(request).store, body.step, body.completed, body.default_mode)
        return setup_state(request)

    @app.put("/api/system/setup/provider")
    def save_setup_provider(body: SetupProvider, request: Request):
        require_own_origin(request, browser_only=True)
        with setup_lock:
            local = engine(request)
            setup_profile.save_profile(local, body)
            if body.source != "managed":
                setup_profile.apply_profile(local, request.app.state.environment)
        return setup_state(request)

    @app.post("/api/system/setup/connect")
    def connect_setup_provider(body: SetupConnect, request: Request):
        require_own_origin(request, browser_only=True)
        if not body.authorize_sharing:
            raise ConfigurationError("Explicitly authorize sharing transcript excerpts and sampled frames to connect AI.")
        with setup_lock:
            setup_profile.connect_profile(engine(request), request.app.state.environment, body, body.approve_paid_inference)
        return setup_state(request)

    @app.post("/api/system/setup/provider-test")
    def test_setup_provider(body: SetupProbe, request: Request):
        require_own_origin(request, browser_only=True)
        if not body.authorize_network:
            raise ConfigurationError("Explicitly authorize the provider connection check.")
        from .reasoner import Reasoner

        local = engine(request)
        with setup_lock:
            row = setup_profile.read(local.store)
            candidate = setup_profile.model_settings(request.app.state.environment, setup_profile.profile_metadata(row))
            probe = Reasoner(candidate, local.store)
            try:
                result = probe.setup_probe(body.approve_paid_inference)
            finally:
                probe.close()
            if result.get("compatible"):
                setup_profile.mark_verified(local.store, row, candidate)
                if candidate.provider != "deepseek" and isinstance(result.get("capabilities"), dict):
                    setup_profile.store_capabilities(local.store, result["capabilities"])
                setup_profile.apply_profile(local, request.app.state.environment)
        return result

    @app.put("/api/system/setup/privacy")
    def save_setup_privacy(body: SetupPrivacy, request: Request):
        require_own_origin(request, browser_only=True)
        local = engine(request)
        with setup_lock, local.reasoner.authorization_lock:
            row = setup_profile.read(local.store)
            if body.cloud:
                selected = setup_profile.model_settings(request.app.state.environment, setup_profile.profile_metadata(row))
                if not selected.cloud_enabled or not setup_profile.verified(row, selected):
                    raise ConfigurationError("Verify the provider before consenting to cloud disclosure.")
                modalities = ["context"] + (["transcripts"] if body.transcripts else []) + (["frames"] if body.frames else [])
                local.store.set_workspace_cloud_consent(selected, modalities)
            else:
                with local.store.connect() as db:
                    db.execute("UPDATE workspace_cloud_consent SET modalities='[]' WHERE slot=1")
                    if local.settings.cloud:
                        db.execute("""INSERT OR IGNORE INTO workspace_cloud_consent VALUES(1,?,?,?,?, '[]')""",
                                   (local.settings.provider, local.settings.reasoner_url.rstrip("/"),
                                    local.settings.reasoner_model, local.settings.reasoner_version))
        return setup_state(request)

    @app.get("/api/system/setup/diagnostics")
    def setup_diagnostics(request: Request):
        local = engine(request)
        info = capabilities(local)
        with local.store.connect() as db:
            readable = bool(db.execute("SELECT 1 FROM sqlite_schema WHERE name='source'").fetchone())
        return info | {"database_ready": readable, "ffmpeg": bool(which("ffmpeg") and which("ffprobe")),
                       "cpu_threads": os.cpu_count(), "mcp_sdk": find_spec("mcp") is not None}

    @app.get("/api/system/setup/transcription")
    def setup_transcription(request: Request):
        return speech_models.overview(engine(request).settings)

    @app.put("/api/system/setup/transcription")
    def select_transcription(body: SetupSpeechModel, request: Request):
        require_own_origin(request, browser_only=True)
        settings = engine(request).settings
        with setup_lock:
            if speech_models.locate(body.model, settings) is None:
                raise HTTPException(409, speech_models.CATALOG[body.model]["label"]
                                    + " is not installed. Download it before selecting it.")
            speech_models.write_preference(settings, body.model)
        return setup_transcription(request)

    @app.post("/api/system/setup/transcription/download", status_code=202)
    def download_transcription(body: SetupSpeechModel, request: Request):
        require_own_origin(request, browser_only=True)
        settings = engine(request).settings
        with setup_lock:
            speech_models.DOWNLOADS.start(settings, body.model, body.activate)
        return setup_transcription(request)

    @app.get("/api/system/setup/required-models")
    @app.get("/api/system/setup/models")
    def setup_required_models(request: Request):
        return required_models.overview(engine(request).settings)

    @app.post("/api/system/setup/required-models/download", status_code=202)
    @app.post("/api/system/setup/models/download", status_code=202)
    def download_required_models(request: Request):
        require_own_origin(request, browser_only=True)
        settings = engine(request).settings
        with setup_lock:
            required_models.DOWNLOADS.start(settings)
        return setup_required_models(request)

    @app.get("/api/system/setup/recommended-models")
    def setup_recommended_models(request: Request):
        return recommended_models.overview(engine(request).settings)

    @app.post("/api/system/setup/recommended-models/download", status_code=202)
    def download_recommended_models(request: Request):
        require_own_origin(request, browser_only=True)
        settings = engine(request).settings
        with setup_lock:
            recommended_models.start(settings)
        return setup_recommended_models(request)

    @app.post("/api/system/setup/recommended-models/import", status_code=202)
    def import_recommended_models(body: OfflineModels, request: Request):
        require_own_origin(request, browser_only=True)
        directory = Path(body.directory).expanduser()
        if not directory.is_absolute() or directory.anchor.startswith(("\\\\", "//")):
            raise ValueError("Choose an absolute model folder on a local drive.")
        directory = directory.resolve()
        if not directory.is_dir() or directory.anchor.startswith(("\\\\", "//")):
            raise ValueError("The local model folder could not be found.")
        with setup_lock:
            return recommended_models.import_existing(engine(request).settings, directory, body.speech_model)

    @app.get("/api/system/setup/mcp")
    def setup_mcp_state(request: Request):
        port = (request.scope.get("server") or ("127.0.0.1", 4281))[1] or 4281
        return setup_mcp.configuration(engine(request), port)

    @app.put("/api/system/setup/mcp")
    def save_setup_mcp(body: SetupMCP, request: Request):
        require_own_origin(request, browser_only=True)
        setup_mcp.write_grant(engine(request), body.project, list(dict.fromkeys(body.sources)),
                              body.transcripts, body.frames)
        return setup_mcp_state(request)

    @app.delete("/api/system/setup/mcp", status_code=204)
    def remove_setup_mcp(request: Request):
        require_own_origin(request, browser_only=True)
        setup_mcp.grant_path(engine(request)).unlink(missing_ok=True)
        return Response(status_code=204)

    @app.put("/api/system/cloud-consent", response_model=WorkspaceConsentStatus)
    def grant_cloud_consent(body: WorkspaceConsent, request: Request):
        require_own_origin(request)
        local = engine(request)
        settings = local.settings
        if not settings.cloud_enabled or (body.provider, body.endpoint, body.model, body.version) != (
                settings.provider, settings.reasoner_url, settings.reasoner_model, settings.reasoner_version):
            raise ConfigurationError("Enable the configured provider and confirm its current model identity.")
        with local.reasoner.authorization_lock:
            local.store.set_workspace_cloud_consent(settings, body.modalities)
        if settings.auto_index:
            with local.store.connect() as db:
                waiting = [row[0] for row in db.execute(
                    "SELECT source FROM ingestion_job WHERE state IN ('waiting_authorization','running')")]
            for source_id in waiting:
                local.authorization_changed(source_id)
        return cloud_consent(request)

    @app.delete("/api/system/cloud-consent", status_code=204)
    def revoke_cloud_consent(request: Request):
        require_own_origin(request)
        local = engine(request)
        if not local.settings.cloud:
            raise ConfigurationError("Select the configured external provider before changing its workspace consent.")
        with local.reasoner.authorization_lock:
            local.store.set_workspace_cloud_consent(local.settings, [])
        return Response(status_code=204)

    @app.get("/api/system/provider-usage")
    def provider_usage(request: Request):
        from .provider_usage import flash_cost, priced_cost, usage, utc_day
        from .setup_profile import profile_for_store, profile_prices

        local = engine(request)
        day = utc_day()
        with local.store.connect() as db:
            totals = usage(db, day)
            estimate = flash_cost(usage(db, day, "deepseek", "deepseek-flash"))
            provider_totals = usage(db, day, local.settings.provider, local.settings.reasoner_model)
        profile = profile_for_store(local.store, local.settings)
        provider_cost = None
        if local.settings.provider == "openai-compatible":
            provider_cost = priced_cost(provider_totals, profile_prices(profile),
                                        model=local.settings.reasoner_model, provider=local.settings.provider)
        return totals | dict(day_utc=day, request_limit=local.settings.provider_daily_requests,
                             estimated_token_limit=local.settings.provider_daily_tokens,
                             deepseek_flash_cost=estimate, provider_cost=provider_cost,
                             estimated_cost=provider_cost)

    @app.post("/api/system/provider-test")
    def provider_test(request: Request, body: ProviderTest):
        return engine(request).reasoner.test_connection(body.authorize_network)

    @app.get("/api/health")
    def health(request: Request):
        local = engine(request)
        model = local.reasoner.health()
        model["version"] = local.settings.reasoner_version
        if local.settings.provider == "deepseek":
            model["thinking_default"] = "disabled"
            model["thinking_opt_in"] = local.settings.query_thinking
            model["request_timeout_seconds"] = local.settings.timeout
        model["verification"] = local.settings.verification_config
        return {"reasoner": model, "auto_index": local.settings.auto_index, "visual": {
            "decode_backend": local.settings.decode_backend, "clip_device": local.settings.clip_device,
            "clip_batch": local.settings.clip_batch, "onnx_sessions": getattr(local.encoder, "providers", {}),
        }}

    @app.get("/api/sources")
    def sources(request: Request):
        local = engine(request)
        return [local.view(row["id"]) for row in local.store.sources()]

    @app.get("/api/library", response_model=LibraryPage)
    def library(request: Request, q: str = "", limit: int = 50, offset: int = 0):
        limit, offset = min(100, max(1, limit)), max(0, offset)
        if len(q) > 200:
            raise ValueError("Use at most 200 characters for a library filter.")
        local = engine(request)
        with local.store.connect() as db:
            rows = db.execute("""SELECT id,path,display_name,duration,status,audio_status,context_status,
                                       streams,video_stream
                FROM source WHERE instr(lower(COALESCE(display_name,path)),lower(?))>0 OR ?=''
                ORDER BY created DESC,id LIMIT ? OFFSET ?""", (q, q, limit+1, offset)).fetchall()
            ids = [row["id"] for row in rows[:limit]]
            memberships = {}
            if ids:
                marks = ",".join("?" for _ in ids)
                for source_id, project_id in db.execute(
                        f"""SELECT m.source,m.project FROM project_video m JOIN project p ON p.id=m.project
                            WHERE m.source IN ({marks}) ORDER BY p.created,p.id""", ids):
                    memberships.setdefault(source_id, []).append(project_id)
        items = [{k: row[k] for k in row.keys() if k != "path"} | {
            "filename": Path(row["path"]).name, "project_ids": memberships.get(row["id"], []),
            "streams": json.loads(row["streams"]),
        } for row in rows[:limit]]
        return {"items": items, "next_offset": offset+limit if len(rows)>limit else None, "timestamp_unit": "us"}

    @app.get("/api/projects")
    def projects(request: Request):
        return engine(request).projects.list()

    @app.post("/api/projects", status_code=201)
    def create_project(body: ProjectCreate, request: Request):
        return engine(request).projects.create(body.model_dump())

    @app.get("/api/projects/{project_id}")
    def get_project(project_id: str, request: Request):
        local = engine(request)
        return local.projects.detail(project_id) | {
            "videos": [local.view(item["source"]) | {"position": item["position"], "recorded_on": item["recorded_on"]}
                       for item in local.projects.members(project_id)]
        }

    @app.patch("/api/projects/{project_id}")
    def update_project(project_id: str, body: ProjectUpdate, request: Request):
        return engine(request).projects.update(project_id, body.model_dump(exclude_none=True))

    @app.delete("/api/projects/{project_id}", status_code=204)
    def delete_project(project_id: str, request: Request):
        engine(request).projects.delete(project_id)
        return Response(status_code=204)

    def register_paths(local, project_id, paths, start_ingestion, processing="local"):
        enhanced = processing == "enhanced"
        if enhanced:
            status = local.enhancement_status()
            if not status["available"] or not status["authorized"]:
                raise ConfigurationError(status["reason"])
        imported, errors = [], []
        for path in dict.fromkeys(paths):
            try:
                imported.append(local.register(path, project_id=project_id, start_ingestion=start_ingestion,
                                               enhanced=enhanced))
            except SourceChangedError as error:
                errors.append({"path": path, "error": str(error), "code": "source_changed"})
            except (OSError, subprocess.CalledProcessError):
                errors.append({"path": path, "error": "Could not read a video from that local path."})
            except (RuntimeError, ValueError) as error:
                errors.append({"path": path, "error": local._message(error)})
        return {"videos": imported, "errors": errors}

    def choose_import_paths(project_id, request):
        require_own_origin(request, browser_only=True)
        engine(request).projects.detail(project_id)
        if not picker.acquire(blocking=False):
            raise BusyError("The recording picker is already open.")
        try:
            return select_local_recordings()
        finally:
            picker.release()

    @app.post("/api/projects/{project_id}/import", status_code=202)
    def import_videos(project_id: str, body: ProjectImport, request: Request):
        local = engine(request)
        local.projects.detail(project_id)
        return register_paths(local, project_id, body.paths, body.start_ingestion, body.processing)

    @app.post("/api/projects/{project_id}/import/choose")
    def choose_local_recordings(project_id: str, request: Request):
        paths = choose_import_paths(project_id, request)
        return {"paths": paths, "canceled": not paths}

    @app.post("/api/projects/{project_id}/import/local-picker", status_code=202, response_model=LocalImportResult)
    def import_local_picker(project_id: str, body: LocalSelection, request: Request):
        paths = choose_import_paths(project_id, request)
        return register_paths(engine(request), project_id, paths, body.start_ingestion,
                              body.processing) | {"canceled": not paths}

    @app.post("/api/projects/{project_id}/videos", status_code=201)
    def add_project_video(project_id: str, body: ProjectMembership, request: Request):
        return engine(request).projects.add(project_id, body.video_id)

    @app.delete("/api/projects/{project_id}/videos/{video_id}", status_code=204)
    def remove_project_video(project_id: str, video_id: str, request: Request):
        engine(request).projects.remove(project_id, video_id)
        return Response(status_code=204)

    @app.patch("/api/projects/{project_id}/videos/{video_id}")
    def set_recording_date(project_id: str, video_id: str, body: RecordingDate, request: Request):
        return engine(request).projects.set_date(project_id, video_id,
                                                 body.recorded_on.isoformat() if body.recorded_on else None)

    @app.put("/api/projects/{project_id}/order", status_code=204)
    def order_project(project_id: str, body: ProjectOrder, request: Request):
        engine(request).projects.order(project_id, body.video_ids)
        return Response(status_code=204)

    @app.get("/api/system/enhancement")
    def enhancement_status(request: Request):
        return engine(request).enhancement_status()

    @app.post("/api/sources/{source_id}/enhance", status_code=202)
    def enhance_source(source_id: str, request: Request):
        return engine(request).enhance([source_id])[0]

    @app.post("/api/projects/{project_id}/enhance", status_code=202)
    def enhance_project(project_id: str, body: Enhancement, request: Request):
        local = engine(request)
        members = [row["source"] for row in local.projects.members(project_id, body.video_ids or None)]
        eligible = [sid for sid in members if local.view(sid)["intelligence"]["state"] in {"off", "canceled", "failed"}]
        return {"videos": local.enhance(eligible) if eligible else [], "requested": len(eligible)}

    @app.post("/api/projects/{project_id}/videos/{video_id}/resume", status_code=202)
    def resume_project_video(project_id: str, video_id: str, request: Request):
        local = engine(request)
        local.projects.members(project_id, [video_id])
        with local.store.connect() as db:
            rule = project_row(db, project_id)["automatic_reasoning"]
        local.schedule(video_id, reasoning=rule)
        return local.view(video_id)

    @app.post("/api/projects/{project_id}/query", response_model=AnswerEnvelope, response_model_exclude_unset=True)
    async def project_query(project_id: str, body: ProjectQuestion, request: Request):
        query = body.query.strip()
        if not query:
            raise ValueError("Enter a question.")
        ids = list(dict.fromkeys(body.video_ids))
        if (body.scope == "video" and len(ids) != 1 or body.scope == "selected" and not ids
                or body.scope == "project" and ids):
            raise ValueError("Choose one video, a selection of videos, or the entire project.")
        if body.focus and body.scope != "project":
            raise ValueError("A relationship focus requires project scope.")
        cancelled = Event()
        work = asyncio.create_task(asyncio.to_thread(
            search_project, engine(request), project_id, body.scope, ids or None, query,
            body.include_transcripts, cancelled, focus=body.focus.model_dump() if body.focus else None,
        ))
        try:
            while not work.done():
                if await request.is_disconnected():
                    cancelled.set()
                await asyncio.wait({work}, timeout=.15)
            result = work.result()
            return contracted(request, result, [row["source"] for row in engine(request).projects.members(project_id, ids or None)],
                              project=project_id)
        finally:
            cancelled.set()

    @app.get("/api/projects/{project_id}/context")
    def project_context(project_id: str, request: Request, include_transcripts: bool = True):
        return engine(request).project_knowledge.refresh(project_id, include_speech=include_transcripts)

    @app.get("/api/projects/{project_id}/readiness", response_model=Readiness)
    def project_readiness(project_id: str, request: Request, video_id: list[str] | None = Query(default=None)):
        local = engine(request)
        members = local.projects.members(project_id, video_id or None)
        return scope_readiness(local.view(row["source"]) for row in members)

    @app.post("/api/projects/{project_id}/ask", response_model=AnswerEnvelope, response_model_exclude_unset=True)
    async def ask_project(project_id: str, body: ConversationalQuestion, request: Request):
        from .conversations import scope_ids

        ids = scope_ids(body.scope, body.video_ids)
        query = body.query.strip()
        if not query:
            raise ValueError("Enter a question.")
        if body.focus:
            raise ValueError("Use a saved conversation citation to focus a follow-up.")
        cancelled = Event()
        local = engine(request)
        cloud = setup_profile.default_for_scope(local, project_id, ids or None, body.include_transcripts) if body.cloud is None else body.cloud
        work = asyncio.create_task(asyncio.to_thread(local.providers.job(
            converse, local, project_id, ids or None, query, body.include_transcripts,
            cloud, cancelled, persist=not body.read_only, require_ready=True)))
        try:
            while not work.done():
                if await request.is_disconnected():
                    cancelled.set()
                await asyncio.wait({work}, timeout=.15)
            result = work.result()
            return contracted(request, result, [row["source"] for row in local.projects.members(project_id, ids or None)],
                              project=project_id)
        finally:
            cancelled.set()

    @app.get("/api/projects/{project_id}/discovery")
    def project_discovery(project_id: str, request: Request, include_transcripts: bool = True, limit: int = 8):
        return discovery(engine(request), project_id, include_transcripts, min(20, max(1, limit)))

    @app.get("/api/projects/{project_id}/discovery/workspace")
    def discovery_workspace(project_id: str, request: Request, video_id: str | None = None,
                            kind: Literal["moments", "frames", "ideas", "reviewed", "speech"] = "moments",
                            q: str = Query("", max_length=200), limit: int = Query(16, ge=1, le=24)):
        return workspace_discovery(engine(request), project_id, video_id, kind, q.strip(), limit)

    @app.get("/api/projects/{project_id}/queue")
    def project_queue(project_id: str, request: Request, limit: int = 30):
        local = engine(request)
        with local.store.connect() as db:
            project_row(db, project_id)
            rows = db.execute("""SELECT s.id,s.path,s.status,s.audio_status,s.context_status,j.state,j.error,
                                       j.updated,j.retry_at,j.stages
                                 FROM project_video m JOIN source s ON s.id=m.source
                                 LEFT JOIN ingestion_job j ON j.source=s.id
                                 WHERE m.project=? ORDER BY m.position,m.source LIMIT ?""",
                              (project_id, min(100, max(1, limit)))).fetchall()
        return [dict(video_id=row["id"], filename=Path(row["path"]).name, visual_status=row["status"],
                     audio_status=row["audio_status"], context_status=row["context_status"],
                     state=row["state"], error=row["error"], updated=row["updated"], retry_at=row["retry_at"],
                     stages=json.loads(row["stages"] or "{}")) for row in rows]

    @app.get("/api/projects/{project_id}/conversations")
    def list_conversations(project_id: str, request: Request, q: str = Query("", max_length=200)):
        return Conversations(engine(request)).list(project_id, q.strip())

    @app.post("/api/projects/{project_id}/conversations", status_code=201)
    def create_conversation(project_id: str, body: ConversationCreate, request: Request):
        return Conversations(engine(request)).create(project_id, body.name, body.scope, body.video_ids,
                                                     body.include_transcripts)

    @app.put("/api/projects/{project_id}/conversations/{conversation_id}", status_code=201)
    def create_conversation_once(project_id: str, conversation_id: str, body: ConversationCreate, request: Request):
        return Conversations(engine(request)).create(project_id, body.name, body.scope, body.video_ids,
                                                     body.include_transcripts, conversation_id)

    @app.patch("/api/projects/{project_id}/conversations/{conversation_id}")
    def rename_conversation(project_id: str, conversation_id: str, body: ConversationName, request: Request):
        return Conversations(engine(request)).rename(project_id, conversation_id, body.name)

    @app.delete("/api/projects/{project_id}/conversations/{conversation_id}", status_code=204)
    def delete_conversation(project_id: str, conversation_id: str, request: Request):
        Conversations(engine(request)).delete(project_id, conversation_id)
        return Response(status_code=204)

    @app.patch("/api/projects/{project_id}/conversations/{conversation_id}/scope")
    def change_conversation_scope(project_id: str, conversation_id: str, body: ConversationScope, request: Request):
        return Conversations(engine(request)).rescope(project_id, conversation_id, body.scope,
                                                     body.video_ids, body.include_transcripts)

    @app.get("/api/projects/{project_id}/conversations/{conversation_id}")
    def conversation(project_id: str, conversation_id: str, request: Request, before: int | None = None, limit: int = 20):
        local = engine(request)
        result = Conversations(local).history(project_id, conversation_id, before=before, limit=min(40, max(1, limit)))
        return result | {"turns": [contracted(request, turn, turn["scope_source_ids"],
                                               project=project_id, conversation=conversation_id)
                                   for turn in result["turns"]]}

    @app.post("/api/projects/{project_id}/conversations/{conversation_id}/messages", status_code=201,
              response_model=AnswerEnvelope, response_model_exclude_unset=True)
    async def message(project_id: str, conversation_id: str, body: ConversationMessage, request: Request):
        text = body.text.strip()
        if not text:
            raise ValueError("Enter a message.")
        cancelled = Event()
        anchor = body.anchor.model_dump() if body.anchor else None
        local = engine(request)
        sessions = Conversations(local)
        cloud = (setup_profile.default_for_scope(local, project_id, conversation=conversation_id,
                                                 request_id=body.request_id, query=text)
                 if body.cloud is None else body.cloud)
        work = asyncio.create_task(asyncio.to_thread(local.providers.job(sessions.send, project_id, conversation_id, text,
             anchor, cancelled, cloud=cloud, require_ready=True, request_key=body.request_id, strict_cloud=True,
             longer_budget=body.longer_budget)))
        try:
            while not work.done():
                if await request.is_disconnected():
                    cancelled.set()
                await asyncio.wait({work}, timeout=.15)
            result = work.result()
            return contracted(request, result, result["scope_source_ids"], project=project_id, conversation=conversation_id)
        finally:
            cancelled.set()

    @app.post("/api/projects/{project_id}/conversations/{conversation_id}/messages/stream",
              response_class=StreamingResponse, responses={200: {"content": {"text/event-stream": {}}}})
    async def stream_message(project_id: str, conversation_id: str, body: StreamingMessage, request: Request):
        text = body.text.strip()
        if not text:
            raise ValueError("Enter a message.")
        streams = request.app.state.chat_streams
        cloud = (setup_profile.default_for_scope(engine(request), project_id, conversation=conversation_id,
                                                 request_id=body.request_id, query=text)
                 if body.cloud is None else body.cloud)
        question = dict(text=text, anchor=body.anchor.model_dump() if body.anchor else None,
                        cloud=cloud, request_id=body.request_id, longer_budget=bool(body.longer_budget))

        def contract(result):
            return contracted(request, result, result["scope_source_ids"], project=project_id, conversation=conversation_id)

        provider = engine(request).providers.retain()
        run = await asyncio.shield(streams.start(project_id, conversation_id, question, body.retry_id, contract, provider))
        return StreamingResponse(streams.events(run, body.request_id), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})

    @app.post("/api/projects/{project_id}/conversations/{conversation_id}/messages/stream/{request_id}/stop",
              status_code=204)
    async def stop_stream(project_id: str, conversation_id: str, request_id: str, request: Request):
        request.app.state.chat_streams.stop(project_id, conversation_id, request_id)
        return Response(status_code=204)

    @app.delete("/api/projects/{project_id}/conversations/{conversation_id}/messages/stream/{request_id}",
                status_code=204)
    def dismiss_stream(project_id: str, conversation_id: str, request_id: str, request: Request):
        request.app.state.chat_streams.dismiss(project_id, conversation_id, request_id)
        return Response(status_code=204)

    @app.post("/api/projects/{project_id}/agent-view")
    def agent_view(project_id: str, body: AgentScope, request: Request):
        """Loopback projection. The MCP bridge enforces its separate recipient grant."""
        local = engine(request)
        members = [row for row in local.projects.members(project_id) if row["source"] in body.video_ids
                   and row["fingerprint"] == body.fingerprints.get(row["source"])]
        selected = [row["source"] for row in members]
        if not selected:
            return {"videos": []}
        if body.focus:
            duration = next((row["duration"] for row in members if row["source"] == body.focus.video_id), None)
            if duration is None or not body.focus.start < body.focus.end <= duration:
                raise KeyError("The focus is outside the project scope.")
        with local.store.connect() as db:
            project = project_row(db, project_id)
        videos = []
        with ExitStack() as guards:
            for sid in selected:
                guards.enter_context(local.reading(sid))
            for i, row in enumerate(members, 1):
                source = local.view(row["source"])
                if source["fingerprint"] != row["fingerprint"]:
                    raise KeyError("An authorized source revision has changed.")
                coverage = {key: value for key, value in source["coverage"].items()
                            if key != "transcript_segments" or source["id"] in body.transcript_video_ids}
                videos.append(dict(id=source["id"], filename=source["filename"], fingerprint=source["fingerprint"],
                                   coverage=coverage, duration=source["duration"], status=source["status"],
                                   context_status=source["context_status"], position=i))
            result = dict(project=dict(id=project_id, name=project["name"]), videos=videos, timestamp_unit="us")
            if body.context:
                blocked = [dict(source_id=source["id"], blockers=source["readiness"]["conversation"]["blockers"])
                           for source in (local.view(sid) for sid in selected)
                           if not source["readiness"]["conversation"]["ready"]]
                if blocked:
                    return result | {"context": None, "blocked": blocked}
                result["context"] = local.project_knowledge.read_scope(
                    project_id, selected, [sid for sid in body.transcript_video_ids if sid in selected], body.limit,
                    focus=body.focus.model_dump() if body.focus else None)
        return result

    @app.post("/api/sources", status_code=202, response_model=SourceSummary)
    def register(body: Registration, request: Request):
        try:
            return engine(request).register(body.path.strip().strip('"'))
        except (OSError, subprocess.CalledProcessError):
            raise HTTPException(422, "Could not read a video from that local path.")
        except RuntimeError as error:
            if isinstance(error, (BusyError, ConfigurationError)):
                raise
            raise HTTPException(503, str(error))

    @app.get("/api/sources/{source_id}", response_model=SourceSummary)
    def get_source(source_id: str, request: Request):
        return engine(request).view(source_id)

    @app.get("/api/sources/{source_id}/processing", response_model=Processing)
    def source_processing(source_id: str, request: Request):
        return processing(engine(request).view(source_id))

    @app.get("/api/processing")
    def recording_processing(request: Request, source_id: list[str] = Query(min_length=1, max_length=64)):
        local = engine(request)
        snapshots = []
        for sid in dict.fromkeys(source_id):
            try:
                source = local.view(sid)
            except KeyError:
                continue
            stream = next((row for row in source["streams"] if row["index"] == source["video_stream"]), {})
            snapshots.append(processing(source).model_dump() | {
                "width": stream.get("width"), "height": stream.get("height"), "size_bytes": source["size"],
                "thumbnail_id": source["coverage"]["thumbnail_id"],
                "has_audio": any(row.get("codec_type") == "audio" for row in source["streams"]),
                "audio_status": source["audio_status"], "context_status": source["context_status"],
                "semantic_run": source.get("semantic_run"), "fusion_progress": source["readiness"]["fusion_progress"],
            })
        return {"items": snapshots}

    @app.patch("/api/sources/{source_id}")
    def rename_source(source_id: str, body: ConversationName, request: Request):
        local = engine(request)
        local.store.source(source_id)
        local.store.update(source_id, display_name=body.name)
        return local.view(source_id)

    @app.delete("/api/sources/{source_id}", status_code=204)
    def delete_index(source_id: str, request: Request, remove_index: bool = False):
        if not remove_index:
            raise ValueError("Explicitly set remove_index=true to remove the indexed library entry.")
        engine(request).remove_source(source_id)
        return Response(status_code=204)

    @app.get("/api/sources/{source_id}/observations")
    def indexed_observations(source_id: str, request: Request, limit: int = 25, offset: int = 0):
        store = engine(request).store
        source = store.source(source_id)
        limit, offset = min(100, max(1, limit)), max(0, offset)
        rows = store.observations(source_id, limit=limit+1, offset=offset)
        return dict(items=rows[:limit], next_offset=offset+limit if len(rows)>limit else None,
                    context_version=source["context_version"], timestamp_unit="us")

    @app.get("/api/sources/{source_id}/chapters", response_model=Chapters)
    def source_chapters(source_id: str, request: Request):
        store = engine(request).store
        source = store.source(source_id)
        version = source["context_version"]
        visual = store.overview(source_id, version) or {}
        chapters = [chapter | {"id": key(source_id, version, chapter["start"], chapter["end"]),
                               "description": chapter.get("description", "")}
                    for chapter in visual.get("chapters", [])]
        return dict(kind="visual", context_version=version, timestamp_unit="us", items=chapters)

    @app.get("/api/sources/{source_id}/knowledge", response_model=KnowledgeSnapshot)
    def source_knowledge(source_id: str, request: Request):
        store = engine(request).store
        source = store.source(source_id)
        revision = source["context_version"]
        visual = store.overview(source_id, revision)
        fusion = store.multimodal(source_id, revision)
        current = bool(fusion and fusion.get("complete") and fusion.get("overview"))
        return dict(source_id=source_id, context_version=revision, source_revision=source["revision"],
                    timestamp_unit="us", audio_status=source["audio_status"],
                    visual=dict(kind="visual_only", title=visual.get("title"), overview=visual["overview"])
                    if visual and visual.get("overview") else None,
                    multimodal=dict(kind="multimodal", overview=fusion["overview"], uncertainty=fusion.get("uncertainty"))
                    if current else None)

    @app.get("/api/sources/{source_id}/transcript", response_model=TranscriptPage)
    def transcript(source_id: str, request: Request, q: str = "", track: int | None = None,
                   offset: int = 0, limit: int = 50, start_us: int | None = Query(None, ge=0),
                   end_us: int | None = Query(None, gt=0)):
        store = engine(request).store
        source = store.source(source_id)
        if len(q) > 600:
            raise ValueError("Use up to 600 characters for a transcript search.")
        if (start_us is None) != (end_us is None) or (start_us is not None and not start_us < end_us <= source["duration"]):
            raise ValueError("Choose a valid transcript interval on the source timeline.")
        offset, limit = max(0, offset), min(100, max(1, limit))
        with store.connect() as db:
            rows = db.execute("""SELECT id,track,start,end,text,details FROM transcript
                WHERE source=? AND (? IS NULL OR track=?) AND (?='' OR instr(lower(text),lower(?))>0)
                AND (? IS NULL OR (start<? AND end>?))
                ORDER BY start,track,id LIMIT ? OFFSET ?""",
                (source_id, track, track, q, q, start_us, end_us, start_us, limit+1, offset)).fetchall()
        return dict(items=[dict(row) | {"details": json.loads(row["details"] or "{}")} for row in rows[:limit]], timestamp_unit="us",
                    next_offset=offset+limit if len(rows)>limit else None, status=source["audio_status"])

    @app.get("/api/sources/{source_id}/privacy")
    def source_privacy(source_id: str, request: Request):
        local = engine(request)
        source = local.store.source(source_id)
        settings = local.settings
        allowed = {}
        for modality in ("frames", "context", "transcripts"):
            try:
                local.reasoner.authorize(source, {modality})
                allowed[modality] = bool(settings.cloud and settings.cloud_enabled and settings.api_key)
            except ConfigurationError:
                allowed[modality] = False
        return dict(video_id=source_id, provider=settings.provider, model=settings.reasoner_model,
                    version=settings.reasoner_version, cloud=settings.cloud, authorized=allowed)

    @app.get("/api/sources/{source_id}/context")
    def context(source_id: str, request: Request, expected_fingerprint: str | None = None):
        local = engine(request)
        with local.reading(source_id):
            source = local.store.source(source_id)
            if expected_fingerprint and source["fingerprint"] != expected_fingerprint:
                raise KeyError("The authorized source revision has changed.")
            return {"observations": local.store.observations(source_id), "summaries": local.store.summaries(source_id)}

    @app.get("/api/sources/{source_id}/overview")
    def overview(source_id: str, request: Request):
        store = engine(request).store
        source = store.source(source_id)
        return store.overview(source_id, source["context_version"])

    @app.post("/api/sources/{source_id}/overview")
    def refresh_overview(source_id: str, request: Request):
        local = engine(request)
        with local.reading(source_id):
            source = local.store.source(source_id)
            if source["context_status"] != "complete":
                raise ValueError("Complete semantic indexing before generating the overview.")
            return local.ensure_overview(source)

    @app.get("/api/sources/{source_id}/audio")
    def audio(source_id: str, request: Request, q: str = "", offset: int = 0):
        if len(q) > 600:
            raise ValueError("Use up to 600 characters for a transcript search.")
        local = engine(request)
        source = local.store.source(source_id)
        state = audio_state(local.store, source)
        with local.store.connect() as db:
            state["results"] = speech_findings(db, source_id, q) if q.strip() else [
                dict(row) for row in db.execute("""SELECT id,track,start,end,text,details FROM transcript
                    WHERE source=? ORDER BY start,track LIMIT 50 OFFSET ?""", (source_id, max(0, offset)))]
        state["job"] = local.audio_jobs.get(source_id)
        return state

    @app.post("/api/sources/{source_id}/audio", status_code=202)
    def start_audio(source_id: str, body: AudioRequest, request: Request):
        engine(request).start_audio_job(source_id, tracks=body.tracks, limit=body.limit_seconds)
        return {"accepted": True}

    @app.get("/api/sources/{source_id}/multimodal")
    def multimodal(source_id: str, request: Request):
        local = engine(request)
        source = local.store.source(source_id)
        return local.store.multimodal(source_id, source["context_version"])

    @app.post("/api/sources/{source_id}/multimodal", status_code=202)
    def start_multimodal(source_id: str, request: Request):
        engine(request).start_audio_job(source_id, fusion=True)
        return {"accepted": True}

    @app.post("/api/sources/{source_id}/speech-consent", status_code=204)
    @app.delete("/api/sources/{source_id}/speech-consent", status_code=204)
    def speech_consent(source_id: str, request: Request, body: SpeechConsent | None = None):
        require_own_origin(request)
        local = engine(request)
        settings = local.settings
        source = local.store.source(source_id)
        if request.method == "POST" and (not settings.cloud or body is None or
                (body.endpoint, body.model, body.version) !=
                (settings.reasoner_url, settings.reasoner_model, settings.reasoner_version)):
            raise ValueError("Transcript authorization must match the active provider, model and version.")
        local.set_source_consent(source, {"transcripts"}, grant=request.method == "POST")
        if request.method == "POST":
            local.authorization_changed(source_id)
        return Response(status_code=204)

    @app.post("/api/sources/{source_id}/semantic-run", status_code=202)
    def start_semantic_run(source_id: str, request: Request):
        local = engine(request)
        local.start_semantic_run(source_id)
        return local.view(source_id)

    @app.post("/api/sources/{source_id}/context-preview")
    def preview_context(source_id: str, body: ContextPreview, request: Request):
        local = engine(request)
        observations = local.preview_context(source_id, body.max_windows) or []
        return {"observations": observations, "source": local.view(source_id)}

    @app.post("/api/sources/{source_id}/pause-context", status_code=202)
    def pause_context(source_id: str, request: Request):
        local = engine(request)
        local.pause_context(source_id)
        return local.view(source_id)

    @app.post("/api/sources/{source_id}/resume", status_code=202)
    def resume(source_id: str, request: Request):
        local = engine(request)
        local.store.source(source_id)
        local.schedule(source_id)
        return local.view(source_id)

    @app.post("/api/sources/{source_id}/ingestion/pause", status_code=202)
    def pause_ingestion(source_id: str, request: Request):
        local = engine(request)
        local.control_ingestion(source_id, "paused")
        return local.view(source_id)

    @app.post("/api/sources/{source_id}/ingestion/cancel", status_code=202)
    def cancel_ingestion(source_id: str, request: Request):
        local = engine(request)
        local.control_ingestion(source_id, "cancelled")
        return local.view(source_id)

    @app.post("/api/sources/{source_id}/consent", status_code=202)
    def consent(source_id: str, body: Consent, request: Request):
        require_own_origin(request)
        local = engine(request)
        local.consent(source_id, body.modalities, body.endpoint, body.model, body.version)
        return local.view(source_id)

    @app.delete("/api/sources/{source_id}/consent", status_code=204)
    def revoke(source_id: str, request: Request):
        require_own_origin(request)
        local = engine(request)
        local.set_source_consent(local.store.source(source_id), {"frames", "context", "transcripts"}, grant=False)
        return Response(status_code=204)

    @app.post("/api/sources/{source_id}/query", response_model=AnswerEnvelope, response_model_exclude_unset=True)
    async def ask(source_id: str, body: Question, request: Request):
        if body.expected_fingerprint and (not body.read_only or body.investigate_visual or body.reason_over_text):
            raise ValueError("Source-bound searches use the read-only local index.")
        cancelled = Event()
        if body.reason_over_text:
            from .readiness import require_conversation

            require_conversation(engine(request), [source_id])
        work = asyncio.create_task(asyncio.to_thread(
            engine(request).ask, source_id, body.query, persist=not body.read_only,
            transcripts=body.include_transcripts, cancelled=cancelled, investigate_visual=body.investigate_visual,
            reason_over_text=body.reason_over_text, expected_fingerprint=body.expected_fingerprint,
        ))
        try:
            while not work.done():
                if await request.is_disconnected():
                    cancelled.set()
                await asyncio.wait({work}, timeout=0.15)
            return contracted(request, work.result(), [source_id], default_source=source_id)
        except OSError:
            raise HTTPException(409, "The original video is unavailable. Check its local path.")
        finally:
            cancelled.set()

    @app.get("/api/sources/{source_id}/media", response_class=FileResponse)
    @app.head("/api/sources/{source_id}/media", response_class=FileResponse)
    def media(source_id: str, request: Request):
        try:
            path = assert_original(engine(request).store.source(source_id))
        except OSError:
            raise HTTPException(404, "The original video is unavailable.")
        except ValueError as error:
            raise SourceChangedError(str(error)) from None
        media_type = {"webm": "video/webm", "mkv": "video/x-matroska", "mov": "video/quicktime"}.get(
            path.suffix.lower().lstrip("."), guess_type(path.name)[0] or "application/octet-stream"
        )
        return FileResponse(path, media_type=media_type, headers={"Cache-Control": "no-cache"})

    @app.get("/api/sources/{source_id}/preview/playlist.m3u8")
    def source_preview_playlist(source_id: str, request: Request):
        source = engine(request).store.source(source_id)
        try:
            assert_original(source)
        except OSError:
            raise HTTPException(404, "The original video is unavailable.") from None
        except ValueError as error:
            raise SourceChangedError(str(error)) from None
        try:
            playlist = preview_playlist(source)
        except PreviewError as error:
            raise HTTPException(404, str(error)) from None
        return Response(playlist, media_type="application/vnd.apple.mpegurl",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/sources/{source_id}/preview/seg/{index}")
    def source_preview_segment(source_id: str, index: int, request: Request):
        source = engine(request).store.source(source_id)
        try:
            path = assert_original(source)
        except OSError:
            raise HTTPException(404, "The original video is unavailable.") from None
        except ValueError as error:
            raise SourceChangedError(str(error)) from None
        try:
            segment = preview_segment(source, path, index)
        except IndexError:
            raise HTTPException(404, "The preview segment is outside the recording.") from None
        except PreviewError as error:
            raise HTTPException(503, str(error)) from None
        return FileResponse(segment, media_type="video/mp2t",
                            headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/sources/{source_id}/playback-thumbnail")
    def source_thumbnail(source_id: str, request: Request, at: int = Query(ge=0)):
        store = engine(request).store
        source = store.source(source_id)
        if at >= source["duration"]:
            raise HTTPException(404, "The preview is outside the recording.")
        try:
            jpeg = playback_thumbnail(store, source, at)
        except (OSError, ValueError, FFmpegError):
            raise HTTPException(404, "A local preview is unavailable for this timestamp.") from None
        if jpeg is None:
            raise HTTPException(404, "A local preview is unavailable for this timestamp.")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "private, no-cache"})

    @app.get("/api/evidence/{frame_id}")
    def evidence(frame_id: str, request: Request, original: bool = False):
        store = engine(request).store
        with store.connect() as db:
            row = db.execute(
                "SELECT frame.*,image.jpeg FROM frame JOIN image ON image.hash=frame.image WHERE frame.id=?",
                (frame_id,)
            ).fetchone()
        if row is None:
            raise HTTPException(404, "Evidence frame was not found.")
        if original:
            return decoded_evidence(store.source(row["source"]), dict(row))
        return Response(row["jpeg"], media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=31536000, immutable"})

    def decoded_evidence(source, reference):
        try:
            jpeg = load_original_frame(source, reference)
        except (ValueError, OSError) as error:
            raise HTTPException(404, "The exact frame could not be recovered from the registered original.") from error
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})

    @app.get("/api/sources/{source_id}/original-frame/{frame_id}")
    def referenced_frame(source_id: str, frame_id: str, time: int, pts: int, time_base: str, request: Request):
        source = engine(request).store.source(source_id)
        if not 0 <= time < source["duration"] or frame_id != key(source_id, source["fingerprint"], pts, time_base):
            raise HTTPException(404, "Unknown frame reference for this source revision.")
        return decoded_evidence(source, dict(id=frame_id, time=time, pts=pts, time_base=time_base))

    @app.get("/api/sources/{source_id}/evidence/{evidence_id}")
    def source_evidence(source_id: str, evidence_id: str, request: Request, kind: Literal["frame", "transcript"],
                        expected_fingerprint: str | None = None):
        with engine(request).store.connect() as db:
            db.execute("BEGIN")
            source = db.execute("SELECT fingerprint FROM source WHERE id=?", (source_id,)).fetchone()
            if source is None or (expected_fingerprint and source[0] != expected_fingerprint):
                raise KeyError("The authorized source revision has changed.")
            record = evidence_record(db, source_id, evidence_id, kind=kind)
        if record is None:
            raise KeyError("Evidence does not exist in this recording.")
        return record | {"source_id": source_id, "timestamp_unit": "us",
                         "provenance": "sampled_frame" if kind == "frame" else "local_asr"}

    @app.get("/api/sources/{source_id}/events")
    def events(source_id: str, request: Request, expected_fingerprint: str | None = None):
        local = engine(request)
        with local.reading(source_id):
            source = local.store.source(source_id)
            if expected_fingerprint and source["fingerprint"] != expected_fingerprint:
                raise KeyError("The authorized source revision has changed.")
            with local.store.connect() as db:
                rows = db.execute("SELECT * FROM event WHERE source=? ORDER BY start LIMIT 100", (source_id,))
                events = [unpack_body(row) for row in rows]
                return [row for row in events if row["body"].get("verdict") == "supported"]

    if frozen():
        docs_assets = ROOT / "resources" / "api-docs"
        app.mount("/docs-assets", StaticFiles(directory=docs_assets), name="docs-assets")

        @app.get("/docs", include_in_schema=False)
        def desktop_docs():
            return get_swagger_ui_html(openapi_url=app.openapi_url, title="AskYourFootage API",
                                       swagger_js_url="/docs-assets/swagger-ui-bundle.js",
                                       swagger_css_url="/docs-assets/swagger-ui.css",
                                       swagger_favicon_url="/askyourfootage-mark.svg",
                                       oauth2_redirect_url="/docs/oauth2-redirect",
                                       swagger_ui_parameters={"validatorUrl": None})

        @app.get("/docs/oauth2-redirect", include_in_schema=False)
        def desktop_oauth_redirect():
            return get_swagger_ui_oauth2_redirect_html()

        @app.get("/redoc", include_in_schema=False)
        def desktop_redoc():
            response = get_redoc_html(openapi_url=app.openapi_url, title="AskYourFootage API",
                                      redoc_js_url="/docs-assets/redoc.standalone.js",
                                      redoc_favicon_url="/askyourfootage-mark.svg", with_google_fonts=False)
            # Disable the documentation renderer's optional network telemetry.
            return Response(response.body.replace(b"<redoc ", b'<redoc disable-telemetry="true" '), media_type="text/html")

    dist = DIST_ROOT
    if os.getenv("VIDEO_SERVE_FRONTEND", "1") == "1" and (dist / "index.html").is_file():
        @app.get("/projects", include_in_schema=False)
        @app.get("/c/{item}", include_in_schema=False)
        def studio_entry(item: str | None = None):
            return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})

        @app.get("/projects/{project_id}/{screen}", include_in_schema=False)
        @app.get("/projects/{project_id}/{screen}/{item}", include_in_schema=False)
        def studio_project(project_id: str, screen: str, item: str | None = None):
            allowed = {"new", "library", "discover", "overview", "processing", "settings"}
            if (item is None and screen in allowed) or (item and screen in {"recording", "processing", "c"}):
                return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})
            raise HTTPException(404, "Workspace page was not found.")

        app.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")
    return app


app = create_app()
