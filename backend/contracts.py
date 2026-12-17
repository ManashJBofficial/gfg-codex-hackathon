"""Additive release contracts shared by the HTTP API and local consumers."""
from typing import Literal
from time import time
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

Outcome = Literal["answered", "partial", "insufficient_evidence", "clarification_required",
                  "temporarily_unavailable", "scope_not_ready", "failed"]
JobState = Literal["queued", "processing", "retry_scheduled", "pausing", "paused", "blocked",
                   "failed", "canceling", "canceled", "ready"]


class ErrorInfo(BaseModel):
    code: str
    message: str
    retryable: bool
    request_id: str
    details: list[dict] | dict | None = None


class ErrorEnvelope(BaseModel):
    error: ErrorInfo
    detail: str | list[dict]


class Blocker(BaseModel):
    source_id: str | None = None
    stage: str
    reason: str


class Readiness(BaseModel):
    ready: bool
    mode: Literal["local", "cloud", "mixed"]
    blockers: list[Blocker]


class Processing(BaseModel):
    job_id: str | None = None
    source_id: str
    timestamp_unit: Literal["us"] = "us"
    state: JobState
    readiness: Readiness
    stages: dict[str, dict]
    coverage: dict
    retry_count: int = 0
    next_retry_epoch_s: float | None = None
    updated_epoch_s: float | None = None
    error: str | None = None
    active_stages: list[str] = Field(default_factory=list)
    capabilities: dict[str, bool] = Field(default_factory=dict)
    active_seconds: float | None = None
    elapsed_wall_seconds: float | None = None
    intelligence: dict = Field(default_factory=dict)


class PlaybackInterval(BaseModel):
    source_id: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    role: Literal["support", "context", "candidate", "verified_event", "inferred_relationship", "suggested_cut"]
    evidence_ids: list[str] = Field(default_factory=list)
    playback_available: bool


class ResultMetadata(BaseModel):
    version: Literal["1"] = "1"
    timestamp_unit: Literal["us"] = "us"
    request_id: str
    project_id: str | None = None
    conversation_id: str | None = None
    message_id: int | None = None
    source_ids: list[str]
    outcome: Outcome
    origin: str
    retryable: bool = False
    limitations: list[str] = Field(default_factory=list)
    evidence: list[PlaybackInterval] = Field(default_factory=list)
    suggested_cuts: list[PlaybackInterval] = Field(default_factory=list)


class AnswerEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")
    contract: ResultMetadata
    answer: str | None = None
    assistant: dict | None = None
    findings: list[dict] = Field(default_factory=list)


class SourceSummary(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    filename: str
    display_name: str | None = None
    duration: int
    status: str
    audio_status: str
    context_status: str


class LibraryPage(BaseModel):
    items: list[SourceSummary]
    next_offset: int | None
    timestamp_unit: Literal["us"] = "us"


class TranscriptSegment(BaseModel):
    id: str
    track: int
    start: int
    end: int
    text: str
    details: dict


class TranscriptPage(BaseModel):
    items: list[TranscriptSegment]
    next_offset: int | None
    status: str
    timestamp_unit: Literal["us"] = "us"


class Chapter(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    start: int
    end: int
    title: str
    description: str


class Chapters(BaseModel):
    kind: Literal["visual"]
    context_version: str | None
    timestamp_unit: Literal["us"] = "us"
    items: list[Chapter]


class OverviewEntry(BaseModel):
    kind: Literal["visual_only", "multimodal"]
    title: str | None = None
    overview: str
    uncertainty: str | None = None


class KnowledgeSnapshot(BaseModel):
    source_id: str
    context_version: str | None
    source_revision: int
    timestamp_unit: Literal["us"] = "us"
    audio_status: str
    visual: OverviewEntry | None
    multimodal: OverviewEntry | None


STATE = {
    "queued": "queued", "running": "processing", "rate_limited": "retry_scheduled",
    "retry_pending": "retry_scheduled", "pausing": "pausing", "paused": "paused",
    "waiting_authorization": "blocked", "partial": "blocked", "error": "failed",
    "canceling": "canceling", "cancelled": "canceled", "complete": "ready", "local_only": "ready",
}


def processing(source):
    job = source.get("ingestion") or {}
    readiness = source["readiness"]["conversation"]
    status = STATE.get(job.get("state"), "ready" if readiness["ready"] else "blocked")
    if status == "ready" and not readiness["ready"]:
        status = "blocked"
    stages = job.get("stages", {})
    available = source["readiness"]
    started = job.get("started_at")
    now = time()
    active_since = job.get("active_since")
    wall_end = now if status in {"queued", "processing", "pausing", "canceling", "retry_scheduled"} else job.get("updated")
    return Processing(job_id=job.get("source"), source_id=source["id"], state=status,
                      readiness=readiness, stages=stages, coverage=source["coverage"],
                      active_stages=[name for name, stage in stages.items() if stage.get("state") == "running"],
                      capabilities={name: bool(available.get(name)) for name in
                                    ("playback", "visual_search", "speech_search", "semantic_context", "discovery")}
                      | {"transcript_browsing": bool(available.get("speech_search")
                                                     or source.get("audio_status") in {"complete", "silent"})},
                      active_seconds=(round(job["active_seconds"] + (max(0, now-active_since) if active_since else 0), 3)
                                      if started else None),
                      elapsed_wall_seconds=round(max(0, wall_end-started), 3) if started and wall_end else None,
                      retry_count=job.get("retries", 0), next_retry_epoch_s=job.get("retry_at"),
                      updated_epoch_s=job.get("updated"), error=job.get("error"),
                      intelligence=source.get("intelligence") or {})


def answer_contract(answer, records, *, request_id=None, project_id=None, conversation_id=None,
                    message_id=None, default_source=None):
    """Publish only in-scope, source-clock intervals already grounded by the answer path."""
    payload = answer.get("assistant", answer)
    source_map = {row["id"]: row for row in records}
    rows = ((payload.get("findings") or []) + (payload.get("clips") or [])
            + (payload.get("citations") or []))
    evidence, cuts, seen = [], [], set()

    def interval(row, role):
        sid = row.get("video_id", default_source)
        source = source_map.get(sid)
        start, end = row.get("start"), row.get("end")
        if not source or type(start) is not int or type(end) is not int or not 0 <= start <= end <= source["duration"]:
            return
        ids = [ref["id"] for ref in row.get("evidence", []) if isinstance(ref, dict) and ref.get("id")]
        if row.get("kind") in {"transcript", "speech"} and row.get("id") and not ids:
            ids = [row["id"]]
        if role == "suggested_cut" and not ids:
            return
        ident = (sid, start, end, role, tuple(ids))
        if ident not in seen:
            seen.add(ident)
            (cuts if role == "suggested_cut" else evidence).append(
                PlaybackInterval(source_id=sid, start=start, end=end, role=role, evidence_ids=ids,
                                 playback_available=source.get("original_available", True)))

    for row in rows:
        for citation in row.get("citations") or [row]:
            kind = citation.get("kind", "")
            role = ("verified_event" if kind == "verified_event" else "inferred_relationship" if kind == "relationship"
                    else "candidate" if "candidate" in kind or citation.get("editorial")
                    or citation.get("occurrence_verified") is False
                    else "context" if kind in {"overview", "chapter", "episode"} else "support")
            interval(citation, role)
        if row.get("recommended_clip"):
            interval(row["recommended_clip"], "suggested_cut")
    for cut in payload.get("recommendations", []):
        interval(cut, "suggested_cut")
    failures = payload.get("failures", [])
    temporary = any(item.get("reason") in {"deadline", "rate_limit", "provider_timeout", "provider_transport",
                                           "http_402", "http_408", "http_500", "http_502", "http_503", "http_504"} for item in failures)
    mode = payload.get("mode") or payload.get("cache_mode", "indexed")
    outcome = payload.get("outcome") or (
        "clarification_required" if mode == "clarify" else
        "partial" if payload.get("stale") and payload.get("answer") else
        "answered" if evidence else "temporarily_unavailable" if temporary else "insufficient_evidence")
    limits = [msg for msg in (payload.get("notice"), payload.get("uncertainty")) if isinstance(msg, str) and msg]
    return ResultMetadata(request_id=request_id or uuid4().hex, project_id=project_id,
                          conversation_id=conversation_id, message_id=message_id,
                          source_ids=list(source_map), outcome=outcome, origin=mode, retryable=temporary,
                          limitations=limits, evidence=evidence, suggested_cuts=cuts)
