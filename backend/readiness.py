"""Contract for whole-scope conversational access, independent of partial search."""
from .config import US
from .speech_models import configured
from .conversations import TurnChanged


class ScopeNotReady(TurnChanged):
    def __init__(self, status):
        self.status = status
        # A knowledge-only blocker clears after the background projection commits.
        # Other stages may require media repair, processing, or authorization.
        self.retryable = all(blocker["stage"] == "knowledge" for blocker in status["blockers"])
        super().__init__(status["blockers"][0]["reason"])


def conversation_readiness(engine, source, job, overview, fusion, knowledge_ready):
    cloud = (engine.settings.cloud and engine.settings.cloud_enabled
             and engine.settings.ingest_reasoning and (job or {}).get("reasoning") != 0)
    cloud = cloud and not engine.ingestion.authorize(source, {"frames", "context"})
    blockers = []
    coverage = source["coverage"]
    speech = coverage["transcript_segments"]
    audio_applicable = bool(speech or configured(engine.settings) and
                            any(stream.get("codec_type") == "audio" for stream in source["streams"]))
    stages = (job or {}).get("stages", {})

    def require(stage, ready, fallback, error=None):
        if not ready:
            blockers.append(dict(source_id=source["id"], stage=stage,
                                 reason=error or stages.get(stage, {}).get("reason") or fallback))

    require("media", source.get("original_available", True), "The registered original is unavailable or changed.")
    require("visual", source["status"] == "complete" and source["search_ready"]
            and coverage["indexed_us"] >= source["duration"],
            "Visual indexing is incomplete.", source.get("visual_error"))
    require("speech", not audio_applicable or source["audio_status"] in {"complete", "silent"},
            "Local transcription is incomplete.", source.get("audio_error"))
    if cloud:
        from .context import observation_total

        total = observation_total(source["duration"], US * engine.settings.observation_seconds)
        require("semantic", source["context_status"] == "complete" and coverage["observation_count"] == total
                and coverage["observed_us"] >= source["duration"] - US,
                "Semantic observations are incomplete.", source.get("context_error"))
        require("overview", bool((overview or {}).get("overview")), "The final visual overview is pending.")
        if speech and not engine.ingestion.authorize(source, {"context", "transcripts"}):
            saved = fusion or {}
            episodes = len(saved.get("episodes", []))
            require("fusion", bool(saved.get("complete") and saved.get("overview")
                                   and episodes and episodes == saved.get("total", episodes)
                                   and not saved.get("pending") and not saved.get("failures")),
                    "The final multimodal overview is pending.")
    if not blockers:
        require("knowledge", knowledge_ready, "Preparing searchable knowledge for chat.")
    return dict(ready=not blockers, mode="cloud" if cloud else "local", blockers=blockers)


def scope_readiness(sources):
    statuses = [source["readiness"]["conversation"] for source in sources]
    modes = {status["mode"] for status in statuses}
    blockers = [blocker for status in statuses for blocker in status["blockers"]]
    if not statuses:
        blockers.append(dict(stage="scope", reason="Select at least one recording to start a conversation."))
    return dict(ready=not blockers, mode="mixed" if len(modes) > 1 else next(iter(modes), "local"), blockers=blockers)


def require_conversation(engine, ids):
    status = scope_readiness(engine.view(sid) for sid in ids)
    if not status["ready"]:
        raise ScopeNotReady(status)
