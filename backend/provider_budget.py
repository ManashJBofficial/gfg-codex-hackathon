from math import ceil
from statistics import median

from . import setup_profile

DEFAULT_TOKENS_PER_BYTE = 0.34
DEFAULT_SAFETY_TOKENS = 1024
DEFAULT_P95_SECONDS = {
    "heavy_synthesis": 12.0,
    "comparison_progression": 8.0,
    "broad_overview": 10.0,
    "broad_progression": 10.0,
}
HARD_CAP_SECONDS = 60.0


def ledger_p95_seconds(store, provider, model):
    if store is None or not provider or not model:
        return None
    try:
        with store.connect() as db:
            rows = [row["latency_ms"] for row in db.execute(
                """SELECT latency_ms FROM provider_request
                   WHERE provider=? AND model=? AND latency_ms IS NOT NULL AND latency_ms >= 0
                   ORDER BY id DESC LIMIT 100""", (provider, model))]
    except Exception:
        return None
    if not rows:
        return None
    values = sorted(float(row) / 1000.0 for row in rows)
    index = min(len(values) - 1, max(0, ceil(0.95 * len(values)) - 1))
    return values[index]


def tokens_per_byte(store, provider, model):
    if store is None or not provider or not model:
        return {"ratio": DEFAULT_TOKENS_PER_BYTE, "samples": 0, "calibrated": False,
                "default": DEFAULT_TOKENS_PER_BYTE}
    try:
        with store.connect() as db:
            rows = [row for row in db.execute(
                """SELECT input_tokens,request_bytes FROM provider_request
                   WHERE provider=? AND model=? AND frames=0 AND input_tokens IS NOT NULL
                     AND input_tokens>0 AND request_bytes IS NOT NULL AND request_bytes>0
                   ORDER BY id DESC LIMIT 50""", (provider, model))]
    except Exception:
        rows = []
    ratios = [row["input_tokens"] / row["request_bytes"] for row in rows]
    if not ratios:
        return {"ratio": DEFAULT_TOKENS_PER_BYTE, "samples": 0, "calibrated": False,
                "default": DEFAULT_TOKENS_PER_BYTE}
    ratio = min(3.0, max(0.02, float(median(ratios))))
    return {"ratio": ratio, "samples": len(ratios), "calibrated": True,
            "default": DEFAULT_TOKENS_PER_BYTE}


def context_budget(store, settings, profile=None):
    profile = profile or setup_profile.profile_for_store(store, settings)
    limits = profile.get("limits") or {}
    byte_cap = settings.conversation_context_bytes
    ratio = tokens_per_byte(store, settings.provider, settings.reasoner_model)
    context_window = limits.get("context_window")
    max_output = limits.get("max_output_tokens")
    safety = min(DEFAULT_SAFETY_TOKENS, max(128, int((context_window or 0) * 0.1))) if context_window else 0
    if context_window and max_output:
        token_budget = max(256, context_window - max_output - safety)
        calibrated_bytes = max(2048, int(token_budget / ratio["ratio"]))
        effective = min(byte_cap, calibrated_bytes)
    else:
        token_budget = None
        calibrated_bytes = None
        effective = byte_cap
    estimated_tokens = ceil(effective * ratio["ratio"])
    return {
        "byte_cap": byte_cap,
        "effective_bytes": effective,
        "token_budget": token_budget,
        "calibrated_byte_limit": calibrated_bytes,
        "tokens_per_byte": ratio["ratio"],
        "ratio_samples": ratio["samples"],
        "ratio_calibrated": ratio["calibrated"],
        "default_tokens_per_byte": ratio["default"],
        "estimated_tokens": estimated_tokens,
        "context_window": context_window,
        "max_output_tokens": max_output,
        "safety_tokens": safety,
        "limited_by": "token_budget" if effective < byte_cap else "byte_cap",
    }


def effective_context_bytes(store, settings, profile=None):
    return context_budget(store, settings, profile)["effective_bytes"]


def stage_budgets(store, settings, route, total_seconds, *, planning_used=True):
    measured = ledger_p95_seconds(store, settings.provider, settings.reasoner_model)
    default = DEFAULT_P95_SECONDS.get(route, 4.0)
    base = measured if measured is not None else default
    total = min(HARD_CAP_SECONDS, max(3.0, float(total_seconds)))
    if route in {"heavy_synthesis", "comparison_progression"}:
        planning_share, review_share = 0.10, 0.24
    elif route in {"broad_overview", "broad_progression"}:
        planning_share, review_share = 0.12, 0.20
    else:
        planning_share, review_share = 0.15, 0.30
    planned = min(min(6.0, max(1.5, base * 0.25, total * planning_share)), total * 0.25)
    planning = planned if planning_used else 0.0
    review = min(8.0, max(2.0, base * 0.5, total * review_share))
    review = min(review, total * 0.35)
    synthesis = max(total * 0.4, total - planning - review)
    if planning + review + synthesis > total:
        scale = total / (planning + review + synthesis)
        planning *= scale
        review *= scale
        synthesis *= scale
    return {
        "route": route,
        "planning_seconds": round(planning, 3),
        "synthesis_seconds": round(synthesis, 3),
        "review_seconds": round(review, 3),
        "planning_used": bool(planning_used),
        "unused_planning_seconds": round(planned - planning, 3),
        "total_seconds": round(total, 3),
        "hard_cap_seconds": HARD_CAP_SECONDS,
        "measured_p95_seconds": round(measured, 3) if measured is not None else None,
        "default_p95_seconds": default,
        "p95_source": "ledger" if measured is not None else "route_default",
        "base_seconds": round(base, 3),
    }
