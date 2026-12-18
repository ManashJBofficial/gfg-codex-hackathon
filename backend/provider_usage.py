"""Persist outbound usage and reservations without storing prompts or credentials."""
from datetime import UTC, datetime
import json


class ProviderBudgetExhausted(RuntimeError):
    pass


def usage(db, day, provider=None, model=None):
    return dict(db.execute("""SELECT COUNT(*) AS attempts,
        COALESCE(SUM(status='ok'),0) AS successes,
        COALESCE(SUM(status IN ('failed','invalid','truncated')),0) AS failures,
        COALESCE(SUM(status='pending'),0) AS pending,
        COALESCE(SUM(status IN ('ok','invalid','truncated')),0) AS http_successes,
        COALESCE(SUM(status='failed'),0) AS http_failures,
        COALESCE(SUM(status='invalid'),0) AS invalid_responses,
        COALESCE(SUM(status='truncated'),0) AS truncated_responses,
        COALESCE(SUM(frames),0) AS sampled_frames_attempted,
        COALESCE(SUM(input_tokens),0) AS reported_input_tokens,
        COALESCE(SUM(output_tokens),0) AS reported_output_tokens,
        COALESCE(SUM(cache_input_tokens),0) AS reported_cached_input_tokens,
        COUNT(input_tokens) AS requests_with_usage,
        COALESCE(SUM(CASE WHEN input_tokens IS NULL THEN reserved ELSE 0 END),0) AS reserved_unreported_tokens
        FROM provider_request WHERE day=? AND (? IS NULL OR provider=?) AND (? IS NULL OR model=?)""",
        (day, provider, provider, model, model)).fetchone())


def flash_cost(totals):
    rates = {"cached_input": .006, "uncached_input": .30, "output": 1.20}
    input_tokens = totals["reported_input_tokens"]
    cached = min(input_tokens, totals["reported_cached_input_tokens"])
    cost = (cached*rates["cached_input"] + (input_tokens-cached)*rates["uncached_input"]
            + totals["reported_output_tokens"]*rates["output"]) / 1_000_000
    return dict(model="deepseek-flash", reported_usage_estimate_usd=round(cost, 6),
                rates_usd_per_million=rates, basis="published_peak_rates", unreported_usage_excluded=True)


def priced_cost(totals, prices, *, model, provider=None):
    prices = prices if isinstance(prices, dict) else {}
    if not any(isinstance(prices.get(name), (int, float)) and not isinstance(prices.get(name), bool)
               for name in ("input", "cached_input", "output")):
        return None
    def rate(value):
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else 0.0
    input_rate = rate(prices.get("input"))
    cached_rate = rate(prices.get("cached_input") if prices.get("cached_input") is not None else input_rate)
    output_rate = rate(prices.get("output"))
    input_tokens = totals["reported_input_tokens"]
    cached = min(input_tokens, totals["reported_cached_input_tokens"])
    cost = (cached*cached_rate + (input_tokens-cached)*input_rate
            + totals["reported_output_tokens"]*output_rate) / 1_000_000
    return dict(model=model, provider=provider, reported_usage_estimate_usd=round(cost, 6),
                rates_usd_per_million={"input": input_rate, "cached_input": cached_rate, "output": output_rate},
                basis="provider_profile_prices", unreported_usage_excluded=True)


def utc_day():
    return datetime.now(UTC).date().isoformat()


def reserve(store, settings, data):
    images = [part["image_url"]["url"] for message in data["messages"] if isinstance(message["content"], list)
              for part in message["content"] if part["type"] == "image_url"]
    raw = json.dumps(data, ensure_ascii=False)
    request_bytes = len(raw.encode()) - sum(len(url) for url in images)
    estimate = request_bytes + 8192 + 16384 * len(images) + data.get("max_tokens", data.get("max_completion_tokens", 0))
    day = utc_day()
    with store.connect() as db:
        db.execute("PRAGMA busy_timeout=1500")
        db.execute("BEGIN IMMEDIATE")
        today = usage(db, day)
        accounted = sum(today[name] for name in
                        ("reported_input_tokens", "reported_output_tokens", "reserved_unreported_tokens"))
        if today["attempts"] >= settings.provider_daily_requests or accounted + estimate > settings.provider_daily_tokens:
            raise ProviderBudgetExhausted("The daily workspace provider budget is exhausted. Check usage or wait for the UTC day to reset.")
        return db.execute("""INSERT INTO provider_request(day,provider,model,reserved,frames,request_bytes)
                              VALUES(?,?,?,?,?,?)""",
                          (day, settings.provider, settings.reasoner_model, estimate, len(images),
                           request_bytes)).lastrowid


def reconcile(store, identifier, response, *, sent=True, elapsed_ms=None):
    if not sent:
        with store.connect() as db:
            db.execute("DELETE FROM provider_request WHERE id=?", (identifier,))
        return
    status = "ok" if response is not None and response.is_success else "failed"
    try:
        info = (response.json().get("usage") or {}) if response is not None else {}
    except (ValueError, AttributeError):
        info = {}
    if not isinstance(info, dict):
        info = {}

    def known(value):
        return value if type(value) is int and value >= 0 else None

    input_tokens, output_tokens = (known(info.get(k)) for k in ("prompt_tokens", "completion_tokens"))
    if input_tokens is None or output_tokens is None:
        input_tokens = output_tokens = None
    details = info.get("prompt_tokens_details") or {}
    cache_input = known(info.get("prompt_cache_hit_tokens"))
    if cache_input is None and isinstance(details, dict):
        cache_input = known(details.get("cached_tokens"))
    latency = round(elapsed_ms, 3) if isinstance(elapsed_ms, (int, float)) and elapsed_ms >= 0 else None
    with store.connect() as db:
        db.execute("""UPDATE provider_request SET status=?,input_tokens=?,output_tokens=?,cache_input_tokens=?,
                      latency_ms=COALESCE(?,latency_ms) WHERE id=?""",
                   (status, input_tokens, output_tokens, cache_input, latency, identifier))


def mark_structured_outcome(store, identifier, status):
    """Distinguish validated structured output from HTTP-200 truncated/invalid output."""
    if not identifier or status not in {"ok", "invalid", "truncated"}:
        return
    with store.connect() as db:
        db.execute("UPDATE provider_request SET status=? WHERE id=? AND status IN ('ok','pending')",
                   (status, identifier))
