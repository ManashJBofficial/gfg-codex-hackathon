"""Workspace setup preferences and provider selection. Only vault IDs enter SQLite."""
from dataclasses import replace
from ipaddress import ip_address
import json
from urllib.parse import urlsplit
from uuid import uuid4

from . import credential_vault as vault
from .config import ConfigurationError, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, encode, key

DEEPSEEK_CAPABILITIES = {
    "structured_output": "json_object",
    "vision": True,
    "output_token_parameter": "max_tokens",
    "temperature": True,
    "reasoning_fields": ["thinking"],
}
DEEPSEEK_LIMITS = {
    "context_window": 131072,
    "max_output_tokens": 8192,
    "prices_per_million": {"input": 0.30, "cached_input": 0.006, "output": 1.20},
}
DEFAULT_CAPABILITIES = {
    "structured_output": "json_schema",
    "vision": True,
    "output_token_parameter": "max_tokens",
    "temperature": True,
    "reasoning_fields": [],
}
DEFAULT_LIMITS = {
    "context_window": 65536,
    "max_output_tokens": 4096,
    "prices_per_million": {"input": None, "cached_input": None, "output": None},
}
PRICE_KEYS = ("input", "cached_input", "output")


def normalized_capabilities(value):
    capabilities = dict(DEFAULT_CAPABILITIES)
    if isinstance(value, dict):
        mode = value.get("structured_output")
        if mode in {"json_schema", "json_object", "unsupported"}:
            capabilities["structured_output"] = mode
        if isinstance(value.get("vision"), bool):
            capabilities["vision"] = value["vision"]
        parameter = value.get("output_token_parameter")
        if parameter in {"max_tokens", "max_completion_tokens"}:
            capabilities["output_token_parameter"] = parameter
        if isinstance(value.get("temperature"), bool):
            capabilities["temperature"] = value["temperature"]
        fields = value.get("reasoning_fields")
        if isinstance(fields, list):
            capabilities["reasoning_fields"] = [item for item in fields
                                                if item in {"thinking", "reasoning_effort"}]
    return capabilities


def normalized_prices(value):
    prices = {"input": None, "cached_input": None, "output": None}
    if isinstance(value, dict):
        for name in PRICE_KEYS:
            amount = value.get(name)
            if isinstance(amount, (int, float)) and not isinstance(amount, bool) and amount >= 0:
                prices[name] = float(amount)
    return prices


def normalized_limits(value, defaults=None):
    base = defaults or DEFAULT_LIMITS
    limits = {
        "context_window": base["context_window"],
        "max_output_tokens": base["max_output_tokens"],
        "prices_per_million": dict(base["prices_per_million"]),
    }
    if isinstance(value, dict):
        for name, upper in (("context_window", 10_000_000), ("max_output_tokens", 1_000_000)):
            amount = value.get(name)
            if type(amount) is int and 1 <= amount <= upper:
                limits[name] = amount
        limits["prices_per_million"] = normalized_prices(value.get("prices_per_million")) \
            if isinstance(value.get("prices_per_million"), dict) else limits["prices_per_million"]
    return limits


def fixed_profile(provider):
    if provider == "deepseek":
        return {"capabilities": {**DEEPSEEK_CAPABILITIES,
                                 "reasoning_fields": list(DEEPSEEK_CAPABILITIES["reasoning_fields"])},
                "limits": {**DEEPSEEK_LIMITS,
                           "prices_per_million": dict(DEEPSEEK_LIMITS["prices_per_million"])}}
    return {"capabilities": {**DEFAULT_CAPABILITIES,
                             "reasoning_fields": list(DEFAULT_CAPABILITIES["reasoning_fields"])},
            "limits": {**DEFAULT_LIMITS, "prices_per_million": dict(DEFAULT_LIMITS["prices_per_million"])}}


def resolved_profile(profile, settings):
    stored = profile if isinstance(profile, dict) else {}
    model = getattr(settings, "reasoner_model", "")
    if settings.provider == "deepseek":
        fixed = fixed_profile("deepseek")
        return dict(provider="deepseek", model=model, **fixed)
    if settings.provider != "openai-compatible":
        return dict(provider=settings.provider, model=model, capabilities={}, limits={})
    endpoint = getattr(settings, "reasoner_url", "").rstrip("/")
    same = stored.get("provider") == settings.provider and stored.get("endpoint") == endpoint \
        and stored.get("model") == model
    source = stored if same else {}
    capabilities = normalized_capabilities(source.get("capabilities"))
    limits = normalized_limits(source.get("limits"))
    return dict(provider=settings.provider, model=model,
                capabilities=capabilities, limits=limits)


def profile_for_store(store, settings):
    try:
        return resolved_profile(profile_metadata(read(store)), settings)
    except Exception:
        return resolved_profile({}, settings)


def profile_limits(profile):
    return profile["limits"]


def profile_prices(profile):
    return profile["limits"].get("prices_per_million", {})


def row_for(db):
    row = db.execute("SELECT * FROM application_setup WHERE slot=1").fetchone()
    return dict(row) if row else {"step": 0, "completed": 0, "default_mode": "auto",
                                  "provider_profile": None, "verified_identity": None}


def read(store):
    with store.connect() as db:
        return row_for(db)


def change_progress(store, step, completed, default_mode):
    with store.connect() as db:
        db.execute("""INSERT INTO application_setup(slot,step,completed,default_mode) VALUES(1,?,?,?)
                      ON CONFLICT(slot) DO UPDATE SET step=excluded.step,completed=excluded.completed,
                      default_mode=excluded.default_mode""", (step, completed, default_mode))


def profile_metadata(record):
    return json.loads(record["provider_profile"] or "{}")


def identity(settings):
    return key(settings.model_scope, settings.api_key) if settings.cloud and settings.api_key else None


def verified(record, settings):
    return bool(record["verified_identity"] and record["verified_identity"] == identity(settings))


def model_settings(environment, profile, secret=None):
    if not profile or profile["source"] == "environment":
        return environment
    if profile["source"] == "local":
        return replace(environment, cloud_enabled=False, cloud_modalities=(), api_key="", ingest_reasoning=False)
    if secret is None:
        secret = vault.read(profile["credential_id"])
    return replace(environment, provider=profile["provider"], reasoner_url=profile["endpoint"],
                   reasoner_model=profile["model"], reasoner_version=profile["version"],
                   api_key=secret, cloud_enabled=True, cloud_modalities=(), ingest_reasoning=False,
                   timeout=min(60, environment.timeout))


def startup_settings(environment, record):
    profile = profile_metadata(record)
    try:
        candidate = model_settings(environment, profile)
    except ConfigurationError:
        candidate = model_settings(environment, {"source": "local"})
    if profile.get("source") == "managed" and not verified(record, candidate):
        return replace(candidate, cloud_enabled=False, cloud_modalities=(), ingest_reasoning=False)
    return candidate


def validate_endpoint(endpoint):
    try:
        url = urlsplit(endpoint)
        port = url.port
        if (url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment
                or port not in (None, 443) or "." not in url.hostname or url.hostname.lower().endswith(".local")):
            raise ValueError()
        try:
            address = ip_address(url.hostname)
        except ValueError:
            address = None
        if address and not address.is_global:
            raise ValueError()
    except ValueError:
        raise ConfigurationError("Use a public HTTPS provider base URL without credentials, queries or fragments.") from None


def _prices_value(prices):
    if isinstance(prices, dict):
        return prices
    if prices is None:
        return {}
    return {name: getattr(prices, name, None) for name in PRICE_KEYS}


def apply_advanced_limits(limits, body):
    if not isinstance(limits, dict):
        limits = normalized_limits(None)
    for name, upper, low in (("context_window", 10_000_000, 1024), ("max_output_tokens", 1_000_000, 1)):
        value = getattr(body, name, None)
        if type(value) is int:
            if not low <= value <= upper:
                raise ConfigurationError(f"Set {name} between {low} and {upper}.")
            limits[name] = value
    nested = getattr(body, "limits", None)
    if nested is not None:
        for name, upper, low in (("context_window", 10_000_000, 1024), ("max_output_tokens", 1_000_000, 1)):
            value = nested.get(name) if isinstance(nested, dict) else getattr(nested, name, None)
            if type(value) is int:
                if not low <= value <= upper:
                    raise ConfigurationError(f"Set {name} between {low} and {upper}.")
                limits[name] = value
    provided = getattr(body, "prices_per_million", None)
    if provided is None:
        provided = getattr(body, "prices", None)
    if provided is None and nested is not None:
        provided = nested.get("prices_per_million") if isinstance(nested, dict) \
            else getattr(nested, "prices_per_million", None)
    if provided is not None:
        values = _prices_value(provided)
        prices = limits.setdefault("prices_per_million", {"input": None, "cached_input": None, "output": None})
        for name in PRICE_KEYS:
            if name in values:
                amount = values.get(name)
                if amount is None:
                    prices[name] = None
                elif isinstance(amount, (int, float)) and not isinstance(amount, bool) and 0 <= amount <= 10000:
                    prices[name] = float(amount)
                else:
                    raise ConfigurationError("Set prices per million tokens to non-negative numbers.")
    return limits


def prepare_profile(old, body):
    fresh_id = None
    if body.source == "managed":
        endpoint = (body.endpoint or "").strip().rstrip("/")
        model = (body.model or "").strip()
        validate_endpoint(endpoint)
        if not model:
            raise ConfigurationError("Enter a model identifier.")
        if body.api_key and not body.api_key.get_secret_value().strip():
            raise ConfigurationError("Enter the credential for this provider endpoint.")
        if body.provider == "deepseek" and (endpoint, model) != (DEEPSEEK_URL, DEEPSEEK_MODEL):
            raise ConfigurationError("Use the official preset for this provider.")
        if not body.api_key and (not old.get("credential_id") or old.get("endpoint") != endpoint
                                 or old.get("provider") != body.provider):
            raise ConfigurationError("Enter the credential for this provider endpoint.")
        fresh_id = uuid4().hex if body.api_key else None
        same = old.get("provider") == body.provider and old.get("endpoint") == endpoint and old.get("model") == model
        if body.provider == "deepseek":
            fixed = fixed_profile("deepseek")
            capabilities, limits = fixed["capabilities"], fixed["limits"]
        else:
            capabilities = normalized_capabilities(old.get("capabilities")) if same else normalized_capabilities(None)
            limits = normalized_limits(old.get("limits")) if same else normalized_limits(None)
            limits["prices_per_million"] = dict(limits.get("prices_per_million") or {})
            limits = apply_advanced_limits(limits, body)
        profile = dict(source=body.source, provider=body.provider, endpoint=endpoint, model=model,
                       version=DEEPSEEK_VERSION if body.provider == "deepseek" else "structured-vision-v1",
                       credential_id=fresh_id or old["credential_id"],
                       capabilities=capabilities, limits=limits)
    else:
        profile = {"source": body.source}
        if body.source == "environment":
            same = old.get("source") == "environment" and old.get("provider") == getattr(body, "provider", None) \
                and old.get("endpoint") == (getattr(body, "endpoint", None) or "").strip().rstrip("/") \
                and old.get("model") == (getattr(body, "model", None) or "").strip()
            limits = normalized_limits(old.get("limits")) if same and old.get("limits") else normalized_limits(None)
            limits["prices_per_million"] = dict(limits.get("prices_per_million") or {})
            try:
                limits = apply_advanced_limits(limits, body)
            except ConfigurationError:
                raise
            profile.update(provider=getattr(body, "provider", None), endpoint=(getattr(body, "endpoint", None) or "").strip().rstrip("/"),
                           model=(getattr(body, "model", None) or "").strip(),
                           capabilities=normalized_capabilities(old.get("capabilities")) if same else normalized_capabilities(None),
                           limits=limits)
    secret = body.api_key.get_secret_value().strip() if fresh_id else None
    return profile, secret


def write_profile(engine, old, profile, secret=None, *, connection=None):
    if profile == old and connection is None:
        return
    fresh_id = profile.get("credential_id") if secret is not None else None
    if fresh_id:
        vault.save(fresh_id, secret)
    try:
        with engine.reasoner.authorization_lock, engine.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            stamp = identity(connection) if connection else None
            db.execute("""INSERT INTO application_setup(slot,provider_profile,verified_identity) VALUES(1,?,?)
                          ON CONFLICT(slot) DO UPDATE SET provider_profile=excluded.provider_profile,
                          verified_identity=excluded.verified_identity,
                          default_mode=CASE WHEN ? THEN 'auto' ELSE default_mode END""",
                       (encode(profile), stamp, profile["source"] != "local"))
            recipient = connection or engine.settings
            if recipient.cloud:
                modalities = ["context", "transcripts", "frames"] if connection else []
                db.execute("""INSERT OR REPLACE INTO workspace_cloud_consent VALUES (1,?,?,?,?,?)""",
                           (recipient.provider, recipient.reasoner_url.rstrip("/"), recipient.reasoner_model,
                            recipient.reasoner_version, encode(modalities)))
    except Exception:
        if fresh_id:
            vault.remove(fresh_id)
        raise
    if old.get("credential_id") != profile.get("credential_id"):
        vault.remove(old.get("credential_id"))


def save_profile(engine, body):
    old = profile_metadata(read(engine.store))
    profile, secret = prepare_profile(old, body)
    write_profile(engine, old, profile, secret)


def connect_profile(engine, environment, body, approve_paid):
    from .reasoner import Reasoner

    record = read(engine.store)
    old = profile_metadata(record)
    profile, secret = prepare_profile(old, body)
    candidate = model_settings(environment, profile, secret)
    if not candidate.cloud_enabled or not candidate.api_key:
        raise ConfigurationError("Enable the external provider and supply its API key.")
    if not verified(record, candidate):
        if not approve_paid:
            raise ConfigurationError("Approve one potentially billed synthetic compatibility check to connect this model.")
        probe = Reasoner(candidate, engine.store)
        try:
            result = probe.setup_probe(True)
        finally:
            probe.close()
        if profile.get("provider") != "deepseek" and isinstance(result.get("capabilities"), dict):
            profile["capabilities"] = normalized_capabilities(result["capabilities"])
    write_profile(engine, old, profile, secret, connection=candidate)
    apply_profile(engine, environment)


def apply_profile(engine, environment):
    engine.providers.replace(startup_settings(environment, read(engine.store)), engine.store)


def store_capabilities(store, capabilities):
    if not isinstance(capabilities, dict):
        return
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = row_for(db)
        profile = profile_metadata(row)
        if not profile or profile.get("source") == "local" or profile.get("provider") == "deepseek":
            return
        profile["capabilities"] = normalized_capabilities(capabilities)
        db.execute("UPDATE application_setup SET provider_profile=? WHERE slot=1", (encode(profile),))


def mark_verified(store, record, candidate):
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if row_for(db)["provider_profile"] != record["provider_profile"]:
            raise ConfigurationError("Provider settings changed during the test. Run the check again.")
        db.execute("""INSERT INTO application_setup(slot,verified_identity) VALUES(1,?)
                      ON CONFLICT(slot) DO UPDATE SET verified_identity=excluded.verified_identity""",
                   (identity(candidate),))


def default_cloud(engine):
    record = read(engine.store)
    profile = profile_metadata(record)
    if profile:
        # Managed and wizard-selected providers become the default only after
        # setup is completed and the active provider identity is verified.
        ready = bool(record["completed"] and record["default_mode"] == "auto"
                     and verified(record, engine.settings))
    else:
        # Legacy environment configuration has no provider profile row. It still
        # requires an explicit workspace grant (cloud_modalities) and cloud mode.
        ready = record["default_mode"] == "auto"
    return bool(ready and "context" in (engine.reasoner.workspace_modalities() or ()))


def default_for_scope(engine, project, ids=None, include_speech=True, *, conversation=None, request_id=None, query=None):
    if conversation:
        from .conversations import conversation_row

        with engine.store.connect() as db:
            session = conversation_row(db, project, conversation)
            if request_id:
                pending = db.execute("""SELECT payload FROM conversation_stream_request
                                        WHERE conversation=? AND request_key=?""", (conversation, request_id)).fetchone()
                if pending:
                    return bool(json.loads(pending["payload"])["cloud"])
                saved = db.execute("""SELECT assistant FROM conversation_turn WHERE conversation=? AND request_key=?""",
                                   (conversation, request_id)).fetchone()
                if saved and (execution := json.loads(saved["assistant"]).get("execution")):
                    return execution["requested_mode"] == "hybrid"
            ids = session["video_ids"] or None
            include_speech = session["include_speech"]
    if not default_cloud(engine):
        return False
    if query is not None:
        from .conversational import apply_visual_only

        include_speech = apply_visual_only(query, include_speech)
    members = engine.projects.members(project, ids)
    try:
        for member in members:
            source = engine.store.source(member["source"])
            needed = {"context"}
            if include_speech:
                with engine.store.connect() as db:
                    uses_speech = db.execute("""SELECT EXISTS(SELECT 1 FROM transcript WHERE source=?)
                        OR EXISTS(SELECT 1 FROM multimodal WHERE source=? AND context_key=?)
                        OR EXISTS(SELECT 1 FROM observation WHERE source=? AND context_key=?
                                  AND json_extract(body,'$.used_transcript')=1)""",
                        (source["id"], source["id"], source["context_version"], source["id"],
                         source["context_version"] or "")).fetchone()[0]
                if uses_speech:
                    needed.add("transcripts")
            engine.reasoner.authorize(source, needed)
    except ConfigurationError:
        return False
    return bool(members)
