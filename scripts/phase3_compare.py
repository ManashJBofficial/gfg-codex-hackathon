"""Bounded, provider-authorized replay of 11 already captured Phase 2 packets."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

from backend.config import DATA_ROOT, ROOT, Settings, encode
from backend.media import assert_original
from backend.reasoner import ModelError, Reasoner, array_of, choice, conforms, object_schema, short_text
from backend.store import Store
from scripts.phase2_diagnostics import clone_index
from scripts.phase2_replay import prepare

DATA = DATA_ROOT / "phase3"
PHASE2 = DATA_ROOT / "phase2"
MODEL = "gemini-3.1-pro-preview"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai"
PACKETS = [
    ("regression-v2", 1, "eval-silent.mp4", "inventory opening"),
    ("regression-v2", 2, "eval-silent.mp4", "house entry"),
    ("heldout-v2", 1, "heldout-her.mp4", "map opening"),
    ("heldout-v2", 3, "heldout-my.mp4", "pause opening"),
    ("heldout-v2", 4, "heldout-my.mp4", "pause closing"),
    ("heldout-v2", 5, "heldout-my.mp4", "multiple deer sightings"),
    ("speech-v2", 0, "c002e003.mp4", "room contents"),
    ("regression-v2", 3, "eval-silent.mp4", "campfire extinguishing negative"),
    ("regression-v2", 4, "eval-silent.mp4", "crocodile negative"),
    ("heldout-v2", 2, "heldout-her.mp4", "map closing negative"),
    ("heldout-v2", 6, "heldout-my.mp4", "mounting negative"),
]


def packets():
    for group, number, source_name, description in PACKETS:
        folder = PHASE2 / group / f"case-{number:02d}-control" / "call-01"
        packet, payload, modalities = prepare(folder / "packet.json")
        case = json.loads((PHASE2 / group / f"case-{number:02d}.json").read_text(encoding="utf-8"))["case"]
        yield description, source_name, case, packet, payload, modalities


def rubric(payload, frame_aliases):
    annotated = deepcopy(payload)
    ids = choice(frame_aliases)
    schema = object_schema(dict(
        states=array_of(object_schema(dict(frame=ids, state=short_text(115))), 3),
        temporal=choice(["forward", "reverse", "no_visible_change", "unclear", "not_required"]),
        verdict=choice(["supported", "contradicted", "insufficient"]),
        evidence=array_of(ids, 3), answer=short_text(170),
    ))
    annotated["messages"][-1]["content"].append({"type": "text", "text": (
        "Use the original viewer question and these exact ordered images. For states, select up to three "
        "specific frames and describe only the visible state of the relevant target in each. In temporal, "
        "record the requested direction, its inverse, no visible change, unclear, or not_required for "
        "a still-image question. Judge the final claim separately. A sighting alone is not a completed "
        "interaction. An unseen target is unknown. Multiple occurrences require distinct evidence. "
        "A negative result only describes these samples. Cite supplied image labels only."
    )})
    annotated["response_format"] = {"type": "json_schema", "json_schema": {
        "name": "phase3_comparison", "strict": True, "schema": schema,
    }}
    annotated["max_tokens"] = 650
    return annotated, schema


def identify(store, filename, images):
    refs = {item["frame_id"] for item in images}
    with store.connect() as db:
        found = list(db.execute(
            "SELECT id,source FROM frame WHERE id IN (" + ",".join("?" for _ in refs) + ")", tuple(refs)
        ))
    sources = {row["source"] for row in found}
    if len(found) != len(refs) or len(sources) != 1:
        raise ValueError("The approved packet no longer belongs to a single indexed source.")
    source = store.source(sources.pop())
    if Path(source["path"]).name != filename:
        raise ValueError("The approved packet source name changed.")
    assert_original(source)
    return source


def decode(raw, schema):
    if not isinstance(raw, dict):
        return {"valid": False, "usage": None}
    try:
        choice_result = raw["choices"][0]
        result = json.loads(choice_result["message"]["content"])
        valid = choice_result.get("finish_reason") == "stop" and conforms(result, schema)
    except (KeyError, IndexError, TypeError, ValueError):
        return {"valid": False, "usage": raw.get("usage")}
    return dict(valid=valid, parsed=result, usage=raw.get("usage"), finish=choice_result.get("finish_reason"),
                model=raw.get("model"))


def send(reasoner, source, payload, modalities, schema):
    try:
        result = reasoner.replay(source, payload, modalities, audit=True)
        return result | decode(result["response"], schema)
    except ModelError as error:
        return {"valid": False, "error": str(error), "wire_status": "unconfirmed"}


def run(args):
    output = DATA / args.run
    if not output.resolve().is_relative_to(DATA):
        raise ValueError("Choose a private run inside runtime/phase3.")
    catalog = list(packets())
    if not args.authorized_paid:
        print(json.dumps(dict(provider=ENDPOINT, model=MODEL, requests=22,
                              packet_labels=[entry[0] for entry in catalog],
                              image_count=sum(len(entry[3]["images"]) for entry in catalog),
                              modalities=sorted(set().union(*(entry[-1] for entry in catalog)))), indent=2))
        return
    token = os.environ.get("GEMINI_API_KEY")
    if not token:
        raise ValueError("The existing Gemini environment credential is unavailable.")
    output.mkdir(parents=True, exist_ok=False)
    database = output / "comparison.sqlite3"
    clone_index(DATA_ROOT / "phase2/working.sqlite3", database)
    local_settings = replace(Settings.environment(), database=database,
                             provider="llama.cpp", reasoner_url="http://127.0.0.1:8081/v1",
                             reasoner_model="dashboard-qwen", api_key="")
    cloud_settings = replace(local_settings, provider="openai-compatible", reasoner_url=ENDPOINT,
                             reasoner_model=MODEL, reasoner_version=MODEL, api_key=token)
    store = Store(database)
    local = Reasoner(local_settings, store)
    cloud = Reasoner(cloud_settings, store)
    records = []
    permitted = len(catalog) * 2 - args.prior_attempts
    attempts = 0
    try:
        for idx, (description, filename, case, packet, payload, modalities) in enumerate(catalog):
            source = identify(store, filename, packet["images"])
            exact_schema = payload["response_format"]["json_schema"]["schema"]
            annotated, stage_schema = rubric(payload, [item["alias"] for item in packet["images"]])
            with store.connect() as db:
                db.execute("INSERT OR REPLACE INTO consent VALUES (?,?,?,?)",
                           (source["id"], source["fingerprint"], cloud_settings.model_scope, encode(sorted(modalities))))
            exact_cloud = {"valid": False, "skipped": "Remaining approved request budget reserved for rubric."}
            if permitted - attempts > len(catalog) - idx:
                attempts += 1
                exact_cloud = send(cloud, source, payload, modalities, exact_schema)
            # A provider-wide authentication, access or quota failure is a stop condition.
            blocked = exact_cloud.get("status") in {400, 401, 402, 403, 404, 429}
            if not blocked and attempts < permitted:
                attempts += 1
                audit_cloud = send(cloud, source, annotated, modalities, stage_schema)
                blocked = audit_cloud.get("status") in {400, 401, 402, 403, 404, 429}
            else:
                audit_cloud = {"valid": False, "skipped": "Provider blocked or approved budget exhausted."}
            audit_local = send(local, source, annotated, modalities, stage_schema) if not blocked else {"valid": False}
            record = dict(description=description, source=filename, case=case,
                          evidence=packet["images"], modalities=sorted(modalities),
                          local_model=local_settings.reasoner_version, requested_cloud_model=MODEL,
                          local_exact=decode(packet["result"], exact_schema) | {"response": packet["result"],
                                                                             "elapsed_s": packet["wall_ms"] / 1000},
                          cloud_exact=exact_cloud, local_audit=audit_local, cloud_audit=audit_cloud)
            records.append(record)
            (output / f"case-{idx:02d}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(dict(case=description, cloud_exact=exact_cloud.get("status"),
                                  cloud_audit=audit_cloud.get("status"), exact_valid=exact_cloud["valid"],
                                  audit_valid=audit_cloud["valid"], local_valid=audit_local["valid"])), flush=True)
            if blocked:
                break
    finally:
        with store.connect() as db:
            db.execute("DELETE FROM consent WHERE scope=?", (cloud_settings.model_scope,))
        cloud.close()
        local.close()
    sent = [item[key] for item in records for key in ("cloud_exact", "cloud_audit")]
    usage_items = [item["usage"] for item in sent if item.get("usage")]
    billed_in = sum(item.get("prompt_tokens", 0) for item in usage_items)
    billed_out = sum(item.get("completion_tokens", 0) for item in usage_items)
    stats = dict(model=MODEL, endpoint=ENDPOINT, attempts=attempts, prior_attempts=args.prior_attempts,
                 total_attempted=attempts + args.prior_attempts,
                 responses=sum("status" in item for item in sent),
                 received_request_body_bytes=sum(item.get("request_body_bytes", 0) for item in sent),
                 reported_input_tokens=billed_in, reported_output_tokens=billed_out,
                 estimated_usage_usd=(billed_in * 2 + billed_out * 12) / 1_000_000)
    (output / "totals.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--authorized-paid", action="store_true")
    parser.add_argument("--prior-attempts", type=int, choices=range(23), default=0)
    run(parser.parse_args())
