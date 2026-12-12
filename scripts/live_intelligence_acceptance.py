"""Live acceptance on disposable copies. The run directory is private evaluation data."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import httpx

from backend.config import DATA_ROOT, ROOT, US, DEEPSEEK_MODEL, DEEPSEEK_URL, DEEPSEEK_VERSION, Settings, encode
from backend.conversational import converse
from backend.engine import Engine
from backend.media import Frame
from backend.reasoner import ModelError, InvalidModelOutput, array_of, choice, object_schema, short_text
from diagnose_day7_knowledge import api_key
from evaluate_intelligence import CASES, DATABASES, open_snapshot, row_data, score


class Meter(httpx.BaseTransport):
    """Reserve a conservative input upper bound before every outbound request."""
    def __init__(self, output, prior, *, max_requests=40, max_input=1_000_000, max_case_requests=3):
        self.output = output
        self.transport = httpx.HTTPTransport(retries=0, trust_env=False)
        self.entries = prior.copy()
        self.max_requests = max_requests
        self.max_input = max_input
        self.max_case_requests = max_case_requests
        self.case = ""
        self.since = 0

    def handle_request(self, request):
        if str(request.url) != DEEPSEEK_URL.rstrip("/") + "/chat/completions":
            raise ModelError("Evaluation only permits the configured DeepSeek completion route.")
        payload = json.loads(request.content)
        if payload.get("model") != DEEPSEEK_MODEL or payload.get("tools"):
            raise ModelError("Evaluation rejected an unauthorized model or tool.")
        image_count = 0
        prompt = []
        for message in payload["messages"]:
            content = message["content"]
            if isinstance(content, list):
                for part in content:
                    if part["type"] == "image_url":
                        if not part["image_url"]["url"].startswith("data:image/jpeg;base64,"):
                            raise ModelError("Only sampled inline JPEGs are allowed.")
                        part["image_url"] = {"url": "[sampled JPEG omitted]"}
                        image_count += 1
            prompt.append({"role": message["role"], "content": content})
        reserve = len(encode(prompt).encode("utf-8")) + 8192 + image_count * 16384
        spent = sum(row["charged_input"] for row in self.entries)
        if (len(self.entries) >= self.max_requests or spent + reserve > self.max_input
                or len(self.entries) - self.since >= self.max_case_requests):
            raise ModelError("Evaluation budget exhausted before transmission.")
        entry = dict(case=self.case, request=len(self.entries)+1, images=image_count,
                     reserved_input=reserve, charged_input=reserve, input_tokens=None)
        self.entries.append(entry)
        self.save()
        started = perf_counter()
        try:
            response = self.transport.handle_request(request)
            buffer = response.read()
            entry.update(http=response.status_code)
            try:
                body = json.loads(buffer)
            except ValueError:
                body = {}
            usage = body.get("usage") or {}
            if isinstance(usage.get("prompt_tokens"), int):
                entry.update(input_tokens=usage["prompt_tokens"], charged_input=usage["prompt_tokens"],
                             output_tokens=usage.get("completion_tokens"), reported_model=body.get("model"))
            trace = {"request": entry["request"], "case": self.case, "messages": prompt,
                     "response": body.get("choices"), "usage": usage, "frames": image_count}
            with (self.output / f'call-{entry["request"]:02}.json').open("x", encoding="utf-8") as stream:
                json.dump(trace, stream, ensure_ascii=False)
            return response
        finally:
            entry["seconds"] = round(perf_counter() - started, 3)
            self.save()

    def save(self):
        (self.output / "budget.json").write_text(json.dumps(self.entries, indent=2), encoding="utf-8")

    def close(self):
        # The caller shares one transport across both isolated engines.
        pass


def source_for(engine, label, prefix):
    rows = [engine.store.source(m["source"]) for m in engine.projects.members("library")]
    if prefix:
        rows = [r for r in rows if Path(r["path"]).name.casefold().startswith(prefix.casefold())]
    else:
        sid = json.loads((DATA_ROOT / "phase3/pilot-source.json").read_text(encoding="utf-8-sig"))["source_id"]
        rows = [r for r in rows if r["id"] == sid]
    if len(rows) != 1:
        raise ValueError(f"Could not select the known {label} recording.")
    return rows[0]


def verify_visual(engine, source, query, findings):
    """Recheck saved JPEGs for up to two retrieved intervals. Never decode the recording."""
    sid = source["id"]
    packet, manifest, seen = {}, {}, set()
    with engine.store.connect() as db:
        for hit in findings[:2]:
            refs = [ref for ref in hit["evidence"] if ref["kind"] == "frame"]
            for ref in refs[::max(1, len(refs)//2)][:2]:
                if ref["id"] in seen:
                    continue
                row = db.execute("""SELECT f.*, i.jpeg FROM frame f JOIN image i ON i.hash=f.image
                                    WHERE f.source=? AND f.id=?""", (sid, ref["id"])).fetchone()
                if row:
                    seen.add(ref["id"])
                    alias = f"F{len(packet)+1}"
                    packet[alias] = Frame(row["id"],row["time"],row["pts"],row["time_base"],
                                          row["image"],row["jpeg"],row["flags"])
                    manifest[alias] = dict(id=row["id"], time=row["time"], start=hit["start"], end=hit["end"],
                                           jpeg_sha256=sha256(row["jpeg"]).hexdigest())
    if not packet:
        return None
    schema = object_schema(dict(verdict=choice(["visible_support", "unclear"]),
                                description=short_text(320), refs=array_of(choice(packet), len(packet))))
    try:
        answer = engine.reasoner.infer(source, "Check this question using only these ordered sampled frames: "
            + encode(query) + ". Identify only directly observable details. Static frames cannot establish sound or "
            "a person's internal emotion. A possible facial expression is not proof of laughter. If the action "
            "or subject cannot be visually established, return unclear and no refs.", schema,
            images=sorted(packet.items(), key=lambda item: item[1].at), pixels=448, kind="acceptance_visual", limit=330)
        if answer["verdict"] == "visible_support" and not answer["refs"]:
            raise InvalidModelOutput("Visual support requires at least one valid frame reference.")
        if answer["verdict"] == "unclear":
            answer["refs"] = []
        return {"assessment": answer, "frames": manifest, "basis": "provider_review_of_sampled_jpegs"}
    except ModelError as error:
        return {"error": str(error), "frames": manifest}


def audit_editorial(engine, source, rows):
    """Judge the actual suggested cut, reading only speech that lies inside its boundaries."""
    packets = []
    with engine.store.connect() as db:
        for index, finding in enumerate(rows, 1):
            clip = finding.get("clip")
            if not clip or clip["video_id"] != source["id"]:
                continue
            speech = [row[0] for row in db.execute("""SELECT text FROM transcript
                WHERE source=? AND start>=? AND end<=? ORDER BY start,id LIMIT 40""",
                (source["id"], clip["start"], clip["end"]))]
            packets.append(dict(clip=str(index), idea=finding["text"], speech=speech,
                                duration=(clip["end"] - clip["start"])/US))
    if not packets:
        raise ValueError("The selected report contains no in-scope editorial clips.")
    ids = [row["clip"] for row in packets]
    schema = object_schema(dict(cuts=array_of(object_schema(dict(clip=choice(ids),
        verdict=choice(["supports_core_idea", "partially_supports", "does_not_support"]),
        reason=short_text(300))), len(ids))))
    answer = engine.reasoner.infer(source, "Judge each suggested clip using only its included indexed "
        "speech. Check whether the actual cut delivers the core idea and be strict about missing setup, "
        "payoff, and events. Return exactly one judgment for each supplied clip. Inputs: " + encode(packets),
        schema, transcript=True, kind="acceptance_editorial_cut_audit", limit=950)
    if sorted(row["clip"] for row in answer["cuts"]) != sorted(ids):
        raise InvalidModelOutput("Cut audit did not address each cut exactly once.")
    return dict(basis="provider_review_of_exact_contained_transcript_intervals", cuts=answer["cuts"],
                duration_seconds={row["clip"]:row["duration"] for row in packets})


def run(output, cases, prior, audit=None):
    output.mkdir(exist_ok=False)
    meter = Meter(output, prior)
    key = api_key()
    results = []
    try:
        for label, (path, prefix) in DATABASES.items():
            with TemporaryDirectory(prefix="acceptance-", dir=DATA_ROOT) as scratch:
                snapshot = Path(scratch)/"index.sqlite3"
                open_snapshot(ROOT/path, snapshot)
                settings = Settings(database=snapshot, provider="deepseek", reasoner_url=DEEPSEEK_URL,
                    reasoner_model=DEEPSEEK_MODEL, reasoner_version=DEEPSEEK_VERSION, api_key=key,
                    auto_index=False, ingest_reasoning=False, cloud_enabled=True, query_seconds=32, timeout=25,
                    clip_device="cpu", decode_backend="cpu", audio_device="cpu")
                engine = Engine(settings, encoder=SimpleNamespace(identity="acceptance-index-only"))
                engine.reasoner._client.close()
                engine.reasoner._client = httpx.Client(transport=meter, trust_env=False, follow_redirects=False,
                                                       timeout=httpx.Timeout(25, connect=8))
                try:
                    source = source_for(engine, label, prefix)
                    # The explicit acceptance grant applies only to this disposable, one-source scope.
                    # The production adapter still checks identity and required modalities for each call.
                    from dataclasses import replace
                    engine.store.set_workspace_cloud_consent(replace(settings,
                                        cloud_modalities=("context","transcripts","frames")))
                    if audit and audit["case"]["source"] == label:
                        meter.case, meter.since = audit["case"]["id"] + "-cut-audit", len(meter.entries)
                        value = audit_editorial(engine, source, audit["findings"])
                        (output/"editorial-audit.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
                        print(json.dumps(value), flush=True)
                    for case in (c for c in cases if c["source"] == label):
                        meter.case, meter.since = case["id"], len(meter.entries)
                        trace = {}
                        def observe(stage, rows):
                            trace[stage] = row_data(rows)
                        result = converse(engine, "library", [source["id"]], case["query"], True, True, Event(),
                                          persist=False, observe_retrieval=observe)
                        vision = (verify_visual(engine, source, case["query"], result["findings"])
                                  if case.get("sampled_verification") and len(meter.entries)-meter.since < 3 else None)
                        metric, result_key = score(case, result, trace, source["duration"], None, source["fingerprint"])
                        records = [dict(row_data([row])[0], text=row["answer"],
                            support=[{k: ref[k] for k in ("id","kind","start","end","time","text","track") if k in ref}
                                     for ref in row["evidence"][:12]],
                            clip=row.get("recommended_clip")) for row in result["findings"]]
                        item = dict(case=case, mode=result["mode"], answer=result["answer"], notice=result["notice"],
                                    findings=records, metrics=metric, trace=trace, model_claims=result["claims"],
                                    diagnostics=result["claim_diagnostics"], failures=result["failures"],
                                    visual_review=vision, result_key=result_key,
                                    calls=meter.entries[meter.since:])
                        results.append(item)
                        (output/"report.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
                        print(case["id"], result["mode"], len(records), len(item["calls"]),
                              sum((row["input_tokens"] or 0) for row in item["calls"]),
                              result["elapsed_seconds"], vision and vision.get("assessment", {}).get("verdict"), flush=True)
                finally:
                    engine.close()
    finally:
        meter.transport.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-live-deepseek", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--prior-ledger", type=Path, help="Carry measured and reserved usage from the first pass.")
    parser.add_argument("--audit-editorial", type=Path, help="Review exact cuts from a previous private live report.")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(DATA_ROOT) or output == DATA_ROOT:
        parser.error("Keep live evidence artifacts in a new directory under runtime/.")
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    for row in cases:
        row["sampled_verification"] = row["id"] in {"rt-reactions","d7-action"}
    if args.case:
        chosen = set(args.case)
        cases = [row for row in cases if row["id"] in chosen]
        if chosen != {row["id"] for row in cases}:
            parser.error("Select case IDs listed in the evaluation manifest.")
    prior = json.loads(args.prior_ledger.read_text(encoding="utf-8")) if args.prior_ledger else []
    audit = None
    if args.audit_editorial:
        if not args.prior_ledger or not args.case or len(args.case) != 1:
            parser.error("For an editorial audit, specify its single case and the cumulative ledger.")
        saved = json.loads(args.audit_editorial.read_text(encoding="utf-8"))
        audit = next((item for item in saved if item["case"]["id"] == args.case[0]), None)
        if not audit:
            parser.error("The case is absent from the previous report.")
        cases = []
    run(output, cases, prior, audit)


if __name__ == "__main__":
    main()
