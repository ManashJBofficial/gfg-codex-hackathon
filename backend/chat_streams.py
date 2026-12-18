"""Durable chat request admission and SSE delivery of committed turns."""
import asyncio
from dataclasses import dataclass, field
import json
import logging
import re
from threading import Event

from .config import ConfigurationError, encode, key
from .conversations import Conversations, HybridUnavailable, TurnChanged, conversation_row, coverage_snapshot, public_turn
from .readiness import ScopeNotReady
from .reasoner import ModelError
from .telemetry import observe_progress

HEARTBEAT_SECONDS = 10
PHASES = {
    "planning": "Understanding the question",
    "retrieval": "Retrieving indexed evidence",
    "speech": "Searching transcripts",
    "visual": "Retrieving visual evidence",
    "frames": "Inspecting original frames",
    "review": "Reviewing evidence",
    "answer": "Preparing the answer",
    "heavy_synthesis": "Synthesizing project evidence",
    "validation": "Checking answer citations",
    "saving": "Saving the conversation",
}


def packet(kind, body):
    return f"event: {kind}\ndata: {encode(body)}\n\n"


def error_body(code, message, *, retryable=True):
    return {"code": code, "message": message, "retryable": retryable}


@dataclass
class StreamRun:
    cancel: Event = field(default_factory=Event)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    progress: list[str] = field(default_factory=list)
    failed: dict | None = None
    result: dict | None = None
    task: asyncio.Task | None = None
    done: bool = False

    def phase(self, name):
        if name in PHASES and name not in self.progress and not self.done:
            self.progress.append(name)
            self.changed.set()


class ChatStreams:
    def __init__(self, engine):
        self.engine = engine
        self.store = engine.store
        self.runs = {}
        self.admission = asyncio.Lock()
        self.closing = False
        with self.store.connect() as db:
            db.execute("""UPDATE conversation_stream_request SET state='interrupted',updated=CURRENT_TIMESTAMP,
                          error='The backend restarted before this answer was saved.' WHERE state='running'""")

    async def close(self):
        async with self.admission:
            self.closing = True
            tasks = [run.task for run in self.runs.values()]
            for run in self.runs.values():
                run.cancel.set()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _admit(self, project, conversation, question, live, retry):
        request_id = question["request_id"]
        longer_budget = bool(question.get("longer_budget"))
        digest = (key(question["text"], question["anchor"], question["cloud"], True) if longer_budget
                  else key(question["text"], question["anchor"], question["cloud"]))
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            convo = conversation_row(db, project, conversation)
            prior = db.execute("""SELECT * FROM conversation_turn WHERE conversation=? AND request_key=?""",
                               (conversation, request_id)).fetchone()
            if prior:
                if json.loads(prior["snapshot"]).get("request_digest") != digest:
                    raise TurnChanged("This message request ID was already used for different input.")
                return public_turn(db, prior, coverage_snapshot(db, convo))
            saved = db.execute("""SELECT r.*,d.body AS failure_diagnostics
                                  FROM conversation_stream_request r LEFT JOIN conversation_failure_diagnostics d
                                  ON d.conversation=r.conversation AND d.request_key=r.request_key
                                  WHERE r.conversation=? AND r.request_key=?""",
                               (conversation, request_id)).fetchone()
            if saved and saved["digest"] != digest:
                raise TurnChanged("This message request ID was already used for different input.")
            retry_keys = json.loads(saved["retry_keys"]) if saved else []
            if live:
                if saved and retry and retry not in retry_keys:
                    db.execute("""UPDATE conversation_stream_request SET retry_keys=?
                                  WHERE conversation=? AND request_key=?""",
                               (encode(retry_keys + [retry]), conversation, request_id))
                return None
            if saved:
                state = saved["state"]
                if state == "complete":
                    raise TurnChanged("The message state is being reconciled. Refresh the conversation.")
                if state == "running":
                    state = "interrupted"
                    db.execute("""UPDATE conversation_stream_request SET state='interrupted',updated=CURRENT_TIMESTAMP,
                                  error='The response was interrupted.' WHERE conversation=? AND request_key=?""",
                               (conversation, request_id))
                if state == "dismissed" or not retry or retry in retry_keys:
                    error = error_body(state, saved["error"] or "Retry this message to continue.", retryable=state != "dismissed")
                    if saved["failure_diagnostics"] and state != "dismissed":
                        error["diagnostics"] = json.loads(saved["failure_diagnostics"])
                    return error
            if db.execute("""SELECT 1 FROM conversation_stream_request WHERE conversation=? AND state='running'""",
                          (conversation,)).fetchone():
                raise TurnChanged("Another message is already running in this conversation.")
            if self.closing or len(self.runs) >= 8:
                raise TurnChanged("Chat is busy. Retry when another request finishes.")
            if retry:
                retry_keys.append(retry)
            db.execute("""INSERT INTO conversation_stream_request(conversation,request_key,digest,payload,retry_keys,state)
                          VALUES (?,?,?,?,?,'running') ON CONFLICT(conversation,request_key)
                          DO UPDATE SET state='running',retry_keys=excluded.retry_keys,error=NULL,updated=CURRENT_TIMESTAMP""",
                       (conversation, request_id, digest, encode(question), encode(retry_keys)))
            if saved and saved["failure_diagnostics"]:
                db.execute("DELETE FROM conversation_failure_diagnostics WHERE conversation=? AND request_key=?",
                           (conversation, request_id))
            return None

    async def start(self, project, conversation, question, retry, contract, provider=None):
        runtime = self.engine.providers
        with runtime.scope() if provider is None else runtime.bind(provider):
            return await self._start(project, conversation, question, retry, contract)

    async def _start(self, project, conversation, question, retry, contract):
        identity = project, conversation, question["request_id"]
        async with self.admission:
            live = self.runs.get(identity)
            replay = await asyncio.to_thread(self._admit, project, conversation, question, live, retry)
            if replay is not None:
                run = StreamRun(done=True)
                if "assistant" in replay:
                    run.result = await asyncio.to_thread(contract, replay)
                else:
                    run.failed = replay
                return run
            if live:
                return live
            run = StreamRun()
            self.runs[identity] = run
            loop = asyncio.get_running_loop()
            work = self.engine.providers.job(
                self._work_sync, identity, question, run, lambda name: loop.call_soon_threadsafe(run.phase, name), contract)
            run.task = asyncio.create_task(self._work(identity, run, work))
            return run

    @staticmethod
    def describe_error(error, cancelled):
        if cancelled:
            return error_body("cancelled", "Generation stopped.")
        if isinstance(error, ScopeNotReady):
            return error_body("scope_not_ready", str(error), retryable=error.retryable)
        if isinstance(error, HybridUnavailable):
            code = "hybrid_unverified" if error.cause == "unverified_output" else "hybrid_unavailable"
            return error_body(code, str(error), retryable=error.retryable) | {"diagnostics": error.diagnostics,
                                                                              "cause": error.cause}
        if isinstance(error, TurnChanged):
            return error_body("conflict", str(error))
        if isinstance(error, KeyError):
            return error_body("not_found", "This conversation or its evidence is no longer available.", retryable=False)
        if isinstance(error, ConfigurationError):
            return error_body("hybrid_unavailable", str(error))
        if isinstance(error, ModelError):
            return error_body("provider_unavailable", "The model could not complete this request.")
        if isinstance(error, ValueError):
            return error_body("invalid_request", "The message could not be processed with this scope.", retryable=False)
        return error_body("internal_error", "The backend could not complete this request.")

    def _work_sync(self, identity, question, run, notify, contract):
        project, conversation, request_id = identity
        try:
            with observe_progress(notify):
                saved = Conversations(self.engine).send(
                    project, conversation, question["text"], question["anchor"], run.cancel,
                    cloud=question["cloud"], require_ready=True, request_key=request_id, streaming=True,
                    strict_cloud=True, longer_budget=bool(question.get("longer_budget")))
            # A legacy request may have committed the same key while this stream was waiting.
            with self.store.connect() as db:
                db.execute("""UPDATE conversation_stream_request SET state='complete',error=NULL,updated=CURRENT_TIMESTAMP
                              WHERE conversation=? AND request_key=? AND state='running'""", (conversation, request_id))
            saved["assistant"].pop("evaluation_trace", None)
            return contract(saved), None
        except Exception as error:
            detail = self.describe_error(error, run.cancel.is_set())
            if detail["code"] == "internal_error":
                logging.getLogger(__name__).exception("Conversation stream failed for request %s.", request_id)
            state = "cancelled" if run.cancel.is_set() else "failed"
            with self.store.connect() as db:
                db.execute("""UPDATE conversation_stream_request SET state=?,error=?,updated=CURRENT_TIMESTAMP
                              WHERE conversation=? AND request_key=? AND state='running'""",
                           (state, detail["message"], conversation, request_id))
                if "diagnostics" in detail:
                    db.execute("INSERT OR REPLACE INTO conversation_failure_diagnostics VALUES (?,?,?)",
                               (conversation, request_id, encode(detail["diagnostics"])))
            return None, detail

    async def _work(self, identity, run, work):
        try:
            run.result, run.failed = await asyncio.to_thread(work)
        except Exception:
            logging.getLogger(__name__).exception("Could not finalize conversation request %s.", identity[2])
            run.failed = error_body("internal_error", "The backend could not finalize this request.")
        finally:
            run.done = True
            run.changed.set()
            self.runs.pop(identity, None)

    def stop(self, project, conversation, request_id):
        run = self.runs.get((project, conversation, request_id))
        if run:
            run.cancel.set()

    def dismiss(self, project, conversation, request_id):
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            conversation_row(db, project, conversation)
            if db.execute("""SELECT 1 FROM conversation_stream_request
                             WHERE conversation=? AND request_key=? AND state='running'""",
                          (conversation, request_id)).fetchone():
                raise TurnChanged("This question is still running. Stop it before starting another question.")
            db.execute("""UPDATE conversation_stream_request SET state='dismissed',updated=CURRENT_TIMESTAMP
                          WHERE conversation=? AND request_key=? AND state IN ('failed','cancelled','interrupted')""",
                       (conversation, request_id))

    @staticmethod
    async def events(run, request_id):
        yield packet("accepted", {"request_id": request_id})
        cursor = 0
        while True:
            run.changed.clear()
            while cursor < len(run.progress):
                phase = run.progress[cursor]
                cursor += 1
                yield packet("progress", {"phase": phase, "label": PHASES[phase]})
            if run.done and cursor == len(run.progress):
                break
            try:
                await asyncio.wait_for(run.changed.wait(), timeout=HEARTBEAT_SECONDS)
            except TimeoutError:
                yield packet("heartbeat", {})
        if run.failed:
            yield packet("error", run.failed)
            return
        turn = run.result
        if turn is None:
            yield packet("error", error_body("interrupted", "The response was interrupted."))
            return
        assistant = turn["assistant"]
        for match in re.finditer(r".{1,256}(?:\s|$)|.{1,256}", assistant["answer"], re.S):
            yield packet("answer_delta", {"text": match[0]})
        yield packet("evidence", {"citations": assistant["citations"], "contract": turn["contract"]})
        yield packet("recommendations", {"items": assistant.get("recommendations", [])})
        yield packet("complete", {"turn": turn})
