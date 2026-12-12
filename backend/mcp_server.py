"""Read-only MCP view over the live application API with explicit recipient/source grants."""
from base64 import b64encode
from collections import OrderedDict
import json
import logging
import os
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Literal
from urllib.parse import urlsplit

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent, ToolAnnotations

from .config import DATA_ROOT, key

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
MODALITIES = {"findings", "context", "frames", "transcripts"}


class DashboardMCP:
    def __init__(self):
        url = os.getenv("VIDEO_MCP_URL", "http://127.0.0.1:8004/api").rstrip("/")
        parsed = urlsplit(url)
        if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1"}
                or parsed.path != "/api" or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError("The MCP adapter requires an HTTP literal-loopback application /api URL.")
        self.client = httpx.Client(base_url=url, trust_env=False, follow_redirects=False,
                                   timeout=httpx.Timeout(20, connect=3))
        self.recipient = os.getenv("VIDEO_MCP_RECIPIENT", "").strip()
        self.grant = Path(os.environ["VIDEO_MCP_GRANT"]).resolve() if os.getenv("VIDEO_MCP_GRANT") else None
        if self.grant and not self.grant.is_relative_to(DATA_ROOT):
            raise ValueError("The recipient grant belongs under runtime/grants or another runtime directory.")
        self.findings = OrderedDict()
        self.guard = Lock()

    def get(self, route, **params):
        response = self.client.get(route, params=params)
        response.raise_for_status()
        return response.json()

    def permissions(self):
        if not self.grant or not self.recipient or not self.grant.is_file():
            return {}
        try:
            grant = json.loads(self.grant.read_text(encoding="utf-8-sig"))
        except (ValueError, OSError):
            return {}
        return grant if isinstance(grant, dict) and grant.get("recipient") == self.recipient else {}

    def allowed_projects(self, grant):
        projects = grant.get("projects", [])
        return [pid for pid in projects[:16] if isinstance(pid, str) and (
            pid == "library" or len(pid) == 32 and all(c in "0123456789abcdef" for c in pid)
        )] if isinstance(projects, list) else []

    def scope(self, scope, video_id, modality=None):
        sources = self.permissions().get("sources", {})
        if not isinstance(sources, dict):
            return []
        permitted = []
        selection = [video_id] if scope == "video" else list(sources)[:8]
        for sid in selection:
            access = sources.get(sid, {})
            if not isinstance(access, dict) or not isinstance(access.get("modalities"), list):
                continue
            allowed = {value for value in access["modalities"] if isinstance(value, str)}
            if not isinstance(sid, str) or len(sid) != 64 or any(c not in "0123456789abcdef" for c in sid):
                continue
            if ((modality not in allowed if modality else not allowed & {"findings", "context"})
                    or not allowed <= MODALITIES or not access.get("fingerprint")):
                continue
            try:
                source = self.get("/sources/" + sid)
            except httpx.HTTPStatusError as error:
                if error.response.status_code == 404:
                    continue
                raise
            if source["fingerprint"] == access["fingerprint"]:
                permitted.append((source, allowed))
        return permitted

    def project_view(self, project_id, sources, *, context=False, limit=8, focus=None):
        if project_id not in self.allowed_projects(self.permissions()) or not sources:
            return None, []
        response = self.client.post(f"/projects/{project_id}/agent-view", json=dict(
            video_ids=[source["id"] for source, _ in sources],
            fingerprints={source["id"]: source["fingerprint"] for source, _ in sources},
            transcript_video_ids=[source["id"] for source, allowed in sources if "transcripts" in allowed],
            context=context, limit=limit, focus=focus))
        if response.status_code == 404:
            return None, []
        response.raise_for_status()
        result = response.json()
        allowed_sources = {item["id"]: item["fingerprint"] for item in result["videos"]}
        valid = [(source, modalities) for source, modalities in sources
                 if allowed_sources.get(source["id"]) == source["fingerprint"]]
        if len(valid) != len(result["videos"]):
            return None, []
        if not valid:
            return None, []
        for video in result["videos"]:
            video.pop("fingerprint")
        return result, valid

    def projects(self):
        sources = self.scope("project", None)
        output = []
        for project_id in self.allowed_projects(self.permissions()):
            result, _ = self.project_view(project_id, sources)
            if result:
                output.append(result["project"] | {"authorized_videos": len(result["videos"])})
        return {"status": "ok", "projects": output} if output else self.denied()

    def videos(self, project_id):
        result, _ = self.project_view(project_id, self.scope("project", None))
        return {"status": "ok", **result} if result else self.denied()

    def handle(self, source, evidence, project_id=None, *, modality="findings"):
        evidence = {row["id"]: row for row in evidence[:12] if "id" in row}
        if not evidence:
            return None
        handle = key(project_id, source["id"], source["fingerprint"], modality, sorted(evidence))[:32]
        with self.guard:
            self.findings[handle] = (source["id"], source["fingerprint"], project_id, modality, evidence)
            self.findings.move_to_end(handle)
            while len(self.findings) > 256:
                self.findings.popitem(last=False)
        return handle

    @staticmethod
    def denied():
        return {"status": "consent_required",
                "message": "This MCP session has no matching recipient, source revision and data-type grant."}

    @staticmethod
    def select_refs(rows, modalities):
        return [row for row in rows[:12] if row.get("kind") not in {"speech", "transcript"} or "transcripts" in modalities]

    @staticmethod
    def chat_blockers(sources):
        blocked = []
        for source, _ in sources:
            readiness = source.get("readiness", {}).get("conversation")
            if readiness is not None and not readiness["ready"]:
                blocked.append(dict(source_id=source["id"], blockers=readiness["blockers"]))
        return blocked

    def search(self, question, scope, video_id, project_id=None, limit=8):
        if not question.strip() or len(question) > 600:
            raise ValueError("Use a question between 1 and 600 characters.")
        sources = self.scope(scope, video_id, "findings")
        if project_id:
            _, sources = self.project_view(project_id, sources)
        if not sources:
            return self.denied()
        results = []
        deadline = monotonic() + 25
        for source, allowed in sources:
            if monotonic() >= deadline:
                break
            reply = self.client.post(f"/sources/{source['id']}/query", json={
                "query": question, "read_only": True, "include_transcripts": "transcripts" in allowed,
                "investigate_visual": False, "reason_over_text": False,
                "expected_fingerprint": source["fingerprint"],
            })
            reply.raise_for_status()
            result = reply.json()
            if result["cache_mode"] in {"structured_overview", "indexed_summary"} or result.get("intent") == "summary":
                blocked = self.chat_blockers(sources)
                if blocked:
                    return {"status": "processing", "blocked": blocked}
            clips = []
            for row in (result["clips"] + result.get("findings", []))[:limit]:
                refs = self.select_refs(row["evidence"] + row.get("boundary_evidence", []), allowed)
                if not refs:
                    continue
                clips.append(dict(finding_id=self.handle(source, refs, project_id), start_us=row["start"], end_us=row["end"],
                                  answer=(row.get("answer") or "")[:900],
                                  verdict=row.get("verdict", result["verdict"]), kind=row.get("kind", "visual_verification"),
                                  evidence_ids=[ref["id"] for ref in refs]))
            if not clips and result.get("citations"):
                clips = self.cited_intervals(source, allowed, result["citations"], project_id, limit)
            results.append(dict(source_id=source["id"], filename=result["filename"], verdict=result["verdict"],
                                answer=result["answer"][:1200], intervals=clips, searched_scope=result.get("searched_scope"),
                                outcome=(result.get("contract") or {}).get("outcome",
                                         "answered" if clips else "insufficient_evidence"), cached=result["cached"]))
        return {"status": "ok", "results": results, "partial": len(results) < len(sources), "timestamp_unit": "us"}

    def cited_intervals(self, source, allowed, citations, project_id, limit):
        intervals = []
        saved = None
        for record in citations[:limit]:
            if "start" not in record or "end" not in record:
                continue
            if record.get("kind") in {"speech", "transcript"}:
                refs = self.select_refs([record], allowed)
            else:
                evidence = record.get("evidence")
                if not evidence:
                    if saved is None:
                        bundle = self.get(f"/sources/{source['id']}/context",
                                          expected_fingerprint=source["fingerprint"])
                        saved = {row["id"]: row["body"].get("evidence", []) for row in bundle["observations"]
                                 if "transcripts" in allowed or not row["body"].get("used_transcript")}
                    evidence = saved.get(record.get("id"), [])
                refs = self.select_refs(evidence, allowed)
            if refs:
                intervals.append(dict(finding_id=self.handle(source, refs, project_id),
                                      start_us=record["start"], end_us=record["end"], verdict="indexed",
                                      kind="saved_context", evidence_ids=[ref["id"] for ref in refs]))
        return intervals

    def context(self, scope, video_id, limit, project_id=None, focus=None):
        sources = self.scope(scope, video_id, "context")
        projected = None
        if project_id:
            scoped, sources = self.project_view(project_id, sources, context=True, limit=limit, focus=focus)
            if scoped and scoped.get("blocked"):
                return {"status": "processing", "blocked": scoped["blocked"]}
            if scoped:
                projected = scoped["context"]
        if not sources:
            return self.denied()
        blocked = self.chat_blockers(sources)
        if blocked:
            return {"status": "processing", "blocked": blocked}
        per_video = max(1, min(limit, 48 // len(sources)))
        output = []
        for source, allowed in sources:
            sid = source["id"]
            bundle = self.get(f"/sources/{sid}/context", expected_fingerprint=source["fingerprint"])
            observations = []
            for item in bundle["observations"][:per_video]:
                body = dict(item["body"])
                if body.get("used_transcript") and "transcripts" not in allowed:
                    continue
                refs = self.select_refs(body.pop("evidence", []), allowed)
                observations.append(dict(id=item["id"], start_us=item["start"], end_us=item["end"],
                                         observation=body, evidence_ids=[ref["id"] for ref in refs],
                                         finding_id=self.handle(source, refs, project_id, modality="context")))
            summary = source["summary"]
            if summary and summary["body"].get("used_transcript") and "transcripts" not in allowed:
                summary = None
            events = []
            if "transcripts" in allowed or not source["coverage"]["transcript_segments"]:
                for row in self.get(f"/sources/{sid}/events", expected_fingerprint=source["fingerprint"])[:per_video]:
                    body = row["body"]
                    refs = self.select_refs(body.get("evidence", []), allowed)
                    events.append(dict(id=row["id"], start_us=row["start"], end_us=row["end"],
                                       answer=body.get("answer"), verdict=body.get("verdict"),
                                       evidence_ids=[ref["id"] for ref in refs],
                                       finding_id=self.handle(source, refs, project_id, modality="context")))
            coverage = dict(source["coverage"])
            if "transcripts" not in allowed:
                coverage.pop("transcript_segments", None)
            output.append(dict(source_id=sid, filename=source["filename"], summary=summary,
                               observations=observations, coverage=coverage,
                               context_status=source["context_status"], related_events=events))
        result = {"status": "ok", "videos": output}
        if projected is not None:
            known = {source["id"]: (source, allowed) for source, allowed in sources}

            def record(item):
                source, allowed = known[item["video_id"]]
                refs = self.select_refs(item["evidence"], allowed)
                return {name: item[name] for name in ("id", "video_id", "kind", "text", "start", "end", "uncertainty")} | {
                    "finding_id": self.handle(source, refs, project_id, modality="context"),
                    "evidence_ids": [ref["id"] for ref in refs]}

            records = [record(item) for item in projected["records"]]
            result["project_context"] = dict(partial=projected["partial"], records=records,
                summary=" ".join(item["text"] for item in records[:3]),
                relationships=[{name: link[name] for name in ("kind", "state", "chronology", "explanation", "uncertainty")}
                               | {"left": record(link["left"]), "right": record(link["right"])}
                               for link in projected["relationships"]])
        return result

    def evidence(self, finding_id, evidence_id, include_image):
        with self.guard:
            found = self.findings.get(finding_id)
        if not found or evidence_id not in found[4]:
            return [TextContent(type="text", text=json.dumps({"status": "unknown_finding"}))]
        sid, fingerprint, project_id, modality, refs = found
        source_access = self.scope("video", sid, modality)
        if project_id:
            _, source_access = self.project_view(project_id, source_access)
        source_access = [entry for entry in source_access if entry[0]["fingerprint"] == fingerprint]
        if not source_access:
            return [TextContent(type="text", text=json.dumps(self.denied()))]
        source, modalities = source_access[0]
        ref = refs[evidence_id]
        speech = ref.get("kind") in {"speech", "transcript"}
        if speech and "transcripts" not in modalities:
            return [TextContent(type="text", text=json.dumps(self.denied()))]
        current = self.client.get(f"/sources/{sid}/evidence/{evidence_id}",
                                  params={"kind": "transcript" if speech else "frame",
                                          "expected_fingerprint": fingerprint})
        if current.status_code == 404:
            return [TextContent(type="text", text=json.dumps({"status": "stale_evidence"}))]
        current.raise_for_status()
        ref = current.json()
        if speech:
            result = dict(status="ok", source_id=sid, filename=source["filename"], evidence_id=evidence_id,
                          start_us=ref["start"], end_us=ref["end"], transcript_excerpt=ref["text"])
        else:
            result = dict(status="ok", source_id=sid, filename=source["filename"], evidence_id=evidence_id,
                          time_us=ref["time"], pts=ref["pts"], time_base=ref["time_base"])
        if include_image and (ref.get("kind") != "frame" or "frames" not in modalities):
            result["image_status"] = "consent_required" if ref.get("kind") == "frame" else "not_image_evidence"
        result["playback"] = f"/api/sources/{sid}/media"
        blocks = [TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]
        if include_image and ref.get("kind") == "frame" and "frames" in modalities:
            response = self.client.get(f"/sources/{sid}/original-frame/{evidence_id}",
                                       params={part: ref[part] for part in ("time", "pts", "time_base")})
            response.raise_for_status()
            blocks.append(ImageContent(type="image", data=b64encode(response.content).decode("ascii"),
                                       mimeType="image/jpeg"))
        return blocks


def server():
    logging.getLogger("httpx").setLevel(logging.WARNING)
    bridge = DashboardMCP()
    mcp = FastMCP("AskYourFootage")

    @mcp.tool(annotations=READ_ONLY)
    def list_projects() -> dict:
        """List projects explicitly authorized for this MCP recipient."""
        return bridge.projects()

    @mcp.tool(annotations=READ_ONLY)
    def list_videos(project_id: str) -> dict:
        """List authorized videos and indexing coverage in a project."""
        return bridge.videos(project_id)

    @mcp.tool(annotations=READ_ONLY)
    def search_moments(question: str, scope: Literal["video", "project"] = "project",
                       video_id: str | None = None, project_id: str | None = None, limit: int = 8) -> dict:
        """Investigate a natural-language question in authorized indexed footage."""
        return bridge.search(question, scope, video_id, project_id, min(12, max(1, limit)))

    @mcp.tool(annotations=READ_ONLY, structured_output=False)
    def get_evidence(finding_id: str, evidence_id: str,
                     include_image: bool = False) -> list[TextContent | ImageContent]:
        """Read a finding's native timestamp and, with separate permission, its original image."""
        return bridge.evidence(finding_id, evidence_id, include_image)

    @mcp.tool(annotations=READ_ONLY)
    def get_context(scope: Literal["video", "project"] = "project", video_id: str | None = None,
                    limit: int = 8, project_id: str | None = None, focus_video_id: str | None = None,
                    focus_start_us: int | None = None, focus_end_us: int | None = None) -> dict:
        """Read authorized summaries, observations, coverage, and related verified events."""
        focus = None
        if any(value is not None for value in (focus_video_id, focus_start_us, focus_end_us)):
            if not project_id or not focus_video_id or focus_start_us is None or focus_end_us is None:
                raise ValueError("Provide a project and both timestamps for a relationship focus.")
            focus = dict(video_id=focus_video_id, start=focus_start_us, end=focus_end_us)
        return bridge.context(scope, video_id, min(20, max(1, limit)), project_id, focus)

    return mcp


if __name__ == "__main__":
    server().run(transport="stdio")
