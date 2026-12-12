"""Local lexical, dense and hybrid retrieval over the source evidence."""
import json
from pathlib import Path
import re

import numpy as np

from .media import digest, file_hash
from .store import lexical

class Encoder:
    def __init__(self, folder, bge=False):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(folder).resolve(strict=True)
        path = folder / ("model_optimized.onnx" if bge else "model.onnx")
        self.id = digest([file_hash(path), file_hash(folder / "tokenizer.json"), bge, "pool-v1"])
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.names = {item.name for item in self.session.get_inputs()}
        self.bge = bge

    def encode(self, texts, query=False):
        if self.bge and query:
            texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
        items = self.tokenizer.encode_batch(texts)
        arrays = {name: np.asarray([getattr(item, attr) for item in items], dtype=np.int64)
                  for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                     ("token_type_ids", "type_ids"))}
        hidden = self.session.run(None, {key: arrays[key] for key in self.names})[0]
        if hidden.ndim == 2:
            pooled = hidden
        elif self.bge:
            pooled = hidden[:, 0, :]
        else:
            mask = arrays["attention_mask"][..., None]
            pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        return np.asarray(pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12),
                          dtype="<f4")

def embed(con, job, encoder):
    total = 0
    while True:
        batch = con.execute(
            """SELECT e.id,e.text FROM membership m JOIN evidence e ON e.id=m.evidence
            LEFT JOIN embeddings b ON b.evidence=e.id AND b.model=?
            WHERE m.job=? AND e.text<>'' AND b.evidence IS NULL ORDER BY e.id LIMIT 64""",
            (encoder.id, job)).fetchall()
        if not batch:
            return total
        vectors = encoder.encode([row["text"] for row in batch])
        with con:
            con.executemany("INSERT OR IGNORE INTO embeddings VALUES (?,?,?)",
                            ((row["id"], encoder.id, v.tobytes()) for row, v in zip(batch, vectors)))
        total += len(batch)

def dense(con, job, query, encoder, limit):
    vector = encoder.encode([query], query=True)[0]
    rows = con.execute(
        """SELECT e.*,b.vector FROM embeddings b JOIN membership m ON m.evidence=b.evidence
        JOIN evidence e ON e.id=b.evidence WHERE b.model=? AND m.job=?""", (encoder.id, job))
    from heapq import nlargest
    return [row for _, _, row in nlargest(limit, (
        (float(np.frombuffer(row["vector"], dtype="<f4") @ vector), row["id"], row)
        for row in rows))]

def search(con, job, query, *, limit=10, exact=False, encoder=None, mode="lexical"):
    if not con.execute("SELECT 1 FROM jobs WHERE id=?", (job,)).fetchone():
        raise ValueError("Unknown job")
    lexical_rows = lexical(con, job, query, max(20, limit), exact)
    rows = lexical_rows
    if not exact and mode in ("dense", "hybrid"):
        if encoder is None:
            raise ValueError("Dense retrieval requires a local encoder")
        dense_rows = dense(con, job, query, encoder, max(20, limit))
        rows = dense_rows
        if mode == "hybrid":
            scores = {}
            lookup = {}
            for ranking in (lexical_rows, dense_rows):
                for rank, row in enumerate(ranking, 1):
                    lookup[row["id"]] = row
                    scores[row["id"]] = scores.get(row["id"], 0) + 1 / (20 + rank)
            rows = [lookup[key] for key in sorted(scores, key=lambda key: (-scores[key], key))]
    configuration = json.loads(con.execute("SELECT configuration FROM jobs WHERE id=?", (job,)).fetchone()[0])
    indexed = con.execute("SELECT COALESCE(SUM(end-start),0) FROM chunks WHERE job=?", (job,)).fetchone()[0]
    requested = configuration.get("end", 0) - configuration.get("start", 0)
    assets = con.execute("""SELECT a.metadata FROM assets a JOIN jobs j ON a.id=j.asset AND
                           a.revision=j.revision WHERE j.id=?""", (job,)).fetchone()
    asset = json.loads(assets[0])
    result = []
    for row in rows[:limit]:
        candidate = {key: val for key, val in dict(row).items() if key not in ("vector", "score")}
        candidate["details"] = json.loads(candidate["details"])
        candidate["source"] = asset["path"]
        result.append(candidate)
    return {"status": ("exact_transcript_match" if exact and result else
                       "related_evidence" if result else "no_reliable_answer"),
            "indexed_us": indexed, "scope_us": requested,
            "asset_duration_us": asset["duration"], "matches": result}
