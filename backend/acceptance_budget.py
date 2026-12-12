"""Optional shared spending guard for authorized real HTTP acceptance runs."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3

from .config import DATA_ROOT, DEEPSEEK_MODEL, DEEPSEEK_URL
from .provider_usage import ProviderBudgetExhausted


class AcceptanceBudget:
    def __init__(self, filename, settings, enforce_limits=True):
        self.enforce_limits = enforce_limits
        self.path = Path(filename).resolve()
        if not self.path.is_relative_to(DATA_ROOT):
            raise ValueError("The acceptance ledger belongs under runtime/.")
        if (settings.provider, settings.reasoner_url, settings.reasoner_model) != (
                "deepseek", DEEPSEEK_URL, DEEPSEEK_MODEL):
            raise ValueError("The acceptance budget is priced only for official DeepSeek Flash.")
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS attempt (
                id INTEGER PRIMARY KEY, input_reserve INTEGER, output_reserve INTEGER,
                input_actual INTEGER, output_actual INTEGER, frames INTEGER,
                http INTEGER, finished INTEGER NOT NULL DEFAULT 0)""")

            db.execute("CREATE TABLE IF NOT EXISTS provider_account (id INTEGER PRIMARY KEY, blocked INTEGER NOT NULL)")
            db.execute("""INSERT OR IGNORE INTO provider_account VALUES (1, COALESCE(
                (SELECT http=402 FROM attempt WHERE http IN (200,402) ORDER BY id DESC LIMIT 1),0))""")

    def blocked(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            return bool(db.execute("SELECT blocked FROM provider_account WHERE id=1").fetchone()[0])

    def set_blocked(self, blocked):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("UPDATE provider_account SET blocked=? WHERE id=1", (blocked,))

    def reserve(self, data):
        messages = data["messages"]
        images = [part["image_url"]["url"] for msg in messages if isinstance(msg["content"], list)
                  for part in msg["content"] if part["type"] == "image_url"]
        if data.get("tools") or any(not url.startswith("data:image/jpeg;base64,") for url in images):
            raise ProviderBudgetExhausted("Acceptance permits indexed text and inline sampled JPEGs only.")
        # Byte-based text allowance and a separate conservative allowance per image.
        estimated_input = len(json.dumps(data, ensure_ascii=False).encode()) - sum(map(len, images)) + 8192 + 16384*len(images)
        estimated_output = data["max_tokens"]
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT blocked FROM provider_account WHERE id=1").fetchone()[0]:
                from .reasoner import ProviderAccountUnavailable
                raise ProviderAccountUnavailable()
            if self.enforce_limits:
                count, inputs, outputs = db.execute("""SELECT count(*),
                COALESCE(sum(COALESCE(input_actual,input_reserve)),0),
                COALESCE(sum(COALESCE(output_actual,output_reserve)),0) FROM attempt""").fetchone()
                inputs += estimated_input
                outputs += estimated_output
                if count >= 600 or inputs > 3_000_000 or outputs > 300_000 or 3*inputs + 12*outputs > 50_000_000:
                    raise ProviderBudgetExhausted("The shared acceptance budget would be exceeded before sending this request.")
            return db.execute("INSERT INTO attempt(input_reserve,output_reserve,frames) VALUES(?,?,?)",
                              (estimated_input, estimated_output, len(images))).lastrowid

    def finish(self, identifier, response, *, sent=True):
        try:
            usage = response.json().get("usage") or {} if response is not None else {}
            inputs = usage.get("prompt_tokens")
            outputs = usage.get("completion_tokens")
        except (ValueError, AttributeError):
            inputs = outputs = None
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            if not sent:
                db.execute("DELETE FROM attempt WHERE id=?", (identifier,))
                return
            db.execute("""UPDATE attempt SET input_actual=?,output_actual=?,http=?,finished=1 WHERE id=?""",
                       (inputs if type(inputs) is int and inputs >= 0 else None,
                        outputs if type(outputs) is int and outputs >= 0 else None,
                        response.status_code if response is not None else None, identifier))
