import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from backend.acceptance_budget import AcceptanceBudget
from backend.config import DATA_ROOT, DEEPSEEK_MODEL, DEEPSEEK_URL, ROOT
from backend.provider_usage import ProviderBudgetExhausted
from backend.reasoner import ProviderAccountUnavailable

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class AcceptanceAccountingTests(TestCase):
    def test_accounting_only_preserves_history_and_restrictions(self):
        with TemporaryDirectory(dir=DATA_ROOT) as directory:
            path = Path(directory) / "ledger.sqlite3"
            settings = SimpleNamespace(provider="deepseek", reasoner_url=DEEPSEEK_URL,
                                       reasoner_model=DEEPSEEK_MODEL)
            guarded = AcceptanceBudget(path, settings)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("INSERT INTO attempt(input_reserve, output_reserve, frames) VALUES (3000000, 100, 0)")
            request = dict(messages=[dict(content="test")], max_tokens=100)
            with self.assertRaises(ProviderBudgetExhausted):
                guarded.reserve(request)

            accounting = AcceptanceBudget(path, settings, enforce_limits=False)
            identifier = accounting.reserve(request)
            self.assertEqual(identifier, 2)
            accounting.finish(identifier, None)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT id, finished FROM attempt ORDER BY id").fetchall(),
                                 [(1, 0), (2, 1)])

            remote_image = dict(type="image_url", image_url=dict(url="https://example.com/image.jpg"))
            with self.assertRaises(ProviderBudgetExhausted):
                accounting.reserve(request | dict(messages=[dict(content=[remote_image])]))
            with self.assertRaises(ProviderBudgetExhausted):
                accounting.reserve(request | dict(tools=[dict(type="tool")]))
            accounting.set_blocked(True)
            with self.assertRaises(ProviderAccountUnavailable):
                accounting.reserve(request)
