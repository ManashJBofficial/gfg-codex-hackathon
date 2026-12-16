"""Provider account failures must stop transmissions even after reopening the database."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import httpx

from backend.config import DATA_ROOT, DEEPSEEK_MODEL, DEEPSEEK_URL, ROOT, Settings
from backend.reasoner import ProviderAccountUnavailable, Reasoner, TemporaryProviderError
from backend.store import Store

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class EvidenceProviderTests(TestCase):
    def test_busy_usage_ledger_fails_closed_before_transmission(self):
        settings = Settings(provider="deepseek", reasoner_model=DEEPSEEK_MODEL,
                            reasoner_url=DEEPSEEK_URL, api_key="mock-key", cloud_enabled=True, timeout=20)
        with TemporaryDirectory(dir=DATA_ROOT) as directory, patch.dict("os.environ", {"VIDEO_ACCEPTANCE_LEDGER": ""}):
            store = Store(Path(directory)/"busy.sqlite3")
            reasoner = Reasoner(settings, store)
            self.addCleanup(reasoner.close)
            with store.connect() as writer, patch.object(reasoner._client, "post") as post:
                writer.execute("BEGIN IMMEDIATE")
                packet = {"messages": [{"role": "user", "content": "synthetic"}], "max_tokens": 10}
                with self.assertRaisesRegex(TemporaryProviderError, "usage database is busy"):
                    reasoner._post(packet, sources=({"id": "fixture"},), modalities={"context"})
                post.assert_not_called()
                writer.rollback()

    def test_account_blocks_after_first_402_and_recovers_on_read_only_check(self):
        settings = Settings(provider="deepseek", reasoner_model=DEEPSEEK_MODEL,
                            reasoner_url=DEEPSEEK_URL, api_key="mock-key", cloud_enabled=True, timeout=20)
        requests = []
        def mock(request):
            requests.append((request.method, request.url.path))
            if request.method == "GET":
                return httpx.Response(200, json={"is_available": True})
            return httpx.Response(402, json={"error":{"message":"Insufficient Balance"}})

        with TemporaryDirectory(dir=DATA_ROOT) as directory, patch.dict("os.environ", {"VIDEO_ACCEPTANCE_LEDGER":""}):
            path=Path(directory)/"account.sqlite3"
            packet={"messages":[{"role":"user","content":"synthetic"}],"max_tokens":10}
            reasoner=Reasoner(settings, Store(path))
            with (patch.object(reasoner,"_client",httpx.Client(transport=httpx.MockTransport(mock))),
                  patch.object(reasoner, "authorize")):
                with self.assertRaises(ProviderAccountUnavailable):
                    reasoner._post(packet, sources=({"id": "fixture"},), modalities={"context"})
                self.assertTrue(reasoner.account_blocked())
            reasoner.close()
            reopened=Reasoner(settings, Store(path))
            with httpx.Client(transport=httpx.MockTransport(mock)) as client, patch.object(reopened,"_client",client):
                with self.assertRaises(ProviderAccountUnavailable):
                    reopened._post(packet, sources=({"id": "fixture"},), modalities={"context"})
                self.assertTrue(reopened.test_connection(True)["account_available"])
                self.assertFalse(reopened.account_blocked())
            reopened.close()
        self.assertEqual(requests,[("POST","/chat/completions"),("GET","/user/balance")])
