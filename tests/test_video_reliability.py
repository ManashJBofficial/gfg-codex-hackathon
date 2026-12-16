from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from backend.config import DATA_ROOT, ROOT, US
from backend.acceptance_budget import AcceptanceBudget
from backend.config import DEEPSEEK_MODEL, DEEPSEEK_URL, Settings
from backend.conversational import local_plan, playable_rows, temporal_records
from backend.provider_usage import ProviderBudgetExhausted
from backend.store import Store
from backend.screen_text import near_phrase

DATA_ROOT.mkdir(parents=True, exist_ok=True)


class VideoReliabilityTests(unittest.TestCase):
    def test_acceptance_refuses_when_shared_request_limit_is_reached(self):
        import sqlite3
        from contextlib import closing

        with TemporaryDirectory(dir=DATA_ROOT) as directory:
            path=Path(directory)/"budget.sqlite3"
            settings=Settings(provider="deepseek",reasoner_model=DEEPSEEK_MODEL,reasoner_url=DEEPSEEK_URL,timeout=30)
            budget=AcceptanceBudget(path,settings)
            with closing(sqlite3.connect(path)) as db, db:
                db.executemany("INSERT INTO attempt(input_reserve,output_reserve,frames) VALUES(1,1,0)",
                               [() for _ in range(600)])
            with self.assertRaises(ProviderBudgetExhausted):
                budget.reserve(dict(messages=[{"role":"user","content":"synthetic"}],max_tokens=10))
    def test_natural_language_plans_keep_required_regions_and_targets(self):
        pair = local_plan("How does the discussion change between the opening and the final ten minutes?")
        self.assertEqual([(row["part"],row["span_seconds"]) for row in pair], [("beginning",120),("ending",600)])
        self.assertEqual(local_plan("Did she eventually succeed?")[0]["tool"],"clarify")
        self.assertEqual(local_plan("Where can I hear off-camera applause?")[0]["tool"],"acoustic_event")
        self.assertEqual(local_plan("What is written on the screen at about 2:15?")[0]["seconds"],135)
        self.assertEqual(local_plan("Did she eventually succeed?",focus={"video_id":"s"})[0]["tool"],"relationships")
        self.assertEqual(local_plan("Find people visibly react to what she said.")[0]["tool"],"reactions")
        special=local_plan("Which recording shows the tower, and which shows a bay?")[0]
        self.assertEqual(special["targets"],["the tower","a bay"])

    def test_targeted_clock_and_typo_retrieval(self):
        timed = local_plan("Compare what I see at 1:30 with around 56:00.")
        self.assertEqual([row["seconds"] for row in timed], [90, 3360])
        self.assertEqual(local_plan("Give me a guide to the range of topics in the discussion.")[0]["tool"], "overview")
        pair = local_plan("How do the topics differ in the first 30 seconds and final minute?")
        self.assertEqual([row["span_seconds"] for row in pair], [30, 60])
        self.assertEqual(near_phrase("library slgn", ["find", "the", "library", "sign"]), "library sign")
        self.assertFalse(near_phrase("library slgn", ["where", "is", "the", "nearest", "station"]))

    def test_straddling_asr_segment_is_clipped_to_the_words_in_scope(self):
        with TemporaryDirectory(dir=DATA_ROOT) as directory:
            store=Store(Path(directory)/"case.sqlite3")
            source={"id":"s","duration":20*US,"context_version":""}
            with store.connect() as db:
                db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,streams,
                    video_stream,visual_version,encoder) VALUES ('s','f','fp',1,0,0,?,'[]',0,'v1','mock')""",(20*US,))
                db.execute("""INSERT INTO transcript VALUES ('t','s',1,?,?,'old new words',
                    '{"words":[{"start":7000000,"end":8000000,"text":" old"},'
                    ||'{"start":10000000,"end":11000000,"text":" new"},'
                    ||'{"start":11000000,"end":12000000,"text":" words"}]}')""",(7*US,12*US))
            rows=temporal_records(store,source,(10*US,15*US),True,slice_words=True)
            self.assertEqual(rows[0]["answer"],"new words")
            found=playable_rows(store,rows,{"s":source},True)
            self.assertEqual((found[0]["start"],found[0]["end"],found[0]["evidence"][0]["id"]),
                             (10*US,12*US,"t"))


if __name__=="__main__":
    unittest.main()
