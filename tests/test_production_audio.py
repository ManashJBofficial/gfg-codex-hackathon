import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from backend import audio_index
from backend.audio_processing import RATE, SpeechProcessor, activity, track_candidates, window_signals
from backend.config import DATA_ROOT, ROOT, Settings, US
from backend.context import audio_pass
from backend.store import Store
from src.media import Asset
from src.store import record

DATA_ROOT.mkdir(parents=True, exist_ok=True)


def spans(signal, mask):
    samples = np.flatnonzero((signal != 0) & mask)
    return [{"start": int(samples[0]), "end": int(samples[-1]) + 1}] if samples.size else []


class ProductionAudioTests(unittest.TestCase):
    def test_track_order_override_duplicate_overlap_and_unique_speech(self):
        metadata = [{"index": i, "codec_type": "audio", "tags": {"title": title}}
                    for i, title in enumerate(("", "Microphone", "", ""), 1)]
        source = {"streams": json.dumps(metadata)}
        self.assertEqual(audio_index.matching_tracks(source, None), [2, 1, 3, 4])
        self.assertEqual(audio_index.matching_tracks(source, [4, 1, 4]), [4, 1])
        x = np.zeros(RATE * 2, dtype=np.float32)
        x[:RATE] = np.sin(np.arange(RATE) / 19) * .002  # Quiet isolated speech stand-in.
        mixed = x.copy()
        mixed[RATE:] = .004  # Distinct content must prevent a match.
        mask = np.ones(len(x), dtype=bool)
        signals = {2: (x, mask), 1: (x.copy(), mask), 3: (mixed, mask), 4: (np.zeros_like(x), mask)}
        with patch("backend.audio_processing.activity", side_effect=spans):
            decisions = list(track_candidates(signals, [2, 1, 3, 4], deduplicate=True))
            override = list(track_candidates(signals, [2, 1], deduplicate=False))
        self.assertEqual([row[2] for row in decisions], [None, 2, None, None])
        self.assertEqual(decisions[2][3], [2])
        self.assertEqual(override[1][2], None)
        self.assertEqual(activity(signals[4][0], mask), [])
        self.assertEqual(activity(x, np.zeros_like(mask)), [])
        self.assertTrue(audio_index.exact_mix(x + mixed, mask, signals, [2, 3]))
        self.assertFalse(audio_index.exact_mix(mixed, mask, signals, [2, 3]))

    def test_compact_segments_and_words_restore_both_sides_of_gap(self):
        from faster_whisper.transcribe import Segment, Word

        def segment(at):
            return Segment(1, 0, at, at + .4, "speech", [], -.1, 1, .1,
                           [Word(at + .1, at + .3, "speech", .99)], 0)

        class Model:
            def transcribe(self, audio, **options):
                assert len(audio) == 2 * RATE
                assert options["language"] is None and options["task"] == "transcribe"
                return iter((segment(.2), segment(1.2))), SimpleNamespace(language="es", language_probability=.9)

        processor = SpeechProcessor(Path("."))
        processor.recognizer = SimpleNamespace(model=Model(), device="cpu")
        asset = Asset("fixture", "version", "", US * 4, 60 * US, [])
        chunks = [dict(start=RATE, end=2 * RATE), dict(start=5 * RATE, end=6 * RATE)]
        rows, mode = processor.infer(asset, 1, np.ones(30 * RATE, dtype=np.float32), chunks, 30 * US, 60 * US)
        self.assertEqual(mode, "compact")
        self.assertEqual([(row[5], row[6]) for row in rows], [(31_300_000, 31_500_000), (35_300_000, 35_500_000)])
        details = json.loads(rows[1][8])
        self.assertEqual(details["language"], "es")
        self.assertEqual(details["words"][0]["start"], 35_300_000)

    def test_silent_video_and_completed_audio_do_not_touch_models(self):
        store = SimpleNamespace(update=unittest.mock.Mock())
        source = {"id": "silent", "streams": '[{"index":0,"codec_type":"video"}]', "audio_status": "pending"}
        audio_index.transcribe(store, source, Settings(), lambda: False)
        store.update.assert_called_once_with("silent", audio_status="silent", audio_error=None)
        with patch.object(audio_index, "transcribe") as transcribe:
            audio_pass(store, source | {"audio_status": "complete"}, Settings(), lambda: False)
            transcribe.assert_not_called()

    def test_decoder_restores_stream_offset_and_resampling(self):
        import av
        from src.clock_audio import ClockTrack

        clock = ClockTrack(48_000, 2 * US, 30 * US, 31 * US, 0)
        signal = np.zeros((1, 12_000), dtype=np.float32)
        signal[0, 2400] = 1
        frame = av.AudioFrame.from_ndarray(signal, format="fltp", layout="mono")
        frame.sample_rate = 48_000
        frame.time_base = Fraction(1, 48_000)
        frame.pts = 32 * 48_000 + 12_000
        clock.add(frame)
        pcm, mask = clock.output()
        self.assertFalse(mask[:RATE // 4].any())
        self.assertTrue(mask[RATE // 4:RATE // 2].all())
        self.assertFalse(mask[RATE // 2:].any())
        self.assertAlmostEqual(int(np.argmax(np.abs(pcm))) / RATE, .3, delta=1 / RATE)

    def test_adjacent_checkpoints_share_a_block_without_repeating_samples(self):
        pcm = np.arange(60 * RATE, dtype=np.float32)
        block = {1: (pcm, np.ones(len(pcm), dtype=bool))}
        earlier = window_signals(block, 0, 30 * US)[1][0]
        later = window_signals(block, 30 * US, 30 * US)[1][0]
        self.assertTrue(np.shares_memory(earlier, pcm))
        self.assertTrue(np.shares_memory(later, pcm))
        self.assertEqual(earlier[-1] + 1, later[0])
        np.testing.assert_array_equal(np.concatenate((earlier, later)), pcm)

    def test_cuda_initialization_failure_falls_back_to_cpu(self):
        from src.speech import Recognizer

        def load_model(path, *, device, **options):
            register.assert_called_once()
            if device == "cuda":
                raise RuntimeError("CUDA DLL unavailable")
            return SimpleNamespace(transcribe=lambda *args, **kwargs: (iter(()), None))

        with patch("src.speech.configure_cuda_libraries") as register, \
                patch("faster_whisper.WhisperModel", side_effect=load_model):
            recognizer = Recognizer(Path("."), "auto", 2)
        self.assertEqual(recognizer.device, "cpu")
        self.assertEqual(recognizer.attempts, [
            {"device": "cuda", "ok": False, "error": "CUDA DLL unavailable"},
            {"device": "cpu", "ok": True},
        ])

    def test_cuda_failure_uses_legacy_cpu_once(self):
        signal = np.ones(RATE, dtype=np.float32)
        asset = Asset("fixture", "version", "", 0, US, [])
        processor = SpeechProcessor(Path("."))
        processor.recognizer = SimpleNamespace(device="cuda")

        def load_cpu(device):
            self.assertEqual(device, "cpu")
            self.assertIsNone(processor.recognizer)
            processor.recognizer = SimpleNamespace(device="cpu", rows=lambda *args, **kwargs: iter(()))
            return 0

        with (patch.object(processor, "infer", side_effect=RuntimeError("CUDA fixture")) as infer,
              patch.object(processor, "load", side_effect=load_cpu) as load):
            rows, metrics = processor.recognize(asset, 1, signal, [dict(start=0, end=RATE)], 0, US)
        self.assertEqual(rows, [])
        self.assertEqual(metrics["device"], "cpu")
        self.assertEqual(metrics["mode"], "legacy_fallback")
        infer.assert_called_once()
        load.assert_called_once_with("cpu")

    def test_checkpoint_resume_keeps_prior_rows_and_playable_source_bounds(self):
        with TemporaryDirectory(dir=DATA_ROOT, prefix="audio-test-") as temp:
            root = Path(temp)
            for name in ("model.bin", "config.json", "tokenizer.json"):
                (root / name).touch()
            store = Store(root / "audio.sqlite3")
            metadata = [{"index": i, "codec_type": "audio"} for i in (1, 2, 3)]
            with store.connect() as db:
                db.execute("""INSERT INTO source(id,path,fingerprint,size,mtime_ns,origin,duration,
                              streams,video_stream,visual_version,encoder) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                           ("fixture", "fixture", "revision", 0, 0, 2*US, 60*US, json.dumps(metadata), 0, "", ""))

            def decode(asset, start, end, selected):
                n = round((end - start) * RATE / US)
                return {track: (np.full(n, float(track != 3), dtype=np.float32),
                                np.ones(n, dtype=bool)) for track in selected}

            devices = []

            def processor(model, *, batch, device, **options):
                selected = "cpu" if device == "cpu" else "cuda"
                devices.append(selected)

                def recognize(asset, track, signal, speech, start, end):
                    return [record(asset, "speech", track, start + US, start + 2*US, "sample speech",
                                   {"device": selected})], {"fallback": None, "device": selected}

                return SimpleNamespace(recognize=recognize, recognizer=None, close=lambda: None)

            def embedding(texts):
                return np.ones((len(texts), 3), dtype="<f4")

            options = Settings(whisper=root)
            with (patch("src.clock_audio.audio_windows", side_effect=decode) as decoder,
                  patch("backend.audio_processing.activity", side_effect=spans),
                  patch.object(audio_index, "assert_original"),
                  patch.object(audio_index, "SpeechProcessor", side_effect=processor),
                  patch.object(audio_index, "encoder", return_value=SimpleNamespace(id="fixture", encode=embedding))):
                audio_index.transcribe(store, store.source("fixture"), Settings(whisper=root, audio_device="cpu"),
                                       lambda: False, limit=30)
                with store.connect() as db:
                    original = tuple(db.execute("SELECT id,details FROM transcript").fetchone())
                audio_index.transcribe(store, store.source("fixture"), options, lambda: False)
                audio_index.transcribe(store, store.source("fixture"), options, lambda: False)
            self.assertEqual(devices, ["cpu", "cuda"])
            self.assertEqual([(c.args[1], c.args[2]) for c in decoder.call_args_list],
                             [(0, 30*US), (30*US, 60*US)])
            state = audio_index.audio_state(store, store.source("fixture"))
            self.assertEqual(state["status"], "complete")
            self.assertEqual(state["track_decisions"], {"transcribed": 2, "duplicate": 2, "silent": 2})
            with store.connect() as db:
                self.assertEqual([tuple(row) for row in db.execute("SELECT start,end FROM transcript ORDER BY start")],
                                 [(US, 2*US), (31*US, 32*US)])
                self.assertEqual(tuple(db.execute("SELECT id,details FROM transcript ORDER BY start").fetchone()),
                                 original)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM transcript_embedding").fetchone()[0], 2)


if __name__ == "__main__":
    unittest.main()
