"""Bounded comparison on the dashboard's existing 16-second audio fixture."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import json
import os
from pathlib import Path
from difflib import SequenceMatcher
import subprocess
import sys
from time import perf_counter

from backend.config import DATA_ROOT, ROOT, US, load_research


def run(mode):
    load_research()
    from src.clock_audio import audio_windows
    from src.media import probe
    from src.speech import Recognizer
    from backend.audio_processing import SpeechProcessor, track_candidates, window_signals

    model = Path(os.environ["VIDEO_WHISPER_DIR"])
    if not all((model / name).is_file() for name in ("model.bin", "config.json", "tokenizer.json")):
        raise SystemExit("VIDEO_WHISPER_DIR must point to the existing offline Whisper snapshot.")
    asset = probe(DATA_ROOT / "eval-audio.mp4")
    end_at = min(asset.duration, 60 * US)
    order = [row["index"] for row in asset.streams if row["codec_type"] == "audio"]
    started = perf_counter()
    decode_total = vad_total = model_total = inference_total = submitted = input_total = 0.0
    rows = []
    modes = {}
    recognizer = None
    processor = SpeechProcessor(model, batch=mode == "optimized")
    step = (30 if mode == "old" else 60) * US
    for block in range(0, end_at, step):
        block_end = min(block + step, end_at)
        since = perf_counter()
        signals = audio_windows(asset, block, block_end, order)
        decode_total += perf_counter() - since
        for start in range(block, block_end, 30 * US):
            end = min(start + 30 * US, end_at)
            pieces = window_signals(signals, start - block, end - start)
            if mode == "old":
                from hashlib import sha256

                seen = set()
                for track, (signal, mask) in pieces.items():
                    digest = sha256(signal.tobytes()).digest()
                    if digest in seen or not mask.any() or max(abs(signal)) < .0001:
                        continue
                    seen.add(digest)
                    if recognizer is None:
                        since = perf_counter()
                        recognizer = Recognizer(model, "auto", 2)
                        model_total += perf_counter() - since
                        transcribe = recognizer.model.transcribe

                        def measure_asr(*args, **kwargs):
                            nonlocal submitted
                            segments, info = transcribe(*args, **kwargs)
                            submitted += info.duration_after_vad
                            return segments, info

                        recognizer.model.transcribe = measure_asr
                    since = perf_counter()
                    rows.extend(recognizer.rows(asset, track, signal, start, end, None))
                    inference_total += perf_counter() - since
                    input_total += len(signal) / 16000
            else:
                for track, spans, _, _, vad in track_candidates(pieces, order, deduplicate=False):
                    vad_total += vad
                    if not spans:
                        continue
                    found, metrics = processor.recognize(asset, track, pieces[track][0], spans, start, end)
                    modes[track] = {key: metrics[key] for key in ("mode", "batch_size", "fallback")}
                    rows.extend(found)
                    model_total += metrics["model_seconds"]
                    inference_total += metrics["inference_seconds"]
                    submitted += metrics["submitted_seconds"]
                    input_total += metrics["submitted_seconds"]
    used = recognizer or processor.recognizer
    print(json.dumps(dict(source_seconds=end_at / US, wall=perf_counter()-started, decode=decode_total,
                          vad=vad_total, load=model_total, inference=inference_total, submitted=submitted,
                          input_before_internal_vad=input_total,
                          device=used.device if used else None, modes=modes,
                          rows=[[row[4], row[5], row[6], row[7]] for row in rows])))


def main():
    results = {}
    transcripts = {}
    for mode in ("old", "compact", "optimized"):
        worker = subprocess.run([sys.executable, "-B", "-m", "scripts.audio_performance", mode],
                                capture_output=True, text=True, timeout=60, check=True)
        result = json.loads(worker.stdout.splitlines()[-1])
        rows = result.pop("rows")
        transcripts[mode] = {track: " ".join(row[3] for row in rows if row[0] == track).casefold().split()
                             for track in {row[0] for row in rows}}
        results[mode] = result | {"segments": len(rows), "words": sum(map(len, transcripts[mode].values()))}
    print(json.dumps(results | {"normalized_word_sequence_agreement_by_track": {
        mode: {track: round(SequenceMatcher(None, transcripts["old"].get(track, []),
                                          transcripts[mode].get(track, [])).ratio(), 3)
               for track in sorted(transcripts["old"].keys() | transcripts[mode].keys())}
        for mode in ("compact", "optimized")
    }}, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] in (["old"], ["compact"], ["optimized"]):
        run(sys.argv[1])
    else:
        main()
