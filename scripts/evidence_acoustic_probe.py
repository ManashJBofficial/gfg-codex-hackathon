"""Evaluate local acoustic candidate generation without changing indexes or sending audio."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import onnxruntime as ort

from backend.config import MODEL_ROOT, ROOT, US
from backend.media import assert_original
from backend.store import db_asset
from scripts.evaluate_visual_freeze import ReadOnly
from scripts.video_reliability_http import WORK
from src.clock_audio import audio_windows

MODEL = Path(os.getenv(
    "VIDEO_YAMNET_MODEL",
    str(MODEL_ROOT / "yamnet/models--audiomagic--yamnet-onnx/snapshots/"
        "f25b741c2f0bdc6d7e6db24b5fddda23347dbafd"),
))
LABELS = ("Speech", "Silence", "Laughter", "Chuckle, chortle", "Applause", "Clapping")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    dest=args.output.resolve()
    if not dest.is_relative_to(WORK):
        cli.error("Use a reliability workspace output.")
    store=ReadOnly(WORK/"roundtable.sqlite3")
    with store.connect() as db:
        source=dict(db.execute("SELECT * FROM source").fetchone())
    assert_original(source)
    asset=db_asset(source)
    track=next(row["index"] for row in json.loads(source["streams"]) if row["codec_type"]=="audio")
    setup=perf_counter()
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    options.inter_op_num_threads=1
    session=ort.InferenceSession(str(MODEL/"yamnet.onnx"),sess_options=options,providers=["CPUExecutionProvider"])
    with (MODEL/"yamnet_class_map.csv").open(encoding="utf-8",newline="") as f:
        labels=[row["display_name"] for row in csv.DictReader(f)]
    startup=perf_counter()-setup
    results=[]
    started,cpu=perf_counter(),process_time()
    for name, start, end in (("known_silence",None,None),("speech_excerpt",253.9,263),
                             ("visual_expression_excerpt",2236,2246),("later_close",3507,3517)):
        began=perf_counter()
        if start is None:
            pcm,covered=np.zeros(16000*5,dtype=np.float32), None
        else:
            pcm,mask=audio_windows(asset,round(start*US),round(end*US),[track])[track]
            covered=float(mask.mean())
        decoded=perf_counter()-began
        started_model=perf_counter()
        scores=session.run(None,{session.get_inputs()[0].name:pcm})[0]
        model_s=perf_counter()-started_model
        scores_by_label={}
        for label in LABELS:
            series=scores[:,labels.index(label)]
            best=int(np.argmax(series))
            scores_by_label[label]={"peak":float(series[best]),"offset_s":round(best*.48,3)}
        results.append(dict(name=name,start_s=start,end_s=end,audio_s=len(pcm)/16000,
                            track=track if start is not None else None,coverage=covered,
                            decode_s=round(decoded,3),inference_s=round(model_s,3),patches=len(scores),
                            classifications=scores_by_label,independent_label=("silence" if start is None
                                                                               else "audio_unreviewed")))
    payload=dict(model="audiomagic/yamnet-onnx:f25b741",device="CPU",startup_s=round(startup,3),
                 processing_s=round(perf_counter()-started,3),cpu_seconds=round(process_time()-cpu,3),
                 results=results, interpretation="Timestamped candidates only. No measured real-event precision or recall.")
    with dest.open("x",encoding="utf-8") as out:
        json.dump(payload,out,indent=2)
    print(dest)


if __name__=="__main__":
    main()
