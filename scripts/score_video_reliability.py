"""Score saved HTTP runs using independent case assessments supplied separately."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path
import sqlite3
from statistics import median

from scripts.video_reliability_http import WORK
PASS_GRADES = {"correct", "correct_clarification", "correct_abstention"}


def grouped(rows):
    turns = [row["assessment"] in PASS_GRADES for row in rows]
    cases = defaultdict(list)
    categories = defaultdict(list)
    for row, passed in zip(rows, turns):
        cases[row["case"]].append(passed)
        categories[row["category"]].append(passed)
    return dict(turns=dict(correct=sum(turns), total=len(turns)),
                cases=dict(correct=sum(all(values) for values in cases.values()), total=len(cases)),
                categories={name:dict(correct=sum(values),total=len(values)) for name,values in categories.items()})


def assess(review):
    grades, categories, latencies = Counter(), defaultdict(Counter), []
    cases, citations = [], []
    for run, case, turn, category, grade, reason in review:
        lines = (WORK/run/"responses.jsonl").read_text(encoding="utf-8").splitlines()
        result = next(row for line in lines if (row:=json.loads(line))["case"]==case and row["turn"]==turn)
        grades[grade]+=1
        categories[category][grade]+=1
        latencies.append(result["latency_s"])
        citations.extend(result["citations"])
        runtime=json.loads((WORK/run/"runtime.json").read_text(encoding="utf-8"))
        database=Path(runtime["database"])
        # The generated synthetic recording lives in a per-run ingestion database.
        dataset="synthetic" if database.name=="ingestion.sqlite3" and database.parent.name.startswith("fresh-") else "real"
        cases.append(dict(case=case, turn=turn, run=run, category=category, assessment=grade, basis=reason,
                          dataset=dataset))
    grades_pass = PASS_GRADES
    passed = sum(grades[k] for k in grades_pass)
    answerable = [row for row in cases if row["category"]!="ambiguity" and row["assessment"] not in
                  {"correct_abstention","unsupported_capability"}]
    with sqlite3.connect(WORK/"provider-budget.sqlite3") as db:
        attempts, inputs, outputs, frames = db.execute("""SELECT count(*),
            sum(COALESCE(input_actual,input_reserve)),sum(COALESCE(output_actual,output_reserve)),
            sum(frames) FROM attempt""").fetchone()
    return dict(total=len(cases), correct=passed, outcomes=dict(grades),
        development={scope:grouped([row for row in cases if scope=="combined" or row["dataset"]==scope])
                     for scope in ("real","synthetic","combined")},
        answerable=dict(correct=sum(row["assessment"]=="correct" for row in answerable),total=len(answerable)),
        categories={key:dict(scored=sum(value.values()),correct=sum(value[k] for k in grades_pass),
                             outcomes=dict(value)) for key,value in categories.items()},
        latency_s=dict(median=median(latencies),p95=sorted(latencies)[ceil(.95*len(latencies))-1],max=max(latencies)),
        playback=dict(intervals=len(citations), failures=sum(not row["interval_valid"] or row.get("range_status")!=206
                      for row in citations), references=sum(len(row["item"]["evidence_ids"]) for row in citations),
                      unresolved=sum(len(row["item"]["evidence_ids"])-len(row["resolved"]) for row in citations)),
        cumulative_provider=dict(attempts=attempts, accounted_input_tokens=inputs,accounted_output_tokens=outputs,
                                 sampled_frames=frames,uncached_peak_usd=round((inputs*.30+outputs*1.20)/1_000_000,6)),
        cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("review",type=Path)
    p.add_argument("--output", type=Path, default=WORK/"development-score.json")
    args=p.parse_args()
    result=assess(json.loads(args.review.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="cases"},indent=2))
