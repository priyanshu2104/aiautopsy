"""
Re-runs ONLY the eval cases that errored (for example Gemini 503/504 timeouts)
and merges them into eval/results.json.

This is a retry of an infrastructure failure, not tuning: same pipeline, same
prompt, same judge. Nothing else in results.json is touched. A copy of the file
is saved first as eval/results.before_rerun.json.

Run from project root:  python3 scripts/rerun_errored.py
Then:                   python3 scripts/eval_stats.py
"""
import json
import logging
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.WARNING)

from eval.harness import llm_judge, make_judge_client, score_root_cause_match
from src.graph import build_graph, make_initial_state

RESULTS, DATASET = "eval/results.json", "eval/eval_dataset.json"
with open(RESULTS) as f:
    results = json.load(f)
with open(DATASET) as f:
    dataset = {c["case_id"]: c for c in json.load(f)}

errors = results.get("errors", [])
if not errors:
    sys.exit("No errored cases in eval/results.json — nothing to re-run.")

shutil.copy(RESULTS, "eval/results.before_rerun.json")
print(f"Re-running {len(errors)} errored case(s): {[e['case_id'] for e in errors]}")

graph, client = build_graph(), make_judge_client()
still_failing = []

for err in errors:
    cid = err["case_id"]
    case = dataset[cid]
    done = False
    for attempt in range(1, 4):
        try:
            state = graph.invoke(
                make_initial_state(
                    f"models/{case['model']}_rf.pkl",
                    f"data/mispredictions/{case['model']}_wrong.csv",
                    case["model_name"],
                )
            )
            if state.get("error"):
                raise RuntimeError(f"pipeline: {state['error']}")
            report = state.get("report_output") or {}
            if report.get("error"):
                raise RuntimeError(f"reporter: {report['error']}")

            match = score_root_cause_match(
                report.get("root_cause", ""), case["human_root_cause"], client
            )
            judge = llm_judge(report, case["human_root_cause"], client)
            label = {1.0: "MATCH", 0.5: "PARTIAL", 0.0: "NO_MATCH"}[match]

            results["detailed"].append(
                {
                    "case_id": cid,
                    "model": case["model"],
                    "match_score": match,
                    "match_label": label,
                    "judge": judge,
                    "human_root_cause": case["human_root_cause"],
                    "ai_root_cause": report.get("root_cause", ""),
                    "ai_severity": report.get("severity"),
                    "ai_confidence": report.get("confidence"),
                }
            )
            print(f"  {cid}: {label} (attempt {attempt})")
            done = True
            break
        except Exception as e:
            print(f"  {cid}: attempt {attempt} failed — {str(e)[:100]}")
            time.sleep(15)
    if not done:
        still_failing.append(err)
    time.sleep(5)  # Gemini free tier: 15 requests/minute

# keep the summary fields in results.json consistent with `detailed`
scores = [d["match_score"] for d in results["detailed"]]
total = len(dataset)
results["errors"] = still_failing
results["total"] = total
results["full_matches"] = sum(1 for s in scores if s == 1.0)
results["partial_matches"] = sum(1 for s in scores if s == 0.5)
results["precision"] = round(results["full_matches"] / total, 3)
results["partial_precision"] = round(sum(scores) / total, 3)
with open(RESULTS, "w") as f:
    json.dump(results, f, indent=2)

print(f"\nStill failing: {[e['case_id'] for e in still_failing] or 'none'}")
print("Now run: python3 scripts/eval_stats.py")
