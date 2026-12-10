"""
Runs the full 3-agent pipeline on each demo model and saves the results to
demo/demo_results.json. Commit that file — the API loads it at startup.

Run from project root: python3 scripts/generate_demo_data.py

To add more demo models later (Week 7), just add rows to DEMOS and re-run.
"""
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.WARNING)

from src.graph import build_graph, make_initial_state

DEMOS = [
    (
        "demo-fraud",
        "Credit Card Fraud Detector",
        "models/fraud_rf.pkl",
        "data/mispredictions/fraud_wrong.csv",
    ),
    (
        "demo-churn",
        "Telco Customer Churn Predictor",
        "models/churn_rf.pkl",
        "data/mispredictions/churn_wrong.csv",
    ),
    (
        "demo-loan",
        "Credit Risk Loan Classifier",
        "models/loan_rf.pkl",
        "data/mispredictions/loan_wrong.csv",
    ),
]

os.makedirs("demo", exist_ok=True)
graph = build_graph()
results = {}

for job_id, name, model_path, csv_path in DEMOS:
    print(f"\n{name}")
    job = None

    for attempt in range(1, 4):
        t0 = time.time()
        state = graph.invoke(make_initial_state(model_path, csv_path, name))
        total = round(time.time() - t0, 2)

        if state.get("error"):
            print(f"  pipeline error: {state['error']}")
            break  # retrying will not help

        report = state.get("report_output") or {}
        if report.get("error"):
            print(
                f"  attempt {attempt}: reporter failed ({report['error'][:80]}) — retrying in 10s"
            )
            time.sleep(10)
            continue

        job = {
            "status": "complete",
            "demo": True,
            "model_name": name,
            "investigator": state.get("investigator_output"),
            "counterfactual": state.get("counterfactual_output"),
            "report": report,
            "timing": state.get("timing") or {},
            "total_s": total,
            "error": None,
        }
        print(
            f"  OK  severity={report.get('severity')}  "
            f"failures={job['investigator']['total_failures']}  ({total}s)"
        )
        break

    if job is None:
        print("  SKIPPED — fix the error above and re-run")
        continue

    results[job_id] = job
    time.sleep(5)  # stay under 15 req/min

with open("demo/demo_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved {len(results)}/{len(DEMOS)} demos to demo/demo_results.json")
