"""
Runs the full 3-agent pipeline on every registry model and saves the results to
demo/demo_results.json (loaded by the API at startup as demo-{key}).

    python3 scripts/generate_demo_data.py                  # all models with files
    python3 scripts/generate_demo_data.py --only titanic,heart   # just these; others kept

Run it AFTER you finish labeling the held-out eval cases — it prints nothing
about the reports, but the output file contains them.
"""
import argparse
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.WARNING)

from src import registry
from src.graph import build_graph, make_initial_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="")
    args = ap.parse_args()

    out = "demo/demo_results.json"
    os.makedirs("demo", exist_ok=True)
    if os.path.exists(out):
        with open(out) as f:
            results = json.load(f)
    else:
        results = {}

    only = [k.strip() for k in args.only.split(",") if k.strip()]
    todo = [m for m in registry.MODELS if not only or m["key"] in only]
    graph = build_graph()

    for m in todo:
        key, name = m["key"], m["name"]
        mp, cp = registry.model_path(key), registry.csv_path(key)
        print(f"\n{name}")
        if not (os.path.exists(mp) and os.path.exists(cp)):
            print("  SKIPPED — model or mispredictions CSV missing")
            continue

        job = None
        for attempt in range(1, 4):
            t0 = time.time()
            state = graph.invoke(make_initial_state(mp, cp, name))
            total = round(time.time() - t0, 2)

            if state.get("error"):
                print(f"  pipeline error: {state['error']}")
                break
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
            print("  SKIPPED — fix the error above and re-run with --only " + key)
            continue
        results[f"demo-{key}"] = job
        with open(out, "w") as f:
            json.dump(results, f, indent=2)  # save after each model
        time.sleep(5)  # stay under 15 requests/minute

    print(f"\nDemo file now holds {len(results)} demos: {sorted(results)}")


if __name__ == "__main__":
    main()
