"""
Benchmarks every model in src/registry.py.

    python3 scripts/benchmark.py          # Agents 1 + 2 only (no API calls)
    python3 scripts/benchmark.py --full   # also times Agent 3 (calls Gemini ~8 times)

Writes output/benchmark_results.json and output/benchmark_table.md
(paste the table into the README). Models whose files are missing are skipped.
"""
import logging
import os
import sys
import time
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

logging.basicConfig(level=logging.WARNING)

from src import registry
from src.counterfactual import CounterfactualPipeline
from src.investigator import InvestigatorPipeline

FULL = "--full" in sys.argv
os.makedirs("output", exist_ok=True)

available = [
    m
    for m in registry.MODELS
    if os.path.exists(registry.model_path(m["key"]))
    and os.path.exists(registry.csv_path(m["key"]))
]
missing = [m["key"] for m in registry.MODELS if m not in available]
if missing:
    print(f"Skipping (files not found): {', '.join(missing)}")
if not available:
    sys.exit("No models found. Train them first.")

inv_pipe, cf_pipe = InvestigatorPipeline(), CounterfactualPipeline()
reporter = None
if FULL:
    from src.reporter import ReportWriterPipeline

    reporter = ReportWriterPipeline()

# Untimed warm-up: the first SHAP call pays one-off import/JIT costs that
# would otherwise be blamed on whichever model happens to run first.
w = available[0]
inv_pipe.run(
    registry.model_path(w["key"]), registry.csv_path(w["key"]), model_name=w["name"]
)

rows = []
for m in available:
    key, mp, cp = m["key"], registry.model_path(m["key"]), registry.csv_path(m["key"])

    t0 = time.time()
    inv = inv_pipe.run(mp, cp, model_name=m["name"])
    a1 = time.time() - t0

    t0 = time.time()
    cf = cf_pipe.run(mp, cp, investigator_output=inv, top_n=10)
    a2 = time.time() - t0

    a3 = None
    if FULL:
        t0 = time.time()
        reporter.run(inv, cf, m["name"])
        a3 = time.time() - t0
        time.sleep(5)  # Gemini free tier: 15 requests/minute

    rows.append(
        {
            "key": key,
            "model": m["name"],
            "split": m["split"],
            "model_mb": round(os.path.getsize(mp) / 1e6, 1),
            "failures": inv.get("total_failures", 0),
            "agent1_s": round(a1, 2),
            "agent2_s": round(a2, 2),
            "agent3_s": round(a3, 2) if a3 is not None else None,
            "total_s": round(a1 + a2 + (a3 or 0), 2),
            "cf_found": cf.get("found", 0),
            "cf_attempted": cf.get("attempted", 0),
            "cf_success_pct": round(cf.get("success_rate", 0) * 100),
            "median_pct_change": cf.get("median_pct_change"),
        }
    )

# console table
head = (
    f"{'Model':<36}{'MB':>6}{'Fail':>7}{'A1':>7}{'A2':>7}"
    + (f"{'A3':>7}" if FULL else "")
    + f"{'CF%':>6}{'Med%':>7}"
)
print("\n" + head + "\n" + "-" * len(head))
for r in rows:
    med = "-" if r["median_pct_change"] is None else f"{r['median_pct_change']}"
    print(
        f"{r['model']:<36}{r['model_mb']:>6}{r['failures']:>7}{r['agent1_s']:>6}s{r['agent2_s']:>6}s"
        + (f"{r['agent3_s']:>6}s" if FULL else "")
        + f"{r['cf_success_pct']:>5}%{med:>7}"
    )

# markdown table for the README
cols = [
    "Model",
    "Split",
    "Model size",
    "Failures analysed",
    "Agent 1 (SHAP)",
    "Agent 2 (counterfactuals)",
]
if FULL:
    cols.append("Agent 3 (Gemini)")
cols += ["Counterfactuals found", "Median change to flip"]
md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
for r in rows:
    cells = [
        r["model"],
        r["split"],
        f"{r['model_mb']} MB",
        str(r["failures"]),
        f"{r['agent1_s']}s",
        f"{r['agent2_s']}s",
    ]
    if FULL:
        cells.append(f"{r['agent3_s']}s")
    med = (
        "n/a"
        if r["median_pct_change"] is None
        else f"{r['median_pct_change']}% of range"
    )
    cells += [f"{r['cf_found']}/{r['cf_attempted']} ({r['cf_success_pct']}%)", med]
    md.append("| " + " | ".join(cells) + " |")

with open("output/benchmark_results.json", "w") as f:
    json.dump(rows, f, indent=2)
with open("output/benchmark_table.md", "w") as f:
    f.write("\n".join(md) + "\n")
print("\nSaved output/benchmark_results.json and output/benchmark_table.md")
