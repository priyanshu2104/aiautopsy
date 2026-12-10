"""
Runs the full eval harness on all 20 cases.
Run from project root: python3 scripts/run_eval.py

Takes ~5 minutes. Saves eval/results.json with your resume number.
"""
import json
import logging
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.WARNING)

from eval.harness import make_judge_client, run_full_eval
from src.graph import build_graph

os.makedirs("eval", exist_ok=True)

print("Building graph...")
app = build_graph()
client = make_judge_client()

print("Running eval on eval/eval_dataset.json...")
print("(~5 minutes — 4s sleep per case for Gemini rate limit)\n")

results = run_full_eval(
    eval_dataset_path="eval/eval_dataset.json",
    app=app,
    judge_client=client,
    verbose=True,
)

with open("eval/results.json", "w") as f:
    json.dump(results, f, indent=2)

prec = results["precision"] * 100
print(f"\n{'='*55}")
print("EVAL RESULTS")
print(f"{'='*55}")
print(f"Total cases:       {results['total']}")
print(f"Full matches:      {results['full_matches']} ({prec:.1f}%)")
print(f"Partial matches:   {results['partial_matches']}")
print(f"Partial precision: {results['partial_precision']*100:.1f}%")
print()
print("Gemini Judge scores (0-10):")
print(f"  Correctness:     {results['avg_correctness']}")
print(f"  Specificity:     {results['avg_specificity']}")
print(f"  Actionability:   {results['avg_actionability']}")

if results["errors"]:
    print(f"\nErrors ({len(results['errors'])} cases):")
    for e in results["errors"]:
        print(f"  {e['case_id']}: {e['error']}")

print("\nSaved to eval/results.json")
print(f"\n{'='*55}")
print("RESUME LINE:")
print(f"  Evaluated on 3 Kaggle models — {prec:.0f}% agreement with")
print("  human expert root cause analysis (20 cases, Gemini-as-judge).")
print(f"{'='*55}")

if results["precision"] >= 0.65:
    print(f"\n✅ {prec:.0f}% >= 65% — target met!")
else:
    print(f"\n⚠️  {prec:.0f}% < 65% — iterate prompt in src/reporter.py")
    print("   Check NO_MATCH cases:")
    print(
        "   python3 -c \"import json; r=json.load(open('eval/results.json')); "
        "[print(d['case_id'], '|', d['ai_root_cause'][:60]) "
        "for d in r['detailed'] if d['match_label']=='NO_MATCH']\""
    )
