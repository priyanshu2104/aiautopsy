"""
Quick smoke test for Agent 3 on the churn model.
Run: python3 scripts/smoke_test_reporter.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv

load_dotenv()

with open("output/investigator_churn.json") as f:
    inv = json.load(f)
with open("output/counterfactual_churn.json") as f:
    cf = json.load(f)

print("Calling Gemini Agent 3...")
from src.reporter import ReportWriterPipeline

report = ReportWriterPipeline().run(inv, cf, "Telco Customer Churn Predictor")

print("\n" + "=" * 55)
print(json.dumps(report, indent=2))
print("=" * 55)

features = ["Contract", "tenure", "MonthlyCharges", "OnlineSecurity"]
mentions = [f for f in features if f in report.get("root_cause", "")]

print("\nChecks:")
print(
    f"  severity    : {report.get('severity')} "
    f"{'✓' if report.get('severity') == 'HIGH' else '⚠️  expected HIGH — tune SYSTEM_PROMPT rule 2'}"
)
print(
    f"  root_cause  : "
    f"{'✓ mentions ' + str(mentions) if mentions else '⚠️  no feature name — add exact column name rule'}"
)
print(
    f"  recs count  : {len(report.get('recommendations', []))} "
    f"{'✓' if len(report.get('recommendations', [])) == 3 else '⚠️  expected 3'}"
)
print(f"  error field : {'⚠️  ' + report['error'] if 'error' in report else '✓ none'}")
