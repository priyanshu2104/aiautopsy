"""
Builds output/sample_report.pdf from saved Agent 1/2 output + a sample narrative.
Run from project root: python3 scripts/make_sample_pdf.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pdf_generator import generate_pdf

os.makedirs("output", exist_ok=True)

with open("output/investigator_churn.json") as f:
    inv = json.load(f)
with open("output/counterfactual_churn.json") as f:
    cf = json.load(f)

sample_report = {
    "severity": "HIGH",
    "executive_summary": (
        "The churn model fails most often on customers with the lowest Contract value. "
        "More than four in five of its errors fall in that single segment."
    ),
    "root_cause": (
        "Contract is the dominant failure driver: the model relies on it heavily, but "
        "month-to-month customers behave very differently from the training majority, "
        "so predictions in that range are unreliable."
    ),
    "counterfactual_insight": (
        "On average only one feature change is needed to flip a wrong prediction, "
        "so the model is brittle around its decision boundary."
    ),
    "recommendations": [
        "Oversample Contract = month-to-month customers with tenure < 12 months in training data.",
        "Add a Contract x tenure interaction feature so the model can separate new vs. loyal customers.",
        "Evaluate this segment separately and set an alert if its error rate exceeds 30%.",
    ],
    "confidence": 0.8,
}

job = {
    "model_name": "Telco Customer Churn Predictor (sample)",
    "investigator": inv,
    "counterfactual": cf,
    "report": sample_report,
    "total_s": 5.4,
}

pdf = generate_pdf(job)
out = "output/sample_report.pdf"
with open(out, "wb") as f:
    f.write(pdf)
print(f"Wrote {out} ({len(pdf)/1024:.1f} KB)")
