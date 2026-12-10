"""
Unit tests for ReportWriterPipeline (Agent 3).

Run ONLY when testing Agent 3 specifically:
    pytest tests/test_reporter.py -v -s

For normal development skip to save API quota:
    pytest tests/ -v --ignore=tests/test_reporter.py
"""
import json
import os

import pytest
from dotenv import load_dotenv

load_dotenv()

pytestmark = pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY not set — add to .env",
)


@pytest.fixture(scope="module")
def pipeline():
    from src.reporter import ReportWriterPipeline

    return ReportWriterPipeline()


@pytest.fixture(scope="module")
def churn_inputs():
    with open("output/investigator_churn.json") as f:
        inv = json.load(f)
    with open("output/counterfactual_churn.json") as f:
        cf = json.load(f)
    return inv, cf


@pytest.fixture(scope="module")
def churn_report(pipeline, churn_inputs):
    inv, cf = churn_inputs
    return pipeline.run(inv, cf, "Telco Churn Predictor")


def test_output_has_required_keys(churn_report):
    required = {
        "agent",
        "version",
        "model_name",
        "severity",
        "executive_summary",
        "root_cause",
        "failure_patterns",
        "counterfactual_insight",
        "recommendations",
        "confidence",
    }
    assert required.issubset(churn_report.keys()), (
        f"Missing keys: {required - churn_report.keys()}"
    )


def test_severity_is_valid(churn_report):
    assert churn_report["severity"] in ("HIGH", "MEDIUM", "LOW"), (
        f"Invalid severity: {churn_report['severity']} — tune SYSTEM_PROMPT rule 2"
    )


def test_root_cause_names_a_feature(churn_report):
    root = churn_report.get("root_cause", "")
    features = ["Contract", "tenure", "MonthlyCharges", "OnlineSecurity", "TotalCharges"]
    mentions = [f for f in features if f in root]
    assert mentions, (
        f"Root cause mentions no feature name.\n"
        f"Got: '{root}'\n"
        f"Fix: add 'exact column name' rule to SYSTEM_PROMPT"
    )


def test_has_exactly_three_recommendations(churn_report):
    recs = churn_report.get("recommendations", [])
    assert len(recs) == 3, f"Expected 3 recs, got {len(recs)}"


def test_no_error_in_output(churn_report):
    assert "error" not in churn_report, (
        f"Reporter returned error: {churn_report.get('error')}"
    )
