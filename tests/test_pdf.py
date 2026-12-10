"""
Tests for the PDF generator and the PDF / flag endpoints.

Tests that need WeasyPrint are skipped automatically if it (or Pango)
is not installed — the HTML/context tests run everywhere.
"""
import pytest
from fastapi.testclient import TestClient

from api.main import app, jobs
from src.pdf_generator import build_context, generate_pdf, render_html


def _weasyprint_available() -> bool:
    try:
        import weasyprint  # noqa: F401

        return True
    except Exception:  # ImportError, or OSError when Pango is missing
        return False


needs_weasyprint = pytest.mark.skipif(
    not _weasyprint_available(), reason="WeasyPrint / Pango not installed"
)


def sample_job() -> dict:
    return {
        "status": "complete",
        "model_name": "Test Churn Model",
        "total_s": 4.2,
        "investigator": {
            "total_failures": 310,
            "top_features": [
                {"feature": "Contract", "mean_abs_shap": 0.0816},
                {"feature": "tenure", "mean_abs_shap": 0.0687},
                {"feature": "OnlineSecurity", "mean_abs_shap": 0.0483},
            ],
            "failure_patterns": [
                {
                    "feature": "Contract",
                    "range": "(-0.002, 0.4]",
                    "failure_count": 259,
                    "failure_rate": 0.835,
                },
            ],
        },
        "counterfactual": {
            "attempted": 10,
            "found": 6,
            "success_rate": 0.6,
            "avg_features_to_flip": 1.0,
            "examples": [
                {
                    "features_changed": ["MonthlyCharges"],
                    "delta": {"MonthlyCharges": -9.44},
                    "original_value": {"MonthlyCharges": 78.55},
                    "counterfactual_value": {"MonthlyCharges": 69.11},
                    "pct_change": 10.0,
                    "prediction_flipped": True,
                    "row_id": 3,
                }
            ],
        },
        "report": {
            "severity": "HIGH",
            "executive_summary": "Sentence one. Sentence two.",
            "root_cause": "Contract drives most failures.",
            "counterfactual_insight": "One feature change flips predictions.",
            "recommendations": ["Rec A", "Rec B", "Rec C"],
            "confidence": 0.8,
        },
    }


# ── Pure HTML / context tests (no WeasyPrint needed) ─────────────────────────

def test_build_context_has_expected_fields():
    ctx = build_context(sample_job())
    assert ctx["model_name"] == "Test Churn Model"
    assert ctx["severity"] == "HIGH"
    assert len(ctx["features"]) == 3
    assert ctx["features"][0]["pct"] == 100  # strongest feature = full bar
    assert ctx["confidence_pct"] == 80
    assert len(ctx["cf_sentences"]) == 1
    assert ctx["report_error"] is None


def test_render_html_contains_key_sections():
    html = render_html(sample_job())
    for expected in (
        "Test Churn Model",
        "Executive summary",
        "Root cause",
        "Contract",
        "Recommendations",
        "Rec A",
    ):
        assert expected in html, f"missing: {expected}"


def test_render_html_handles_missing_report():
    job = sample_job()
    job["report"] = None
    html = render_html(job)
    assert "AI summary unavailable" in html
    assert "Contract" in html  # evidence still shown


def test_render_html_escapes_untrusted_text():
    job = sample_job()
    job["model_name"] = "<script>alert(1)</script>"
    html = render_html(job)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


# ── PDF tests (need WeasyPrint) ───────────────────────────────────────────────

@needs_weasyprint
def test_generate_pdf_returns_valid_pdf_bytes():
    pdf = generate_pdf(sample_job())
    assert pdf[:4] == b"%PDF"
    assert len(pdf) > 3000


# ── Endpoint tests ────────────────────────────────────────────────────────────

client = TestClient(app)


def test_pdf_endpoint_404_for_unknown_job():
    assert client.get("/report/does-not-exist/pdf").status_code == 404


def test_pdf_endpoint_409_when_job_not_complete():
    jobs["test-running"] = {"status": "running", "model_name": "X"}
    try:
        assert client.get("/report/test-running/pdf").status_code == 409
    finally:
        jobs.pop("test-running", None)


@needs_weasyprint
def test_pdf_endpoint_returns_pdf():
    jobs["test-complete"] = sample_job()
    try:
        r = client.get("/report/test-complete/pdf")
        assert r.status_code == 200
        assert r.headers["content-type"] == "application/pdf"
        assert r.content[:4] == b"%PDF"
        assert "attachment" in r.headers["content-disposition"]
    finally:
        jobs.pop("test-complete", None)


def test_uploads_can_be_disabled(monkeypatch):
    monkeypatch.setenv("ENABLE_UPLOADS", "0")
    assert client.get("/health").json()["uploads_enabled"] is False
    r = client.post(
        "/analyze",
        files={"model_file": ("m.pkl", b"x"), "csv_file": ("d.csv", b"a,b\n1,2\n")},
    )
    assert r.status_code == 403
