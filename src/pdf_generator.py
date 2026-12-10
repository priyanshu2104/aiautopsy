"""
PDF report generator for AI Autopsy.

Takes a completed job dict (the same shape the API stores and returns):
    {
      "model_name": "...",
      "investigator":   {...},   # Agent 1 output
      "counterfactual": {...},   # Agent 2 output
      "report":         {...},   # Agent 3 output
      "timing": {...}, "total_s": 5.2
    }
and renders it to PDF bytes with Jinja2 + WeasyPrint.

build_context() and render_html() have no native dependencies, so they are
testable anywhere. Only generate_pdf() needs WeasyPrint (imported lazily).
"""
import datetime
import os

from jinja2 import Environment, FileSystemLoader, select_autoescape

from src.counterfactual import cf_to_sentence

TEMPLATE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "templates"
)

# autoescape=True means model names / LLM text containing <tags> cannot inject HTML
_env = Environment(
    loader=FileSystemLoader(TEMPLATE_DIR),
    autoescape=select_autoescape(["html"]),
)

SEVERITY_COLORS = {
    "HIGH": ("#FEE2E2", "#991B1B"),
    "MEDIUM": ("#FEF3C7", "#92400E"),
    "LOW": ("#DCFCE7", "#166534"),
}
DEFAULT_COLORS = ("#E5E7EB", "#374151")


def _to_pct(value):
    try:
        return round(float(value) * 100)
    except (TypeError, ValueError):
        return None


def build_context(job: dict) -> dict:
    """Flattens a job dict into the variables the template needs."""
    inv = job.get("investigator") or {}
    cf = job.get("counterfactual") or {}
    rep = job.get("report") or {}

    if not rep:
        report_error = "No report was generated for this analysis."
    elif rep.get("error"):
        report_error = f"The report writer failed: {rep['error']}"
    else:
        report_error = None

    severity = (rep.get("severity") or "UNKNOWN").upper()
    sev_bg, sev_fg = SEVERITY_COLORS.get(severity, DEFAULT_COLORS)

    # SHAP bars: scale relative to the strongest feature
    top = inv.get("top_features", [])
    max_shap = max((f.get("mean_abs_shap", 0) for f in top), default=0) or 1
    features = [
        {
            "name": f.get("feature", "?"),
            "value": f.get("mean_abs_shap", 0),
            "pct": round(100 * f.get("mean_abs_shap", 0) / max_shap),
        }
        for f in top
    ]

    patterns = [
        {
            "feature": p.get("feature", "?"),
            "range": p.get("range", ""),
            "count": p.get("failure_count", 0),
            "rate_pct": round(p.get("failure_rate", 0) * 100, 1),
        }
        for p in inv.get("failure_patterns", [])[:6]
    ]

    cf_sentences = []
    for ex in cf.get("examples", [])[:5]:
        try:
            cf_sentences.append(cf_to_sentence(ex))
        except Exception:
            continue

    return {
        "model_name": job.get("model_name") or rep.get("model_name") or "Unknown model",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%d %b %Y, %H:%M UTC"
        ),
        "total_s": job.get("total_s"),
        "severity": severity,
        "sev_bg": sev_bg,
        "sev_fg": sev_fg,
        "report_error": report_error,
        "executive_summary": rep.get("executive_summary", ""),
        "root_cause": rep.get("root_cause", ""),
        "cf_insight": rep.get("counterfactual_insight", ""),
        "recommendations": rep.get("recommendations", []),
        "confidence_pct": _to_pct(rep.get("confidence")),
        "total_failures": inv.get("total_failures", 0),
        "cf_found": cf.get("found", 0),
        "cf_attempted": cf.get("attempted", 0),
        "avg_features_to_flip": cf.get("avg_features_to_flip", 0),
        "features": features,
        "patterns": patterns,
        "cf_sentences": cf_sentences,
    }


def render_html(job: dict) -> str:
    """Renders the HTML report string for a job."""
    return _env.get_template("report.html").render(**build_context(job))


def generate_pdf(job: dict) -> bytes:
    """Renders the job to PDF bytes. Needs WeasyPrint + Pango installed."""
    from weasyprint import HTML  # lazy import: see module docstring

    html = render_html(job)
    return HTML(string=html, base_url=TEMPLATE_DIR).write_pdf()
