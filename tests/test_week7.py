"""
Week 7 tests: model registry and eval statistics.
Run with: pytest tests/test_week7.py -v
"""
import pytest

from scripts.eval_stats import summarize, wilson_interval
from src import registry


# ── registry ─────────────────────────────────────────────────────────────────

def test_registry_has_eight_unique_models():
    assert len(registry.KEYS) == 8
    assert len(set(registry.KEYS)) == 8


def test_registry_paths_follow_naming_convention():
    assert registry.model_path("churn") == "models/churn_rf.pkl"
    assert registry.csv_path("churn") == "data/mispredictions/churn_wrong.csv"


def test_registry_splits_are_dev_or_heldout():
    splits = {m["split"] for m in registry.MODELS}
    assert splits == {"dev", "heldout"}
    assert sum(m["split"] == "dev" for m in registry.MODELS) == 3
    assert sum(m["split"] == "heldout" for m in registry.MODELS) == 5


def test_registry_unknown_key_raises():
    with pytest.raises(KeyError):
        registry.get("nope")


# ── eval statistics ──────────────────────────────────────────────────────────

def test_wilson_interval_known_values():
    lo, hi = wilson_interval(14, 20)  # 70% on n=20
    assert lo == pytest.approx(0.481, abs=0.005)
    assert hi == pytest.approx(0.855, abs=0.005)
    assert wilson_interval(0, 0) == (0.0, 0.0)
    lo, hi = wilson_interval(10, 10)
    assert hi == pytest.approx(1.0, abs=0.001) and lo < 1.0


def test_summarize_splits_and_counts_errors_as_misses():
    dataset = [
        {"case_id": "churn_00", "model": "churn"},
        {"case_id": "churn_01", "model": "churn"},
        {"case_id": "titanic_00", "model": "titanic"},
        {"case_id": "titanic_01", "model": "titanic"},
    ]
    judge = {"correctness": 8, "specificity": 6, "actionability": 7}
    results = {
        "detailed": [
            {"case_id": "churn_00", "match_score": 1.0, "judge": judge},
            {"case_id": "churn_01", "match_score": 0.5, "judge": judge},
            {"case_id": "titanic_00", "match_score": 0.0, "judge": judge},
        ],
        "errors": [{"case_id": "titanic_01", "error": "boom"}],
    }
    s = summarize(results, dataset)
    assert s["overall"]["cases"] == 4 and s["overall"]["full"] == 1
    assert s["by_split"]["dev"]["cases"] == 2 and s["by_split"]["dev"]["partial"] == 1
    assert s["by_split"]["heldout"]["full"] == 0
    assert s["errored_cases"] == ["titanic_01"]
    assert s["by_model"]["titanic"]["cases"] == 2
