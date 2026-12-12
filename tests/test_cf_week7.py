"""
Tests for the Week 7 counterfactual fixes (integer snapping, honest pct_change,
median_pct_change / brittleness).
Run with: pytest tests/test_cf_week7.py -v
"""
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.counterfactual import (
    CounterfactualPipeline,
    brittleness_label,
    cf_to_sentence,
)


# ── counterfactual fixes ─────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def category_model(tmp_path_factory):
    """
    Label determined by an integer-coded category (0..3): class 1 iff cat >= 2.
    'noise' is a continuous column that does not matter.
    """
    tmp = tmp_path_factory.mktemp("cf_int")
    rng = np.random.RandomState(0)
    n = 400
    X = pd.DataFrame({"cat": rng.randint(0, 4, n), "noise": rng.rand(n)})
    y = (X["cat"] >= 2).astype(int)
    model = RandomForestClassifier(n_estimators=30, random_state=0).fit(X, y)
    model_path = str(tmp / "m.pkl")
    joblib.dump(model, model_path)

    near = X[X["cat"].isin([1, 2])].head(40).copy()  # rows next to the boundary
    near["predicted"] = model.predict(near[["cat", "noise"]])
    near["actual"] = 1 - near["predicted"]
    csv_path = str(tmp / "wrong.csv")
    near.to_csv(csv_path, index=False)
    inv = {"top_features": [{"feature": "cat", "mean_abs_shap": 0.5}]}
    return model_path, csv_path, inv


def test_integer_features_get_whole_number_counterfactuals(category_model):
    model_path, csv_path, inv = category_model
    result = CounterfactualPipeline().run(model_path, csv_path, inv, top_n=20)
    cat_examples = [e for e in result["examples"] if e["features_changed"] == ["cat"]]
    assert cat_examples, "expected at least one counterfactual on the category column"
    for e in cat_examples:
        value = e["counterfactual_value"]["cat"]
        assert value == round(value), f"category code must be whole, got {value}"
        assert 0 <= value <= 3


def test_pct_change_is_actual_change_as_share_of_range(category_model):
    model_path, csv_path, inv = category_model
    result = CounterfactualPipeline().run(model_path, csv_path, inv, top_n=20)
    for e in result["examples"]:
        if e["features_changed"] == ["cat"]:
            # cat range is 1..2 in these rows -> range 1; a 1-unit move = 100%
            assert e["pct_change"] == pytest.approx(
                abs(e["delta"]["cat"]) / 1.0 * 100, abs=0.2
            )


def test_summary_metrics_present_and_consistent(category_model):
    model_path, csv_path, inv = category_model
    result = CounterfactualPipeline().run(model_path, csv_path, inv, top_n=20)
    assert "median_pct_change" in result and "brittleness" in result
    pcts = [e["pct_change"] for e in result["examples"]]
    assert result["median_pct_change"] == pytest.approx(float(np.median(pcts)), abs=0.1)
    assert result["avg_features_to_flip"] == 1.0  # constant by construction
    assert result["brittleness"] == brittleness_label(result["median_pct_change"])


def test_brittleness_labels():
    assert brittleness_label(None) == "unknown"
    assert brittleness_label(5.0) == "brittle"
    assert brittleness_label(20.0) == "moderate"
    assert brittleness_label(60.0) == "robust"


def test_sentence_says_percent_of_range():
    ex = {
        "features_changed": ["tenure"],
        "delta": {"tenure": -5.0},
        "original_value": {"tenure": 12.0},
        "counterfactual_value": {"tenure": 7.0},
        "pct_change": 7.0,
    }
    s = cf_to_sentence(ex)
    assert "of its range" in s and "tenure decreased by 5.00" in s
