"""
Agent 2: Counterfactual Generator (Week 7 version)

For each misprediction, finds the smallest single-feature change that flips
the model's prediction.

Method: perturbation search with BATCH prediction
  - Tries +/- 5%, 10%, 20%, 35%, 50% of each feature's observed range
  - Integer-valued features (label-encoded categories, counts, binary flags)
    are snapped to whole numbers, so "Contract = 0.4" can no longer appear
  - All candidates for one row go into a single model.predict() call
  - pct_change is the ACTUAL change as a % of the feature's range
    (after snapping and clipping), not the nominal step size

New in Week 7:
  - median_pct_change : median of pct_change over the counterfactuals found.
                        Small value = predictions flip after tiny changes.
  - brittleness       : "brittle" / "moderate" / "robust" / "unknown"
  - avg_features_to_flip is kept for schema compatibility, but it is always
    1.0 because this search changes one feature at a time.
"""
import logging
from typing import Optional

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PERTURBATION_STEPS = [0.05, 0.10, 0.20, 0.35, 0.50]

# Thresholds are on median_pct_change (% of a feature's range). They are
# judgement calls, not statistical constants — say so in the README.
BRITTLE_MAX_PCT = 10.0
MODERATE_MAX_PCT = 25.0


def brittleness_label(median_pct: Optional[float]) -> str:
    """Map median_pct_change (% of range) to a qualitative brittleness label."""
    if median_pct is None:
        return "unknown"
    if median_pct <= BRITTLE_MAX_PCT:
        return "brittle"
    if median_pct <= MODERATE_MAX_PCT:
        return "moderate"
    return "robust"


class CounterfactualPipeline:
    """Finds minimal single-feature perturbations that flip mispredictions."""

    def run(
        self,
        model_path: str,
        mispredictions_path: str,
        investigator_output: dict,
        top_n: int = 10,
    ) -> dict:
        try:
            model = self._load_model(model_path)
            wrong, feature_cols = self._load_mispredictions(mispredictions_path)

            if len(wrong) == 0:
                return self._empty_result()

            priority_features = self._get_priority_features(
                investigator_output, feature_cols
            )

            X_wrong = wrong[feature_cols].values.astype(float)
            feature_ranges = self._compute_feature_ranges(X_wrong, feature_cols)

            subset = X_wrong[:top_n]
            examples = []

            for i, instance in enumerate(subset):
                cf_result = self._find_counterfactual_batch(
                    model=model,
                    instance=instance,
                    feature_names=feature_cols,
                    priority_features=priority_features,
                    feature_ranges=feature_ranges,
                )
                if cf_result:
                    cf_result["row_id"] = int(wrong.index[i])
                    examples.append(cf_result)

            attempted = len(subset)
            found = len(examples)
            avg_features = (
                round(sum(len(e["features_changed"]) for e in examples) / found, 1)
                if found > 0
                else 0.0
            )
            median_pct = (
                round(float(np.median([e["pct_change"] for e in examples])), 1)
                if found > 0
                else None
            )

            return {
                "agent": "counterfactual",
                "version": "1.1",
                "method": "manual_perturbation",
                "attempted": attempted,
                "found": found,
                "success_rate": round(found / attempted, 2) if attempted > 0 else 0.0,
                "avg_features_to_flip": avg_features,  # always 1.0 (kept for compatibility)
                "median_pct_change": median_pct,
                "brittleness": brittleness_label(median_pct),
                "examples": examples,
            }

        except FileNotFoundError as e:
            logger.error(f"File not found: {e}")
            return self._error_result(str(e))
        except Exception as e:
            logger.error(f"CounterfactualPipeline failed: {e}")
            return self._error_result(str(e))

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _load_model(self, model_path: str):
        model = joblib.load(model_path)
        if not hasattr(model, "predict"):
            raise ValueError(f"Model has no predict() method: {model_path}")
        return model

    def _load_mispredictions(self, path: str):
        df = pd.read_csv(path)
        if "predicted" not in df.columns or "actual" not in df.columns:
            raise ValueError(
                f"CSV must have 'predicted' and 'actual' columns. "
                f"Found: {list(df.columns)}"
            )
        feature_cols = [c for c in df.columns if c not in ("predicted", "actual")]
        numeric_cols = df[feature_cols].select_dtypes(
            include=[np.number]
        ).columns.tolist()
        return df, numeric_cols

    def _get_priority_features(self, investigator_output, feature_cols):
        if not investigator_output:
            return feature_cols
        top_feats = investigator_output.get("top_features", [])
        if not top_feats:
            return feature_cols
        priority = [f["feature"] for f in top_feats if f["feature"] in feature_cols]
        remaining = [f for f in feature_cols if f not in priority]
        return priority + remaining

    def _compute_feature_ranges(self, X, feature_cols):
        """
        Ranges come from the mispredicted rows only (the API never sees the
        training set), so they are estimates of the true feature ranges.
        """
        ranges = {}
        for i, feat in enumerate(feature_cols):
            col = X[:, i]
            feat_min = float(col.min())
            feat_max = float(col.max())
            feat_range = feat_max - feat_min
            ranges[feat] = {
                "min": feat_min,
                "max": feat_max,
                "range": feat_range if feat_range > 0 else 1.0,
                "is_integer": bool(np.all(np.mod(col, 1) == 0)),
            }
        return ranges

    def _find_counterfactual_batch(
        self,
        model,
        instance,
        feature_names,
        priority_features,
        feature_ranges,
    ) -> Optional[dict]:
        """
        Builds every candidate perturbation for this row, predicts them in ONE
        batch call, and returns the flip with the smallest actual change.
        """
        original_pred = int(
            model.predict(pd.DataFrame([instance], columns=feature_names))[0]
        )

        candidates = []  # (perturbed_array, feat, actual_delta, orig_val, new_val, actual_pct)
        seen = set()  # avoid duplicate candidates after integer snapping

        for feat in priority_features:
            info = feature_ranges.get(feat)
            if info is None:
                continue
            feat_idx = feature_names.index(feat)
            original_val = instance[feat_idx]

            for pct in PERTURBATION_STEPS:
                for direction in (1, -1):
                    new_val = original_val + direction * pct * info["range"]
                    if info["is_integer"]:
                        # move AWAY from the original so a small step still
                        # changes the category / count by at least 1
                        new_val = (
                            np.ceil(new_val) if direction > 0 else np.floor(new_val)
                        )
                    new_val = float(np.clip(new_val, info["min"], info["max"]))

                    actual_delta = new_val - original_val
                    if abs(actual_delta) < 1e-6:
                        continue
                    key = (feat, round(new_val, 6))
                    if key in seen:
                        continue
                    seen.add(key)

                    perturbed = instance.copy()
                    perturbed[feat_idx] = new_val
                    actual_pct = abs(actual_delta) / info["range"] * 100
                    candidates.append(
                        (
                            perturbed,
                            feat,
                            actual_delta,
                            original_val,
                            new_val,
                            actual_pct,
                        )
                    )

        if not candidates:
            return None

        batch_df = pd.DataFrame(
            np.array([c[0] for c in candidates]), columns=feature_names
        )
        batch_preds = model.predict(batch_df)  # ONE predict call

        best = None
        for (
            _,
            feat,
            actual_delta,
            original_val,
            new_val,
            actual_pct,
        ), pred in zip(candidates, batch_preds):
            if int(pred) != original_pred:
                if best is None or actual_pct < best["pct_change"]:
                    best = {
                        "features_changed": [feat],
                        "delta": {feat: round(float(actual_delta), 4)},
                        "original_value": {feat: round(float(original_val), 4)},
                        "counterfactual_value": {feat: round(float(new_val), 4)},
                        "pct_change": round(float(actual_pct), 1),
                        "prediction_flipped": True,
                    }
        return best

    def _empty_result(self) -> dict:
        return {
            "agent": "counterfactual",
            "version": "1.1",
            "method": "manual_perturbation",
            "attempted": 0,
            "found": 0,
            "success_rate": 0.0,
            "avg_features_to_flip": 0.0,
            "median_pct_change": None,
            "brittleness": "unknown",
            "examples": [],
            "note": "No mispredictions to analyse.",
        }

    def _error_result(self, error: str) -> dict:
        return {
            "agent": "counterfactual",
            "error": error,
            "attempted": 0,
            "found": 0,
            "success_rate": 0.0,
            "avg_features_to_flip": 0.0,
            "median_pct_change": None,
            "brittleness": "unknown",
            "examples": [],
        }


def cf_to_sentence(example: dict) -> str:
    """
    One counterfactual as a sentence. The percentage is a share of the
    feature's observed range, which the wording now says explicitly.
    """
    if not example or not example.get("features_changed"):
        return "No counterfactual found for this prediction."

    feat = example["features_changed"][0]
    delta = example["delta"].get(feat, 0)
    orig = example["original_value"].get(feat, 0)
    cf_val = example["counterfactual_value"].get(feat, 0)
    pct = example.get("pct_change", 0)
    direction = "increased" if delta > 0 else "decreased"

    return (
        f"If {feat} {direction} by {abs(delta):.2f} "
        f"({pct}% of its range, from {orig:.2f} to {cf_val:.2f}), "
        f"this prediction would have been correct."
    )
