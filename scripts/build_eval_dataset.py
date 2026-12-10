"""
Helps you inspect mispredictions and write root causes manually.
Run interactively: python3 scripts/build_eval_dataset.py

For each misprediction shown, you type a 1-2 sentence root cause.
Output saved to eval/eval_dataset.json
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import numpy as np
import pandas as pd
import joblib
import shap
import os

os.makedirs("eval", exist_ok=True)

# ── Load all 3 models + their SHAP values ────────────────────────────────────

MODELS = [
    ("fraud", "models/fraud_rf.pkl",
     "data/mispredictions/fraud_wrong.csv",
     "Credit Card Fraud Detector", 6),
    ("churn", "models/churn_rf.pkl",
     "data/mispredictions/churn_wrong.csv",
     "Telco Customer Churn Predictor", 7),
    ("loan",  "models/loan_rf.pkl",
     "data/mispredictions/loan_wrong.csv",
     "Credit Risk Loan Classifier", 7),
]

eval_cases = []

for name, model_path, csv_path, display_name, n_cases in MODELS:
    print(f"\n{'='*60}")
    print(f"Model: {display_name}")
    print(f"You will label {n_cases} mispredictions for this model.")
    print(f"For each one, look at the feature values and SHAP scores,")
    print(f"then write a 1-2 sentence root cause explanation.")
    print(f"{'='*60}")
    input("Press Enter to start...")

    model    = joblib.load(model_path)
    wrong    = pd.read_csv(csv_path)
    feat_cols = [c for c in wrong.columns
                 if c not in ("predicted", "actual")]
    numeric  = wrong[feat_cols].select_dtypes(include=[np.number])

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(numeric)
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values[:, :, 1] if shap_values.ndim == 3 else shap_values

    for i in range(min(n_cases, len(wrong))):
        print(f"\n--- Case {i+1}/{n_cases} ---")
        print(f"Predicted: {int(wrong['predicted'].iloc[i])}  |  "
              f"Actual: {int(wrong['actual'].iloc[i])}")

        # Show top 5 feature values for this row
        row_sv   = sv[i]
        top5_idx = np.argsort(np.abs(row_sv))[::-1][:5]
        print("\nTop 5 features (by SHAP impact on this prediction):")
        for j in top5_idx:
            feat = numeric.columns[j]
            val  = numeric.iloc[i, j]
            shap_v = row_sv[j]
            direction = "↑ pushes toward 1" if shap_v > 0 else "↓ pushes toward 0"
            print(f"  {feat:<30} value={val:.3f}   SHAP={shap_v:.4f}  {direction}")

        print()
        root_cause = input(
            "Your root cause (1-2 sentences — be specific about the feature): "
        ).strip()

        if not root_cause:
            print("Skipped (empty input)")
            continue

        eval_cases.append({
            "case_id":        f"{name}_{i:02d}",
            "model":          name,
            "model_name":     display_name,
            "row_index":      int(wrong.index[i]),
            "predicted":      int(wrong["predicted"].iloc[i]),
            "actual":         int(wrong["actual"].iloc[i]),
            "top_features": [
                {
                    "feature":    str(numeric.columns[j]),
                    "value":      round(float(numeric.iloc[i, j]), 4),
                    "shap_value": round(float(sv[i, j]), 4),
                }
                for j in top5_idx[:3]
            ],
            "human_root_cause": root_cause,
        })

        print(f"✓ Saved case {name}_{i:02d}")

    print(f"\n✓ Done with {display_name} — {n_cases} cases labeled")

# Save
out_path = "eval/eval_dataset.json"
with open(out_path, "w") as f:
    json.dump(eval_cases, f, indent=2)

print(f"\n{'='*60}")
print(f"✅ Eval dataset saved to {out_path}")
print(f"   Total cases: {len(eval_cases)}")
print(f"   Breakdown: "
      + ", ".join(f"{m}: {sum(1 for c in eval_cases if c['model']==m)}"
                  for m, *_ in MODELS))