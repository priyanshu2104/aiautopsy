"""
Adds hand-labeled eval cases for models that have none yet, WITHOUT touching
the labels you already wrote.

    python3 scripts/add_eval_cases.py                      # all unlabeled registry models, 3 cases each
    python3 scripts/add_eval_cases.py --per-model 4
    python3 scripts/add_eval_cases.py --models titanic,heart

BLIND LABELING RULE: do not read any AI-generated report (demo page, PDF,
smoke test, eval output) for these models before you finish labeling them.
These cases are the held-out test set; peeking contaminates it.

A backup is written to eval/eval_dataset.backup.json before the first change.
The file is saved after every case, so you can quit (Ctrl+C) and resume.
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import numpy as np
import pandas as pd
import shap

from src import registry

DATASET = "eval/eval_dataset.json"
BACKUP = "eval/eval_dataset.backup.json"


def positive_class_shap(shap_values):
    if isinstance(shap_values, list):
        return shap_values[1]
    if getattr(shap_values, "ndim", 2) == 3:
        return shap_values[:, :, 1]
    return shap_values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-model", type=int, default=3)
    ap.add_argument("--models", type=str, default="")
    args = ap.parse_args()

    os.makedirs("eval", exist_ok=True)
    with open(DATASET) as f:
        cases = json.load(f) if os.path.exists(DATASET) else []
    if cases and not os.path.exists(BACKUP):
        shutil.copy(DATASET, BACKUP)
        print(f"Backed up existing dataset to {BACKUP}")

    wanted = [k.strip() for k in args.models.split(",") if k.strip()] or registry.KEYS
    counts = {}
    for c in cases:
        counts[c["model"]] = counts.get(c["model"], 0) + 1
    targets = [k for k in wanted if k not in counts]
    skipped = [k for k in wanted if k in counts]
    if skipped:
        print(
            "Already labeled (left untouched): "
            + ", ".join(f"{k} ({counts[k]} cases)" for k in skipped)
        )
        print(
            "  If a model has fewer cases than you wanted (e.g. you skipped one), delete its "
            "entries from eval/eval_dataset.json and re-run with --models <key>."
        )
    if not targets:
        sys.exit("Nothing to label.")

    print("\nGOOD root cause: names the feature AND its value, and says why the model erred.")
    print("  e.g. 'Sex=female and Pclass=3 with Fare of 7.9: the model predicted death because")
    print("  3rd-class tickets dominate the deaths, but this woman is in the surviving minority.'")
    print("BAD root cause: 'The features were unusual.'\n")

    for key in targets:
        info = registry.get(key)
        mp, cp = registry.model_path(key), registry.csv_path(key)
        if not (os.path.exists(mp) and os.path.exists(cp)):
            print(f"\n[{key}] model or mispredictions CSV missing — skipping")
            continue

        print(f"\n{'=' * 60}\n{info['name']} — labeling {args.per_model} cases\n{'=' * 60}")
        input("Press Enter to start...")

        model = joblib.load(mp)
        wrong = pd.read_csv(cp)
        feat_cols = [c for c in wrong.columns if c not in ("predicted", "actual")]
        numeric = wrong[feat_cols].select_dtypes(include=[np.number])

        rng = np.random.RandomState(7)  # same rows every time
        idx = rng.choice(len(wrong), size=min(args.per_model, len(wrong)), replace=False)
        sv = positive_class_shap(
            shap.TreeExplainer(model).shap_values(numeric.iloc[idx], check_additivity=False)
        )

        labeled = 0
        for n, i in enumerate(idx):
            print(
                f"\n{'─' * 40}\nCase {n + 1}/{len(idx)} | "
                f"Predicted={int(wrong['predicted'].iloc[i])}  "
                f"Actual={int(wrong['actual'].iloc[i])}"
            )
            row_sv = sv[n]
            top = np.argsort(np.abs(row_sv))[::-1][:5]
            print("\nTop 5 features by SHAP impact:")
            for j in top:
                arrow = "↑ toward 1" if row_sv[j] > 0 else "↓ toward 0"
                print(
                    f"  {numeric.columns[j]:<32} val={numeric.iloc[i, j]:>10.3f}  "
                    f"SHAP={row_sv[j]:>8.4f}  {arrow}"
                )

            text = input("\nRoot cause (1-2 sentences, name the feature): ").strip()
            if not text:
                print("Skipped (empty)")
                continue

            cases.append(
                {
                    "case_id": f"{key}_{labeled:02d}",
                    "model": key,
                    "model_name": info["name"],
                    "row_index": int(wrong.index[i]),
                    "predicted": int(wrong["predicted"].iloc[i]),
                    "actual": int(wrong["actual"].iloc[i]),
                    "top_features": [
                        {
                            "feature": str(numeric.columns[j]),
                            "value": round(float(numeric.iloc[i, j]), 4),
                            "shap_value": round(float(row_sv[j]), 4),
                        }
                        for j in top[:3]
                    ],
                    "human_root_cause": text,
                }
            )
            labeled += 1
            with open(DATASET, "w") as f:
                json.dump(cases, f, indent=2)  # save after every case
            print(f"✓ saved {key}_{labeled - 1:02d}")

    counts = {}
    for c in cases:
        counts[c["model"]] = counts.get(c["model"], 0) + 1
    print(f"\nTotal cases: {len(cases)}  ->  {counts}")


if __name__ == "__main__":
    main()
