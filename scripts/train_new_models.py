"""
Trains the 5 Week 7 models and saves, for each:
    models/{key}_rf.pkl
    data/mispredictions/{key}_wrong.csv      (rows the model got wrong)

It does NOT touch fraud / churn / loan. Do not re-run scripts/train_models.py:
it would overwrite those three models and their mispredictions CSVs and
silently invalidate your hand-labeled eval cases and demo results.

Put the Kaggle CSVs in data/raw/ with EXACTLY these names:
    titanic.csv  heart_failure.csv  adult.csv  diabetes.csv  taiwan_default.csv

Run from project root:  python3 scripts/train_new_models.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

RAW = "data/raw"
os.makedirs("models", exist_ok=True)
os.makedirs("data/mispredictions", exist_ok=True)


# ── helpers ───────────────────────────────────────────────────────────────────

def read_raw(filename: str) -> pd.DataFrame:
    """Reads a CSV and normalises column names: 'education.num' -> 'education_num'."""
    df = pd.read_csv(os.path.join(RAW, filename))
    df.columns = [str(c).strip().replace(".", "_").replace(" ", "_") for c in df.columns]
    return df


def find_column(df: pd.DataFrame, candidates, what="target") -> str:
    lowered = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    raise KeyError(
        f"Could not find the {what} column. Looked for {candidates}. "
        f"This file has: {list(df.columns)}"
    )


def encode_categoricals(X: pd.DataFrame) -> pd.DataFrame:
    """Turns every non-numeric column into integer category codes (sorted, so deterministic)."""
    X = X.copy()
    for col in X.columns:
        if not is_numeric_dtype(X[col]):
            X[col] = X[col].astype("category").cat.codes
    return X


# ── dataset loaders: each returns (X, y) with X fully numeric ────────────────

def load_titanic(filename):
    df = read_raw(filename)
    target = find_column(df, ["Survived"])
    df = df.drop(
        columns=[c for c in ["PassengerId", "Name", "Ticket", "Cabin"] if c in df.columns]
    )
    df["Age"] = df["Age"].fillna(df["Age"].median())
    if "Fare" in df:
        df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    if "Embarked" in df:
        df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    y = df[target].astype(int)
    return encode_categoricals(df.drop(columns=[target])), y


def load_heart(filename):
    df = read_raw(filename)
    target = find_column(df, ["DEATH_EVENT"])
    y = df[target].astype(int)
    return encode_categoricals(df.drop(columns=[target])), y


def load_adult(filename):
    df = read_raw(filename)
    target = find_column(df, ["income"])
    df = df.replace("?", np.nan).dropna()
    df = df.drop(
        columns=[c for c in ["fnlwgt", "education"] if c in df.columns]
    )  # weight + duplicate of education_num
    y = df[target].astype(str).str.strip().str.startswith(">50K").astype(int)
    return encode_categoricals(df.drop(columns=[target])), y


def load_diabetes(filename):
    df = read_raw(filename)
    if not any(c.lower() == "outcome" for c in df.columns) and df.shape[1] == 9:
        df = pd.read_csv(
            os.path.join(RAW, filename),
            header=None,
            names=[
                "Pregnancies",
                "Glucose",
                "BloodPressure",
                "SkinThickness",
                "Insulin",
                "BMI",
                "DiabetesPedigreeFunction",
                "Age",
                "Outcome",
            ],
        )
    target = find_column(df, ["Outcome"])
    y = df[target].astype(int)
    return encode_categoricals(df.drop(columns=[target])), y


def load_taiwan_default(filename):
    df = read_raw(filename)
    target = find_column(df, ["default_payment_next_month", "default"])
    df = df.drop(columns=[c for c in ["ID"] if c in df.columns])
    y = df[target].astype(int)
    return encode_categoricals(df.drop(columns=[target])), y


# test_size is larger for the tiny datasets so each has enough failures to analyse
CONFIGS = [
    {"key": "titanic",        "file": "titanic.csv",        "loader": load_titanic,        "test_size": 0.30},
    {"key": "heart",          "file": "heart_failure.csv",  "loader": load_heart,          "test_size": 0.40},
    {"key": "adult",          "file": "adult.csv",          "loader": load_adult,          "test_size": 0.20},
    {"key": "diabetes",       "file": "diabetes.csv",       "loader": load_diabetes,       "test_size": 0.30},
    {"key": "credit_default", "file": "taiwan_default.csv", "loader": load_taiwan_default, "test_size": 0.20},
]


def train_one(cfg) -> bool:
    key, path = cfg["key"], os.path.join(RAW, cfg["file"])
    print(f"\n{'='*55}\n{key}  ({cfg['file']})")
    if not os.path.exists(path):
        print(f"  MISSING: {path} — download it and rename it exactly like that")
        return False

    X, y = cfg["loader"](cfg["file"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], stratify=y, random_state=42
    )

    # max_depth / min_samples_leaf keep the pickle small (deployment!) and the
    # model realistic instead of memorising the training set
    model = RandomForestClassifier(
        n_estimators=100, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    model_file = f"models/{key}_rf.pkl"
    joblib.dump(model, model_file, compress=3)
    size_mb = os.path.getsize(model_file) / 1e6

    y_pred = model.predict(X_test)
    wrong_mask = np.asarray(y_pred != y_test.values)
    wrong = X_test[wrong_mask].copy()
    wrong["predicted"] = y_pred[wrong_mask]
    wrong["actual"] = y_test.values[wrong_mask]
    wrong.to_csv(f"data/mispredictions/{key}_wrong.csv", index=False)

    print(f"  rows: {len(X)} total, {len(X_test)} test | features: {X.shape[1]}")
    print(f"  accuracy: {(y_pred == y_test.values).mean():.3f}")
    print(f"  mispredictions: {wrong_mask.sum()}   model size: {size_mb:.1f} MB")
    if wrong_mask.sum() < 10:
        print("  ⚠️  fewer than 10 failures — patterns/eval for this model will be thin")
    return True


if __name__ == "__main__":
    done = [train_one(c) for c in CONFIGS]
    print(f"\nTrained {sum(done)}/{len(CONFIGS)} models")
    if not all(done):
        sys.exit(1)
