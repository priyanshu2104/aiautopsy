"""
Single source of truth for which models AI Autopsy has been run on.

File naming convention (everything else derives from the key):
    models/{key}_rf.pkl
    data/mispredictions/{key}_wrong.csv

split:
    "dev"     - the 3 original models. Their 20 labeled cases were used while
                tuning the Agent 3 prompt in Week 5.
    "heldout" - the 5 Week 7 models. Labeled blind and NEVER used to tune
                anything, so they give an honest generalisation number.
"""

MODELS = [
    {"key": "fraud",          "name": "Credit Card Fraud Detector",        "domain": "Finance",    "split": "dev"},
    {"key": "churn",          "name": "Telco Customer Churn Predictor",    "domain": "Telecom",    "split": "dev"},
    {"key": "loan",           "name": "Credit Risk Loan Classifier",       "domain": "Finance",    "split": "dev"},
    {"key": "titanic",        "name": "Titanic Survival Predictor",        "domain": "Survival",   "split": "heldout"},
    {"key": "heart",          "name": "Heart Failure Mortality Predictor", "domain": "Healthcare", "split": "heldout"},
    {"key": "adult",          "name": "Adult Census Income Classifier",    "domain": "Census",     "split": "heldout"},
    {"key": "diabetes",       "name": "Diabetes Risk Classifier",          "domain": "Healthcare", "split": "heldout"},
    {"key": "credit_default", "name": "Credit Card Default Predictor",     "domain": "Finance",    "split": "heldout"},
]

KEYS = [m["key"] for m in MODELS]


def get(key: str) -> dict:
    """Return registry metadata dict for a model key."""
    for m in MODELS:
        if m["key"] == key:
            return m
    raise KeyError(f"Unknown model key: {key}. Known: {KEYS}")


def model_path(key: str) -> str:
    """Return path to the joblib-saved sklearn model."""
    return f"models/{key}_rf.pkl"


def csv_path(key: str) -> str:
    """Return path to the mispredictions CSV."""
    return f"data/mispredictions/{key}_wrong.csv"


def split_of(key: str) -> str:
    """Return evaluation split ('dev' or 'heldout') for a model key."""
    return get(key)["split"]
