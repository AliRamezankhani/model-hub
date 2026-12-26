"""
Train the Netflix churn model and register it in Model Hub.

Usage (from the project root):
    uv run python models/netflix_churn/train.py --data path/to/raw_customers.csv

What it does:
  1. Reads the raw customer CSV and drops identifier columns (customer_id, phone_no).
  2. Writes the cleaned CSV to datasets/netflix_customers/data.csv. This is the file
     the UI previews and offers for download, so it should not contain personal data.
  3. Trains a gradient-boosting pipeline and evaluates it on a held-out split.
  4. Saves model.joblib and writes manifest.yaml for both the model and the dataset.

Keep the raw file outside datasets/netflix_customers/ so it is never served by the UI.
After training, restart the server or click "Reload" in the UI.
"""

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

MODEL_DIR = Path(__file__).resolve().parent
ROOT = MODEL_DIR.parent.parent
DATASET_ID = "netflix_customers"
DATASET_DIR = ROOT / "datasets" / DATASET_ID

TARGET = "churn"
# Identifiers and personal data: never used as features and never served by the UI
DROP_COLUMNS = ["customer_id", "phone_no"]

# (column, kind, label). kind: "cat" = categorical, "int" / "float" = numeric.
# "year" is intentionally not a feature: it is a cohort marker, not something a user would enter.
FEATURES = [
    ("gender", "cat", "Gender"),
    ("age", "int", "Age"),
    ("no_of_days_subscribed", "int", "Days subscribed"),
    ("multi_screen", "cat", "Multi-screen plan"),
    ("mail_subscribed", "cat", "Subscribed to emails"),
    ("weekly_mins_watched", "float", "Weekly minutes watched"),
    ("minimum_daily_mins", "float", "Minimum daily minutes"),
    ("maximum_daily_mins", "float", "Maximum daily minutes"),
    ("weekly_max_night_mins", "int", "Weekly max night minutes"),
    ("videos_watched", "int", "Videos watched"),
    ("maximum_days_inactive", "int", "Maximum days inactive"),
    ("customer_support_calls", "int", "Customer support calls"),
]
CATEGORICAL = [c for c, kind, _ in FEATURES if kind == "cat"]
NUMERIC = [c for c, kind, _ in FEATURES if kind != "cat"]
FEATURE_NAMES = [c for c, _, _ in FEATURES]
LABELS = ["Stays", "Churns"]  # index = value of the churn column (0 / 1)
MISSING = "unknown"  # placeholder category for blank categorical values


def dump_yaml(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="path to the raw customers CSV")
    args = parser.parse_args()

    out_csv = DATASET_DIR / "data.csv"
    if args.data.resolve() == out_csv.resolve():
        sys.exit(f"Keep the raw file somewhere else: {out_csv} gets overwritten with the cleaned copy.")

    # ───────── data ─────────
    df = pd.read_csv(args.data)
    missing = [c for c in FEATURE_NAMES + [TARGET] if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns in {args.data}: {missing}")

    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    for c in CATEGORICAL:
        df[c] = df[c].astype("string").str.strip()

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)  # blanks stay blank in the served CSV

    # For training, a blank categorical value becomes its own "unknown" category.
    # Plain Python strings are used because the encoder rejects a mix of str and pandas NA.
    for c in CATEGORICAL:
        df[c] = df[c].fillna(MISSING).astype(object)
    dump_yaml(
        DATASET_DIR / "manifest.yaml",
        {
            "name": "Netflix Customers",
            "description": "Netflix customer records with usage and support features, labeled with whether the customer churned",
            "file": "data.csv",
            "target": TARGET,
            "tags": ["tabular", "classification", "churn"],
        },
    )

    X, y = df[FEATURE_NAMES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # ───────── model ─────────
    # One-hot encode categoricals; numeric columns pass through (the booster handles NaN natively).
    # class_weight="balanced" compensates for churn usually being the minority class.
    pipeline = Pipeline([
        ("prep", ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
            remainder="passthrough",
        )),
        ("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=42)),
    ]).fit(X_tr, y_tr)

    pred = pipeline.predict(X_te)
    proba = pipeline.predict_proba(X_te)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred, zero_division=0),
        "recall": recall_score(y_te, pred, zero_division=0),
        "f1": f1_score(y_te, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_te, proba),
    }
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}
    print(classification_report(y_te, pred, target_names=LABELS, zero_division=0))
    print("metrics:", metrics)

    joblib.dump(pipeline, MODEL_DIR / "model.joblib")

    # ───────── manifest ─────────
    # Form defaults are the training medians (numeric) or the most common value (categorical).
    fields = []
    for name, kind, label in FEATURES:
        if kind == "cat":
            # The "unknown" placeholder stays out of the dropdown; the model still handles it
            known = X.loc[X[name] != MISSING, name]
            fields.append({
                "name": name, "type": "str", "label": label,
                "choices": sorted(str(v) for v in known.unique()),
                "default": str(known.mode().iloc[0]),
            })
        else:
            median = float(X[name].median())
            fields.append({
                "name": name, "type": kind, "label": label, "min": 0,
                "default": int(round(median)) if kind == "int" else round(median, 2),
            })

    dump_yaml(
        MODEL_DIR / "manifest.yaml",
        {
            "name": "Netflix Churn Predictor",
            "description": "Predicts whether a Netflix customer is likely to cancel their subscription",
            "framework": "sklearn",
            "task": "classification",
            "artifact": "model.joblib",
            "dataset": DATASET_ID,
            "version": "1",
            "input_schema": {"type": "tabular", "fields": fields},
            "output_labels": LABELS,
            "metrics": metrics,
            "tags": ["tabular", "churn"],
        },
    )
    print(f"Saved model to {MODEL_DIR}")


if __name__ == "__main__":
    main()