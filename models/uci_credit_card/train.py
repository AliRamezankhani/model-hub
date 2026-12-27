"""Step 6: train the final model and register it in Model Hub.

The comparison (compare.py / track.py) picked HistGradientBoosting, so this
script trains exactly that algorithm, with the same preprocessing and the same
train/test split, and writes the two files Model Hub needs next to it:

    model.joblib    the fitted pipeline
    manifest.yaml   the form fields, labels and test metrics

Run from the project root:

    uv run python models/uci_credit_card/train.py
    uv run python models/uci_credit_card/train.py --data path/to/UCI_Credit_Card.csv

Then restart Model Hub (or press Reload in the UI).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from algorithms import get_algorithms
from compare import evaluate, make_pipeline
from data import DEFAULT_DATA, TARGET, load_data, split_data

MODEL_ID = "uci_credit_card"
ALGORITHM = "HistGradientBoosting"
OUT_DIR = Path(__file__).resolve().parent

# The form shows readable words instead of the numeric codes of the original file.
# The model is trained on these words, so the Hub form and the model always agree.
CATEGORY_LABELS = {
    "SEX": {1: "male", 2: "female"},
    "EDUCATION": {1: "graduate school", 2: "university", 3: "high school", 4: "other"},
    "MARRIAGE": {1: "married", 2: "single", 3: "other"},
}

MONTHS = {1: "Sep", 2: "Aug", 3: "Jul", 4: "Jun", 5: "May", 6: "Apr"}  # 2005, newest first
FIELD_LABELS = {
    "LIMIT_BAL": "Credit limit (NT$)",
    "SEX": "Sex",
    "EDUCATION": "Education",
    "MARRIAGE": "Marital status",
    "AGE": "Age (years)",
    "PAY_0": "Repayment status, Sep (-2 no use, -1 paid, 0 revolving, 1+ months late)",
    "PAY_2": "Repayment status, Aug",
    "PAY_3": "Repayment status, Jul",
    "PAY_4": "Repayment status, Jun",
    "PAY_5": "Repayment status, May",
    "PAY_6": "Repayment status, Apr",
}
FIELD_LABELS.update({f"BILL_AMT{i}": f"Bill statement, {m} (NT$)" for i, m in MONTHS.items()})
FIELD_LABELS.update({f"PAY_AMT{i}": f"Payment made, {m} (NT$)" for i, m in MONTHS.items()})

OUTPUT_LABELS = ["No default", "Default"]  # index = the 0/1 target value


def to_words(X: pd.DataFrame) -> pd.DataFrame:
    """Replace the numeric category codes with readable words."""
    X = X.copy()
    for col, mapping in CATEGORY_LABELS.items():
        X[col] = X[col].map(mapping).astype(object)
        if X[col].isna().any():
            raise SystemExit(f"{col} has codes that are not in {list(mapping)}; check clean() in data.py")
    return X


def build_fields(X_train: pd.DataFrame) -> list[dict]:
    """One form field per input column. Defaults and ranges come from the training data."""
    fields = []
    for col in X_train.columns:
        label = FIELD_LABELS.get(col, col)
        if col in CATEGORY_LABELS:
            choices = list(CATEGORY_LABELS[col].values())
            default = X_train[col].mode().iloc[0]
            fields.append({"name": col, "type": "str", "label": label, "choices": choices, "default": default})
            continue
        series = X_train[col]
        is_int = pd.api.types.is_integer_dtype(series)
        median = series.median()
        fields.append(
            {
                "name": col,
                "type": "int" if is_int else "float",
                "label": label,
                "min": float(np.floor(series.min())),
                "max": float(np.ceil(series.max())),
                "default": int(round(median)) if is_int else round(float(median), 2),
            }
        )
    return fields


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="path to the CSV file")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="where to write model.joblib and manifest.yaml")
    args = parser.parse_args()

    X, y = load_data(args.data)
    X = to_words(X)
    X_train, X_test, y_train, y_test = split_data(X, y)

    pipeline = make_pipeline(get_algorithms()[ALGORITHM], X_train)
    pipeline.fit(X_train, y_train)
    metrics = {k: round(float(v), 4) for k, v in evaluate(pipeline, X_test, y_test).items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.out_dir / "model.joblib")

    manifest = {
        "name": "UCI Credit Card Default",
        "description": (
            f"{ALGORITHM} classifier that estimates whether a credit card client will miss the next "
            "payment, from the client's profile and six months of payment history. "
            "Educational project, not for real credit decisions."
        ),
        "framework": "sklearn",
        "task": "classification",
        "artifact": "model.joblib",
        "dataset": "uci_credit_card",
        "version": "1",
        "input_schema": {"type": "tabular", "fields": build_fields(X_train)},
        "output_labels": OUTPUT_LABELS,
        "metrics": metrics,
        "tags": ["tabular", "classification", "finance"],
    }
    (args.out_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True))

    print(f"algorithm : {ALGORITHM}")
    print(f"train/test: {len(X_train):,} / {len(X_test):,} rows (target: {TARGET})")
    print("test metrics:", metrics)
    print(f"wrote     : {args.out_dir / 'model.joblib'}")
    print(f"wrote     : {args.out_dir / 'manifest.yaml'}")


if __name__ == "__main__":
    main()
