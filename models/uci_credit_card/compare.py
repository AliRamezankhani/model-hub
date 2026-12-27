"""Step 3b: train the 10 algorithms and compare them on the held-out test set.

    uv run python models/uci_credit_card/compare.py
    uv run python models/uci_credit_card/compare.py --only LogisticRegression RandomForest
    uv run python models/uci_credit_card/compare.py --data path/to/UCI_Credit_Card.csv

Prints a table sorted by ROC AUC and saves it to results/results.csv.
No MLflow yet: this step is only about seeing the comparison itself.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from algorithms import get_algorithms
from data import DEFAULT_DATA, build_preprocessor, load_data, split_data

RESULTS_DIR = Path(__file__).resolve().parent / "results"
METRIC_COLUMNS = ["roc_auc", "f1", "recall", "precision", "accuracy"]


def make_pipeline(estimator, X_train: pd.DataFrame) -> Pipeline:
    """Same preprocessing for every algorithm, fitted on training data only."""
    return Pipeline([("prep", build_preprocessor(X_train)), ("clf", estimator)])


def scores_for(pipeline: Pipeline, X: pd.DataFrame):
    """Continuous score for the positive class, used for ROC AUC."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    return pipeline.decision_function(X)


def evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """Metrics on one dataset. Precision, recall and F1 are for the default class (1)."""
    pred = pipeline.predict(X)
    return {
        "roc_auc": roc_auc_score(y, scores_for(pipeline, X)),
        "f1": f1_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "accuracy": accuracy_score(y, pred),
    }


def run_one(name: str, estimator, X_train, X_test, y_train, y_test) -> dict:
    pipeline = make_pipeline(estimator, X_train)
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    metrics = evaluate(pipeline, X_test, y_test)
    return {"model": name, **metrics, "fit_seconds": fit_seconds}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="path to the CSV file")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="run only these algorithms")
    args = parser.parse_args()

    algorithms = get_algorithms()
    if args.only:
        unknown = [n for n in args.only if n not in algorithms]
        if unknown:
            raise SystemExit(f"Unknown algorithm(s): {unknown}\nChoose from: {list(algorithms)}")
        algorithms = {n: algorithms[n] for n in args.only}

    X, y = load_data(args.data)
    X_train, X_test, y_train, y_test = split_data(X, y)
    baseline = max(y_test.mean(), 1 - y_test.mean())
    print(f"train {len(X_train):,} rows | test {len(X_test):,} rows | majority baseline accuracy {baseline:.3f}\n")

    rows = []
    for name, estimator in algorithms.items():
        print(f"training {name} ...", flush=True)
        row = run_one(name, estimator, X_train, X_test, y_train, y_test)
        print(f"  roc_auc {row['roc_auc']:.4f} | f1 {row['f1']:.4f} | {row['fit_seconds']:.1f}s")
        rows.append(row)

    results = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    results.index += 1

    print("\nResults on the test set, best ROC AUC first")
    shown = results[["model", *METRIC_COLUMNS, "fit_seconds"]].round(4)
    print(shown.to_string())

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "results.csv"
    results.to_csv(out_path, index_label="rank")
    print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    main()
