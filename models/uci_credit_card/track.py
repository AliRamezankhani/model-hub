"""Step 4b: train the 10 algorithms and record everything in MLflow.

Same comparison as compare.py, but every algorithm becomes one MLflow run
(nested under one parent run) on the remote server. Set the connection
variables first, as in mlflow_check.py:

    export MLFLOW_TRACKING_URI="https://mlflow.aliramezankhani.com"
    export MLFLOW_TRACKING_USERNAME="<your user>"
    export MLFLOW_TRACKING_PASSWORD="<your password>"

    uv run python models/uci_credit_card/track.py
    uv run python models/uci_credit_card/track.py --only LogisticRegression RandomForest
    uv run python models/uci_credit_card/track.py --log-all-models

What is recorded:
  parent run   data and split settings, results.csv, the best model's name and AUC
  child runs   hyperparameters, train and test metrics, fit time
  best model   the fitted pipeline is saved as an artifact on the best child run
               (--log-all-models saves every pipeline; the big forests are large)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Large model files need more time than the default. Set before importing mlflow.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "3")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "300")

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import roc_auc_score

from algorithms import SEED, get_algorithms
from compare import METRIC_COLUMNS, evaluate, make_pipeline, scores_for
from data import DEFAULT_DATA, TARGET, TEST_SIZE, load_data, split_data

EXPERIMENT = "uci_credit_card"
REQUIRED = ["MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"]


def simple_params(estimator) -> dict:
    """Hyperparameters that are plain values, as strings (MLflow params are strings)."""
    params = {}
    for key, value in estimator.get_params(deep=False).items():
        if value is None or isinstance(value, (str, int, float, bool)):
            params[f"clf.{key}"] = value
    return params


def log_model(pipeline, X_example: pd.DataFrame) -> None:
    # MLflow 3.x defaults to the skops format, which rejects HistGradientBoosting.
    # cloudpickle is fine here: we trained and saved the model ourselves. Only load
    # a model like this from a server and a project you trust.
    mlflow.sklearn.log_model(
        pipeline,
        name="model",
        input_example=X_example.head(3).astype("float64"),
        serialization_format="cloudpickle",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="path to the CSV file")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="run only these algorithms")
    parser.add_argument("--log-all-models", action="store_true", help="save every fitted pipeline, not only the best")
    args = parser.parse_args()

    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        sys.exit("Missing environment variables: " + ", ".join(missing) + "\nSee the top of this file.")

    algorithms = get_algorithms()
    if args.only:
        unknown = [n for n in args.only if n not in algorithms]
        if unknown:
            sys.exit(f"Unknown algorithm(s): {unknown}\nChoose from: {list(algorithms)}")
        algorithms = {n: algorithms[n] for n in args.only}

    X, y = load_data(args.data)
    X_train, X_test, y_train, y_test = split_data(X, y)

    uri = os.environ["MLFLOW_TRACKING_URI"].rstrip("/")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    print(f"server: {uri} | experiment: {EXPERIMENT}")
    print(f"train {len(X_train):,} rows | test {len(X_test):,} rows\n")

    rows, fitted, run_ids = [], {}, {}
    with mlflow.start_run(run_name="compare-algorithms") as parent:
        mlflow.log_params(
            {
                "dataset": "uci_credit_card",
                "target": TARGET,
                "n_features": X.shape[1],
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "test_size": TEST_SIZE,
                "split_seed": SEED,
                "algorithms": ",".join(algorithms),
            }
        )

        for name, estimator in algorithms.items():
            print(f"training {name} ...", flush=True)
            with mlflow.start_run(run_name=name, nested=True) as child:
                pipeline = make_pipeline(estimator, X_train)
                start = time.perf_counter()
                pipeline.fit(X_train, y_train)
                fit_seconds = time.perf_counter() - start

                test_metrics = evaluate(pipeline, X_test, y_test)
                train_auc = roc_auc_score(y_train, scores_for(pipeline, X_train))

                mlflow.set_tag("algorithm", name)
                mlflow.log_param("estimator", type(estimator).__name__)
                mlflow.log_params(simple_params(estimator))
                mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
                mlflow.log_metrics({"train_roc_auc": train_auc, "fit_seconds": fit_seconds})
                if args.log_all_models:
                    log_model(pipeline, X_train)

                fitted[name], run_ids[name] = pipeline, child.info.run_id
                rows.append({"model": name, **test_metrics, "train_roc_auc": train_auc, "fit_seconds": fit_seconds})
                print(f"  test roc_auc {test_metrics['roc_auc']:.4f} | train roc_auc {train_auc:.4f} | {fit_seconds:.1f}s")

        results = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
        results.index += 1
        best = results.loc[1, "model"]

        # Save the best model on its own child run, then summarise on the parent.
        if not args.log_all_models:
            print(f"\nsaving the best model ({best}) ...", flush=True)
            with mlflow.start_run(run_id=run_ids[best], nested=True):
                log_model(fitted[best], X_train)
                mlflow.set_tag("best", "true")
        else:
            with mlflow.start_run(run_id=run_ids[best], nested=True):
                mlflow.set_tag("best", "true")

        mlflow.set_tag("best_model", best)
        mlflow.log_metric("best_test_roc_auc", float(results.loc[1, "roc_auc"]))
        results_csv = Path(__file__).resolve().parent / "results" / "results.csv"
        results_csv.parent.mkdir(exist_ok=True)
        results.to_csv(results_csv, index_label="rank")
        mlflow.log_artifact(str(results_csv))
        experiment_id, parent_id = parent.info.experiment_id, parent.info.run_id

    print("\nResults on the test set, best ROC AUC first")
    print(results[["model", *METRIC_COLUMNS, "train_roc_auc", "fit_seconds"]].round(4).to_string())
    print(f"\nbest: {best}")
    print(f"open the experiment: {uri}/#/experiments/{experiment_id}")
    print(f"open the parent run: {uri}/#/experiments/{experiment_id}/runs/{parent_id}")


if __name__ == "__main__":
    main()
