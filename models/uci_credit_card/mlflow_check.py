"""Step 4a: check the connection to the remote MLflow server.

Run this BEFORE logging the real experiments. It creates one tiny run, logs a
parameter, a metric and a small file, reads the run back, and prints where to
find it. If something is wrong with the URL, login, proxy or artifact upload,
you find out here and not in the middle of 10 trainings.

Set these in the same terminal first (never put the password in code or in git):

    export MLFLOW_TRACKING_URI="https://mlflow.aliramezankhani.com"
    export MLFLOW_TRACKING_USERNAME="<your user>"
    export MLFLOW_TRACKING_PASSWORD="<your password>"

    uv run python models/uci_credit_card/mlflow_check.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Fail fast instead of hanging for minutes when the server is unreachable.
# Must be set before mlflow is imported.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "30")

import mlflow
from mlflow import MlflowClient

EXPERIMENT = "connection-check"
REQUIRED = ["MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"]


def main() -> None:
    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        sys.exit("Missing environment variables: " + ", ".join(missing) + "\nSee the top of this file for how to set them.")

    uri = os.environ["MLFLOW_TRACKING_URI"].rstrip("/")
    mlflow.set_tracking_uri(uri)
    print(f"server : {uri}")
    print(f"client : mlflow {mlflow.__version__}")

    try:
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name="hello") as run:
            mlflow.log_param("purpose", "connection test")
            mlflow.log_metric("answer", 42.0)
            with tempfile.TemporaryDirectory() as tmp:
                note = Path(tmp) / "note.txt"
                note.write_text("artifact upload works\n")
                mlflow.log_artifact(str(note))
            run_id = run.info.run_id
            experiment_id = run.info.experiment_id
    except Exception as exc:  # show the real reason, not a long traceback
        sys.exit(f"\nFAILED: {type(exc).__name__}: {exc}\n\nHints:\n"
                 "  401/403 -> wrong user or password, or the user has no permission\n"
                 "  502/504 -> the MLflow service is down or still starting\n"
                 "  413     -> nginx client_max_body_size is too small for artifacts\n"
                 "  SSL     -> certificate problem on the server's domain")

    client = MlflowClient()
    saved = client.get_run(run_id)
    artifacts = [a.path for a in client.list_artifacts(run_id)]

    print("\nrun saved and read back:")
    print(f"  params   : {saved.data.params}")
    print(f"  metrics  : {saved.data.metrics}")
    print(f"  artifacts: {artifacts}")
    print(f"\nopen it: {uri}/#/experiments/{experiment_id}/runs/{run_id}")
    print("\nOK: tracking and artifact upload both work.")


if __name__ == "__main__":
    main()
