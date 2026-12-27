"""Step 5: build the results table and chart from what MLflow recorded.

Reads the latest "compare-algorithms" run of the uci_credit_card experiment
from the MLflow server (not from local files), so the report always matches
what is stored there. Use the same environment variables as track.py:

    uv run python models/uci_credit_card/report.py
    uv run python models/uci_credit_card/report.py --no-upload

Writes results/report.md and results/comparison.png, and attaches both to the
parent run in MLflow unless --no-upload is given.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "60")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow import MlflowClient

EXPERIMENT = "uci_credit_card"
PARENT_NAME = "compare-algorithms"
REQUIRED = ["MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"]
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Reference palette, slots 1 and 2 on a white surface.
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

COLUMNS = {
    "tags.algorithm": "model",
    "metrics.test_roc_auc": "test_roc_auc",
    "metrics.train_roc_auc": "train_roc_auc",
    "metrics.test_f1": "test_f1",
    "metrics.test_recall": "test_recall",
    "metrics.test_precision": "test_precision",
    "metrics.test_accuracy": "test_accuracy",
    "metrics.fit_seconds": "fit_seconds",
}


def load_results() -> tuple[pd.DataFrame, str, str]:
    """Return (table of child runs, parent run id, experiment id) for the newest comparison."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        sys.exit(f"Experiment '{EXPERIMENT}' not found. Run track.py first.")

    parents = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{PARENT_NAME}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not parents:
        sys.exit(f"No '{PARENT_NAME}' run found. Run track.py first.")
    parent_id = parents[0].info.run_id

    children = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{parent_id}'",
        output_format="pandas",
    )
    if children.empty:
        sys.exit("The comparison run has no child runs.")
    table = children[list(COLUMNS)].rename(columns=COLUMNS)
    table = table.sort_values("test_roc_auc", ascending=False).reset_index(drop=True)
    table.index += 1
    table["gap"] = table["train_roc_auc"] - table["test_roc_auc"]
    return table, parent_id, experiment.experiment_id


def markdown_table(table: pd.DataFrame) -> str:
    cols = ["model", "test_roc_auc", "train_roc_auc", "gap", "test_f1", "test_recall", "test_precision", "test_accuracy", "fit_seconds"]
    lines = ["| # | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for rank, row in table[cols].iterrows():
        cells = [row["model"]] + [f"{row[c]:.4f}" if c != "fit_seconds" else f"{row[c]:.1f}" for c in cols[1:]]
        lines.append(f"| {rank} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(table: pd.DataFrame, path: Path) -> None:
    best = table.iloc[0]
    runner_up = table.iloc[1] if len(table) > 1 else None
    most_overfit = table.sort_values("gap", ascending=False).iloc[0]
    fastest_top3 = table.head(3).sort_values("fit_seconds").iloc[0]

    notes = [
        f"- **Best by test ROC AUC:** {best['model']} ({best['test_roc_auc']:.4f}).",
    ]
    if runner_up is not None:
        diff = best["test_roc_auc"] - runner_up["test_roc_auc"]
        notes.append(f"- **Margin over {runner_up['model']}:** {diff:.4f} ROC AUC. Differences this small can be noise on one split.")
    notes.append(f"- **Fastest of the top 3:** {fastest_top3['model']} ({fastest_top3['fit_seconds']:.1f} s to fit).")
    notes.append(f"- **Largest train/test gap (overfitting):** {most_overfit['model']} (train {most_overfit['train_roc_auc']:.3f} vs test {most_overfit['test_roc_auc']:.3f}).")
    notes.append("- Precision, recall and F1 are for the default class at the 0.5 threshold. ROC AUC does not depend on the threshold, so it is the ranking metric.")

    path.write_text(
        "# UCI credit card default: algorithm comparison\n\n"
        "All models use the same preprocessing and the same stratified 80/20 split.\n\n"
        + markdown_table(table)
        + "\n\n"
        + "\n".join(notes)
        + "\n"
    )


def draw_chart(table: pd.DataFrame, path: Path) -> None:
    # Best model on top.
    data = table.iloc[::-1].reset_index(drop=True)
    n = len(data)
    fig, ax = plt.subplots(figsize=(8, 0.5 * n + 1.8), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    y = range(n)
    # Thin segment between the two markers shows the train/test gap.
    ax.hlines(y, data["test_roc_auc"], data["train_roc_auc"], color=GRID, linewidth=2, zorder=1)
    ax.scatter(data["train_roc_auc"], y, s=60, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3, label="Train")
    ax.scatter(data["test_roc_auc"], y, s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=4, label="Test")

    # Label the test value only (the number that decides the ranking).
    # It sits left of the leftmost marker so it never covers the train dot.
    for yi, test, train in zip(y, data["test_roc_auc"], data["train_roc_auc"]):
        ax.text(min(test, train) - 0.008, yi, f"{test:.3f}", ha="right", va="center", fontsize=9, color=INK)

    ax.set_yticks(list(y))
    ax.set_yticklabels(data["model"], fontsize=10, color=INK)
    low = min(data["test_roc_auc"].min(), data["train_roc_auc"].min())
    # A little room past 1.0 so a train score of exactly 1.0 is not cut in half.
    ax.set_xlim(max(0.5, low - 0.05), 1.015)
    ax.set_xlabel("ROC AUC (higher is better)", fontsize=10, color=MUTED)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    ax.set_title("Train vs test ROC AUC by algorithm", loc="left", fontsize=12, color=INK, pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=10, labelcolor=INK, handletextpad=0.3, columnspacing=1.5)

    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-upload", action="store_true", help="do not attach the report files to the MLflow run")
    args = parser.parse_args()

    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        sys.exit("Missing environment variables: " + ", ".join(missing) + "\nSee track.py for how to set them.")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"].rstrip("/"))

    table, parent_id, experiment_id = load_results()

    RESULTS_DIR.mkdir(exist_ok=True)
    report_path = RESULTS_DIR / "report.md"
    chart_path = RESULTS_DIR / "comparison.png"
    write_report(table, report_path)
    draw_chart(table, chart_path)

    print(report_path.read_text())
    print(f"saved: {report_path}\nsaved: {chart_path}")

    if not args.no_upload:
        client = MlflowClient()
        client.log_artifact(parent_id, str(report_path))
        client.log_artifact(parent_id, str(chart_path))
        uri = os.environ["MLFLOW_TRACKING_URI"].rstrip("/")
        print(f"attached to the parent run: {uri}/#/experiments/{experiment_id}/runs/{parent_id}")


if __name__ == "__main__":
    main()
