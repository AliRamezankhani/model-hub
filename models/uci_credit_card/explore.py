"""Step 1: look at the UCI credit card data before modelling anything.

Run from the project root:

    uv run python models/uci_credit_card/explore.py
    uv run python models/uci_credit_card/explore.py --data path/to/UCI_Credit_Card.csv

It only reads the CSV and prints facts. Nothing is written or changed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

TARGET = "default.payment.next.month"
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "datasets" / "uci_credit_card" / "data.csv"


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="path to the CSV file")
    args = parser.parse_args()

    if not args.data.exists():
        sys.exit(f"File not found: {args.data}\nPut the CSV there or pass --data.")

    df = pd.read_csv(args.data)
    if TARGET not in df.columns:
        sys.exit(f"Target column '{TARGET}' not found.\nColumns: {list(df.columns)}")

    pay_cols = [c for c in df.columns if c.startswith("PAY_") and not c.startswith("PAY_AMT")]
    bill_cols = [c for c in df.columns if c.startswith("BILL_AMT")]
    amt_cols = [c for c in df.columns if c.startswith("PAY_AMT")]

    section("Shape")
    print(f"{df.shape[0]:,} rows x {df.shape[1]} columns")

    section("Column types")
    print(df.dtypes.value_counts().to_string())
    non_numeric = df.select_dtypes(exclude="number").columns.tolist()
    print("non-numeric columns:", non_numeric or "none")

    section("Missing values")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string() if missing.any() else "none")

    section("Duplicates")
    print("duplicate rows (all columns):", int(df.duplicated().sum()))
    if "ID" in df.columns:
        print("duplicate IDs:", int(df["ID"].duplicated().sum()))
        features = df.drop(columns=["ID"])
        print("duplicate rows ignoring ID:", int(features.duplicated().sum()))

    section("Target")
    counts = df[TARGET].value_counts().sort_index()
    rates = df[TARGET].value_counts(normalize=True).sort_index()
    for value in counts.index:
        print(f"{TARGET} = {value}: {counts[value]:,} ({rates[value]:.1%})")
    print(f"majority-class baseline accuracy: {rates.max():.1%}")

    section("Categorical codes (value counts)")
    for col in ("SEX", "EDUCATION", "MARRIAGE"):
        if col in df.columns:
            print(f"\n{col}:")
            print(df[col].value_counts().sort_index().to_string())

    section("Payment status columns (PAY_*)")
    if pay_cols:
        print("columns:", pay_cols)
        values = pd.unique(df[pay_cols].to_numpy().ravel())
        print("distinct values:", sorted(int(v) for v in values))
    else:
        print("none found")

    section("Amounts")
    if bill_cols or amt_cols:
        summary = df[bill_cols + amt_cols].describe().T[["min", "mean", "50%", "max"]]
        print(summary.round(0).to_string())
        if bill_cols:
            print("\nnegative bill amounts:", int((df[bill_cols] < 0).sum().sum()))
    if "LIMIT_BAL" in df.columns:
        print("\nLIMIT_BAL:")
        print(df["LIMIT_BAL"].describe().round(0).to_string())

    if "AGE" in df.columns:
        section("Age")
        print(df["AGE"].describe().round(1).to_string())

    section("Default rate by group")
    for col in ("SEX", "EDUCATION", "MARRIAGE"):
        if col in df.columns:
            print(f"\n{col}:")
            print(df.groupby(col)[TARGET].agg(rows="size", default_rate="mean").round(3).to_string())
    if pay_cols:
        first = pay_cols[0]
        print(f"\n{first}:")
        print(df.groupby(first)[TARGET].agg(rows="size", default_rate="mean").round(3).to_string())


if __name__ == "__main__":
    main()