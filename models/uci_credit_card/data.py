"""Step 2: load, clean and split the UCI credit card data.

Every later script imports from here, so all 10 models see exactly the same
rows in the same train/test split. Running it directly prints a summary:

    uv run python models/uci_credit_card/data.py
    uv run python models/uci_credit_card/data.py --data path/to/UCI_Credit_Card.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "default.payment.next.month"
ID_COLUMN = "ID"
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "datasets" / "uci_credit_card" / "data.csv"

# Codes stored as numbers but meaning categories (no order between them).
CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]

TEST_SIZE = 0.2
RANDOM_STATE = 42


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the undocumented category codes and drop the row counter.

    The dataset description only defines EDUCATION 1-4 and MARRIAGE 1-3.
    Values outside that (EDUCATION 0, 5, 6 and MARRIAGE 0) are folded into
    the "others" code, which is the usual treatment for this dataset.
    """
    df = df.copy()
    df = df.drop(columns=[ID_COLUMN], errors="ignore")
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def load_data(path: Path = DEFAULT_DATA) -> tuple[pd.DataFrame, pd.Series]:
    """Read the CSV and return the cleaned features X and the target y."""
    if not Path(path).exists():
        raise SystemExit(f"File not found: {path}\nPut the CSV there or pass --data.")
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise SystemExit(f"Target column '{TARGET}' not found.\nColumns: {list(df.columns)}")
    df = clean(df)
    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET])
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series):
    """Stratified train/test split with a fixed seed.

    Stratify keeps the default rate (about 22%) the same in both parts.
    """
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Scale the numeric columns and one-hot encode the category codes.

    This is NOT fitted here. Each model puts it in its own Pipeline, so it is
    fitted on training data only (inside cross-validation too) and nothing
    from the test set leaks in.
    """
    categorical = [c for c in CATEGORICAL if c in X.columns]
    numeric = [c for c in X.columns if c not in categorical]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="path to the CSV file")
    args = parser.parse_args()

    X, y = load_data(args.data)
    X_train, X_test, y_train, y_test = split_data(X, y)

    print(f"features: {X.shape[1]} columns")
    print(f"train: {len(X_train):,} rows, default rate {y_train.mean():.3f}")
    print(f"test : {len(X_test):,} rows, default rate {y_test.mean():.3f}")
    for col in ("EDUCATION", "MARRIAGE"):
        print(f"{col} codes after cleaning: {sorted(X[col].unique().tolist())}")

    prep = build_preprocessor(X_train)
    out = prep.fit_transform(X_train)
    print(f"matrix after preprocessing: {out.shape[0]:,} rows x {out.shape[1]} columns")
    print("train/test row overlap by index:", len(set(X_train.index) & set(X_test.index)))


if __name__ == "__main__":
    main()