from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.runners.base import BaseRunner


def _py(v: Any) -> Any:
    """numpy → نوع‌های ساده‌ی پایتون تا JSON شود."""
    return v.item() if isinstance(v, np.generic) else v


class SklearnRunner(BaseRunner):
    def load(self) -> None:
        path = self.model_dir / self.manifest.artifact
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        self.model = joblib.load(path)

    def _frame(self, rows: list[dict[str, Any]]) -> pd.DataFrame:
        fields = self.manifest.input_schema.fields
        if not fields:
            return pd.DataFrame(rows)

        cols = [f.name for f in fields]
        missing = [c for c in cols if any(c not in r for r in rows)]
        if missing:
            raise ValueError(f"Missing input fields: {missing}")

        df = pd.DataFrame(rows)[cols]
        for f in fields:
            if f.type in ("float", "int"):
                df[f.name] = pd.to_numeric(df[f.name], errors="raise")
        return df

    def _label(self, y: Any) -> Any:
        labels = self.manifest.output_labels
        if labels is not None:
            try:
                return labels[int(y)]
            except (ValueError, TypeError, IndexError):
                pass
        return _py(y)

    def predict(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        df = self._frame(rows)
        preds = self.model.predict(df)
        out: dict[str, Any] = {"predictions": [self._label(p) for p in preds], "probabilities": None}

        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(df)
            classes = getattr(self.model, "classes_", range(proba.shape[1]))
            names = [str(self._label(c)) for c in classes]
            out["probabilities"] = [
                {n: round(float(p), 4) for n, p in zip(names, row)} for row in proba
            ]
        return out

    def unload(self) -> None:
        self.model = None
