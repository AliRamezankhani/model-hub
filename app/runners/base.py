from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from app.core.schemas import ModelManifest


class BaseRunner(ABC):
    """هر فریم‌ورک (sklearn, torch, ...) یک زیرکلاس از این است."""

    def __init__(self, manifest: ModelManifest, model_dir: Path):
        self.manifest = manifest
        self.model_dir = model_dir

    @abstractmethod
    def load(self) -> None:
        """مدل را از دیسک در حافظه بارگذاری می‌کند."""

    @abstractmethod
    def predict(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """
        ورودی: لیستی از دیکشنری‌ها (هر کدام یک نمونه).
        خروجی: {"predictions": [...], "probabilities": [...] | None}
        """

    def unload(self) -> None:
        """آزاد کردن حافظه (در صورت نیاز override شود)."""
