"""اسکن پوشه‌های models/ و datasets/ و خواندن manifest.yaml هر کدام."""

import logging
from pathlib import Path
from threading import RLock

import yaml
from pydantic import ValidationError

from app.config import settings
from app.core.schemas import DatasetManifest, ModelManifest

log = logging.getLogger("hub.registry")

MANIFEST_NAME = "manifest.yaml"


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Registry:
    def __init__(self, models_dir: Path, datasets_dir: Path):
        self.models_dir = models_dir
        self.datasets_dir = datasets_dir
        self._models: dict[str, tuple[ModelManifest, Path]] = {}
        self._datasets: dict[str, tuple[DatasetManifest, Path]] = {}
        self._lock = RLock()
        self.scan()

    def scan(self) -> None:
        """همه‌ی manifestها را دوباره می‌خواند. manifest خراب فقط نادیده گرفته می‌شود."""
        models: dict[str, tuple[ModelManifest, Path]] = {}
        datasets: dict[str, tuple[DatasetManifest, Path]] = {}

        for folder in sorted(self.models_dir.glob("*/")):
            mf = folder / MANIFEST_NAME
            if not mf.exists():
                continue
            try:
                m = ModelManifest(**{"id": folder.name, **_read_yaml(mf)})
                models[m.id] = (m, folder)
            except (ValidationError, yaml.YAMLError, TypeError) as e:
                log.warning("manifest مدل %s معتبر نیست: %s", folder.name, e)

        for folder in sorted(self.datasets_dir.glob("*/")):
            mf = folder / MANIFEST_NAME
            if not mf.exists():
                continue
            try:
                d = DatasetManifest(**{"id": folder.name, **_read_yaml(mf)})
                datasets[d.id] = (d, folder)
            except (ValidationError, yaml.YAMLError, TypeError) as e:
                log.warning("manifest دیتاست %s معتبر نیست: %s", folder.name, e)

        with self._lock:
            self._models, self._datasets = models, datasets

    # ---- models ----
    def list_models(self) -> list[ModelManifest]:
        with self._lock:
            return [m for m, _ in self._models.values()]

    def get_model(self, model_id: str) -> tuple[ModelManifest, Path] | None:
        with self._lock:
            return self._models.get(model_id)

    # ---- datasets ----
    def list_datasets(self) -> list[DatasetManifest]:
        with self._lock:
            return [d for d, _ in self._datasets.values()]

    def get_dataset(self, dataset_id: str) -> tuple[DatasetManifest, Path] | None:
        with self._lock:
            return self._datasets.get(dataset_id)


registry = Registry(settings.models_dir, settings.datasets_dir)
