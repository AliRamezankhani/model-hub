from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """تنظیمات پروژه. با متغیر محیطی HUB_... هم قابل تغییر است."""

    models_dir: Path = BASE_DIR / "models"
    datasets_dir: Path = BASE_DIR / "datasets"
    max_loaded_models: int = 3  # سقف مدل‌های همزمان در RAM (LRU)
    preview_rows: int = 100

    model_config = SettingsConfigDict(env_prefix="HUB_")


settings = Settings()
