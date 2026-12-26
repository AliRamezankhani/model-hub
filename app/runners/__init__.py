from app.runners.base import BaseRunner
from app.runners.sklearn_runner import SklearnRunner

# برای اضافه کردن فریم‌ورک جدید (torch, tf, hf, ...) فقط یک runner بنویس
# و اینجا ثبتش کن؛ بقیه‌ی پروژه نیازی به تغییر ندارد.
RUNNERS: dict[str, type[BaseRunner]] = {
    "sklearn": SklearnRunner,
}

__all__ = ["RUNNERS", "BaseRunner", "SklearnRunner"]
