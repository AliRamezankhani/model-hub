# Model Hub

یک رابط وب (FastAPI) برای نگهداری و تست مدل‌های train‌شده و دیتاست‌هایشان در یک پروژه‌ی مستقل.
هر مدل با یک `manifest.yaml` خودش را معرفی می‌کند؛ رابط کاربری و فرم تست خودکار از روی آن ساخته می‌شود.

## راه‌اندازی

با [uv](https://docs.astral.sh/uv/) (اگر نصب نداری: `pip install uv` یا راهنمای نصب سایت uv):

```bash
uv sync                                        # ساخت .venv و نصب وابستگی‌ها از uv.lock
uv run python models/iris_classifier/train.py  # مدل و دیتاست نمونه را می‌سازد
uv run uvicorn app.main:app --reload
```

نیازی به `activate` نیست؛ `uv run` خودش از `.venv` استفاده می‌کند.
بعد برو به http://127.0.0.1:8000 (مستندات API: `/docs`).

### مدیریت وابستگی‌ها

```bash
uv add torch                 # اضافه کردن پکیج (pyproject.toml و uv.lock خودکار به‌روز می‌شوند)
uv add --dev ruff            # پکیج فقط برای توسعه
uv remove <package>
```

## ساختار

```
app/
  main.py            ساخت اپ، صفحات HTML
  config.py          مسیرها و سقف مدل‌های لودشده (HUB_MAX_LOADED_MODELS)
  core/              registry (اسکن manifestها)، loader (lazy + LRU)، schemas
  runners/           یک runner برای هر فریم‌ورک (فعلاً sklearn)
  api/               endpointهای models / predict / datasets
  web/               templates و static
models/<id>/         manifest.yaml + فایل مدل + train.py
datasets/<id>/       manifest.yaml + data.csv
tests/
```

## اضافه کردن مدل جدید

۱. پوشه‌ی `models/<model_id>/` بساز.
۲. در `train.py` مدل را train کن، با `joblib.dump` ذخیره کن و `manifest.yaml` را بنویس
   (`models/iris_classifier/train.py` را کپی کن و تغییر بده).
۳. سرور را ری‌استارت کن، یا در UI «بارگذاری مجدد» بزن، یا `POST /api/reload`.

### فیلدهای manifest مدل

| فیلد | توضیح |
|---|---|
| `name`, `description`, `tags`, `task`, `version` | نمایش در UI |
| `framework` | تعیین runner (`sklearn`) |
| `artifact` | نام فایل مدل داخل همان پوشه |
| `dataset` | شناسه‌ی پوشه‌ی دیتاست مرتبط |
| `input_schema.fields` | فیلدهای فرم: `name`, `type` (float/int/str/bool), `label`, `min`, `max`, `default` |
| `output_labels` | اگر مدل شماره‌ی کلاس می‌دهد، نام کلاس‌ها به ترتیب |
| `metrics` | مثلاً `{accuracy: 0.96}` |

## اضافه کردن فریم‌ورک جدید (PyTorch، TF، ...)

یک کلاس از `BaseRunner` بساز (`load` و `predict`) و در `app/runners/__init__.py` داخل `RUNNERS` ثبتش کن.
در manifest هم `framework: torch` بگذار. چیز دیگری نیاز به تغییر ندارد.

## نکات

- مدل‌ها فقط در اولین درخواست لود می‌شوند و حداکثر `HUB_MAX_LOADED_MODELS` (پیش‌فرض ۳) مدل همزمان در RAM می‌مانند.
- `predict` عمداً `def` معمولی است تا در threadpool اجرا شود و سرور را بلاک نکند.
- فایل‌های `.joblib` را فقط از منبع مورد اعتماد لود کن (pickle می‌تواند کد اجرا کند).
- تست: `uv run pytest`
