import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.config import settings
from app.core.registry import registry
from app.core.schemas import DatasetManifest

router = APIRouter(prefix="/api", tags=["datasets"])


def _find(dataset_id: str):
    found = registry.get_dataset(dataset_id)
    if not found:
        raise HTTPException(404, f"Dataset «{dataset_id}» not found")
    manifest, folder = found
    path = (folder / manifest.file).resolve()
    # جلوگیری از path traversal: فایل باید داخل پوشه‌ی دیتاست باشد
    if folder.resolve() not in path.parents or not path.exists():
        raise HTTPException(404, "Dataset file not found")
    return manifest, path


@router.get("/datasets", response_model=list[DatasetManifest])
def list_datasets():
    return registry.list_datasets()


@router.get("/datasets/{dataset_id}", response_model=DatasetManifest)
def get_dataset(dataset_id: str):
    return _find(dataset_id)[0]


@router.get("/datasets/{dataset_id}/preview")
def preview(dataset_id: str, rows: int = settings.preview_rows):
    manifest, path = _find(dataset_id)
    rows = max(1, min(rows, 1000))
    # nrows: فایل بزرگ کامل خوانده نمی‌شود
    df = pd.read_csv(path, nrows=rows)
    df = df.astype(object).where(df.notna(), None)
    return {
        "id": manifest.id,
        "columns": list(df.columns),
        "rows": df.values.tolist(),
        "size_bytes": path.stat().st_size,
    }


@router.get("/datasets/{dataset_id}/download")
def download(dataset_id: str):
    manifest, path = _find(dataset_id)
    return FileResponse(path, filename=path.name, media_type="text/csv")
