from fastapi import APIRouter, HTTPException

from app.core.loader import loader
from app.core.registry import registry
from app.core.schemas import ModelManifest

router = APIRouter(prefix="/api", tags=["models"])


@router.get("/models", response_model=list[ModelManifest])
def list_models(tag: str | None = None, task: str | None = None):
    items = registry.list_models()
    if tag:
        items = [m for m in items if tag in m.tags]
    if task:
        items = [m for m in items if m.task == task]
    return items


@router.get("/models/{model_id}", response_model=ModelManifest)
def get_model(model_id: str):
    found = registry.get_model(model_id)
    if not found:
        raise HTTPException(404, f"Model «{model_id}» not found")
    return found[0]


@router.post("/reload")
def reload_registry():
    """بعد از اضافه یا train مجدد یک مدل، بدون ری‌استارت سرور صدا بزن."""
    registry.scan()
    loader.clear()
    return {
        "models": [m.id for m in registry.list_models()],
        "datasets": [d.id for d in registry.list_datasets()],
    }


@router.get("/status")
def status():
    return {"loaded_models": loader.loaded_ids(), "max_loaded": loader.max_loaded}
