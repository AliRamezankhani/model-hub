from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api import datasets, models, predict
from app.core.registry import registry

WEB_DIR = Path(__file__).parent / "web"

app = FastAPI(title="Model Hub", version="0.1.0")
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
templates = Jinja2Templates(directory=WEB_DIR / "templates")

app.include_router(models.router)
app.include_router(predict.router)
app.include_router(datasets.router)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {"models": registry.list_models(), "datasets": registry.list_datasets()},
    )


@app.get("/models/{model_id}", response_class=HTMLResponse, include_in_schema=False)
def model_page(request: Request, model_id: str):
    found = registry.get_model(model_id)
    if not found:
        raise HTTPException(404, "Model not found")
    manifest, _ = found
    ds = registry.get_dataset(manifest.dataset)[0] if manifest.dataset and registry.get_dataset(manifest.dataset) else None
    return templates.TemplateResponse(
        request,
        "model.html",
        {"m": manifest, "dataset": ds, "schema": manifest.model_dump()["input_schema"]},
    )


@app.get("/datasets/{dataset_id}", response_class=HTMLResponse, include_in_schema=False)
def dataset_page(request: Request, dataset_id: str):
    found = registry.get_dataset(dataset_id)
    if not found:
        raise HTTPException(404, "Dataset not found")
    return templates.TemplateResponse(request, "dataset.html", {"d": found[0]})
