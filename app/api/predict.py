from fastapi import APIRouter, HTTPException

from app.core.loader import ModelNotFound, UnsupportedFramework, loader
from app.core.schemas import PredictRequest, PredictResponse

router = APIRouter(prefix="/api", tags=["predict"])


# عمداً def معمولی (نه async): FastAPI آن را در threadpool اجرا می‌کند
# و پیش‌بینی سنگین event loop را بلاک نمی‌کند.
@router.post("/models/{model_id}/predict", response_model=PredictResponse)
def predict(model_id: str, body: PredictRequest):
    try:
        runner = loader.get(model_id)
    except ModelNotFound:
        raise HTTPException(404, f"Model «{model_id}» not found")
    except UnsupportedFramework as e:
        raise HTTPException(501, f"Framework «{e}» not supported")
    except FileNotFoundError as e:
        raise HTTPException(500, str(e))

    rows = body.inputs if isinstance(body.inputs, list) else [body.inputs]
    try:
        result = runner.predict(rows)
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(422, f"Invalid input: {e}")

    return PredictResponse(model_id=model_id, **result)
