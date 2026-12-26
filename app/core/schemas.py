from typing import Any, Literal

from pydantic import BaseModel, Field


class FieldSpec(BaseModel):
    name: str
    type: Literal["float", "int", "str", "bool"] = "float"
    label: str | None = None
    min: float | None = None
    max: float | None = None
    default: Any | None = None
    # For type "str": render a dropdown with these options instead of a free-text input
    choices: list[str] | None = None


class InputSchema(BaseModel):
    type: Literal["tabular", "text"] = "tabular"
    fields: list[FieldSpec] = Field(default_factory=list)


class ModelManifest(BaseModel):
    id: str
    name: str
    description: str = ""
    framework: str = "sklearn"
    task: str = "classification"
    artifact: str = "model.joblib"
    dataset: str | None = None
    version: str = "1"
    input_schema: InputSchema = Field(default_factory=InputSchema)
    output_labels: list[str] | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class DatasetManifest(BaseModel):
    id: str
    name: str
    description: str = ""
    file: str = "data.csv"
    target: str | None = None
    tags: list[str] = Field(default_factory=list)


class PredictRequest(BaseModel):
    # مثال: {"inputs": {"sepal_length": 5.1, ...}}  یا لیستی از این‌ها برای batch
    inputs: dict[str, Any] | list[dict[str, Any]]


class PredictResponse(BaseModel):
    model_id: str
    predictions: list[Any]
    probabilities: list[dict[str, float]] | None = None
