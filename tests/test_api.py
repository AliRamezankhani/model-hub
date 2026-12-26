import runpy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def client():
    # مدل نمونه را train کن تا تست به فایل‌های از پیش ساخته‌شده وابسته نباشد
    runpy.run_path(str(ROOT / "models" / "iris_classifier" / "train.py"))
    from app.main import app
    from app.core.registry import registry

    registry.scan()
    return TestClient(app)


def test_list_models(client):
    r = client.get("/api/models")
    assert r.status_code == 200
    ids = [m["id"] for m in r.json()]
    assert "iris_classifier" in ids


def test_model_detail_and_404(client):
    assert client.get("/api/models/iris_classifier").json()["framework"] == "sklearn"
    assert client.get("/api/models/nope").status_code == 404


def test_predict_single(client):
    body = {"inputs": {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}}
    r = client.post("/api/models/iris_classifier/predict", json=body)
    assert r.status_code == 200
    data = r.json()
    assert data["predictions"] == ["setosa"]
    assert abs(sum(data["probabilities"][0].values()) - 1) < 0.01


def test_predict_batch(client):
    rows = [
        {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
        {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.2, "petal_width": 2.3},
    ]
    r = client.post("/api/models/iris_classifier/predict", json={"inputs": rows})
    assert r.json()["predictions"] == ["setosa", "virginica"]


def test_predict_missing_field(client):
    r = client.post("/api/models/iris_classifier/predict", json={"inputs": {"sepal_length": 1}})
    assert r.status_code == 422


def test_predict_unknown_model(client):
    r = client.post("/api/models/nope/predict", json={"inputs": {}})
    assert r.status_code == 404


def test_datasets(client):
    assert client.get("/api/datasets").json()[0]["id"] == "iris"
    p = client.get("/api/datasets/iris/preview?rows=5").json()
    assert len(p["rows"]) == 5 and "species" in p["columns"]
    assert client.get("/api/datasets/iris/download").status_code == 200
    assert client.get("/api/datasets/nope/preview").status_code == 404


def test_pages(client):
    assert "Iris Classifier" in client.get("/").text
    assert client.get("/models/iris_classifier").status_code == 200
    assert client.get("/datasets/iris").status_code == 200
    assert client.get("/models/nope").status_code == 404


def test_reload(client):
    r = client.post("/api/reload")
    assert "iris_classifier" in r.json()["models"]
