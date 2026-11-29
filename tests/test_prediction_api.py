
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer

from app.main import app


@pytest.fixture
def client():
    # 确保测试时执行 FastAPI lifespan
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_features():
    dataset = load_breast_cancer()
    return dataset.data[0].tolist()


def test_predict_success(client, valid_features):
    response = client.post(
        "/predict",
        json={"features": valid_features},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in ["malignant", "benign"]
    assert 0.0 <= data["probability"] <= 1.0
    assert data["model_version"] == "v1"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"features": [1.0, 2.0, 3.0]},
        {"features": [1.0] * 31},
        {"features": [1.0] * 29 + ["invalid"]},
    ],
)
def test_predict_invalid_input(client, payload):
    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_prediction_consistency(client, valid_features):
    response = client.post(
        "/predict",
        json={"features": valid_features},
    )

    assert response.status_code == 200

    service = client.app.state.model_service

    expected = service.predict(valid_features)
    actual = response.json()

    assert actual["prediction"] == expected["prediction"]
    assert actual["probability"] == pytest.approx(
        expected["probability"]
    )
    assert actual["model_version"] == expected["model_version"]

def test_known_sample_prediction(client, valid_features):
    response = client.post(
        "/predict",
        json={"features": valid_features},
    )

    assert response.status_code == 200
    assert response.json()["prediction"] == "malignant"
