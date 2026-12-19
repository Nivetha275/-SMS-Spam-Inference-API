
import sys

sys.path.insert(0, "/content/SMS-Spam-Inference-API")

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_invalid_message():
    response = client.post(
        "/predict",
        json={"message": ""}
    )
    assert response.status_code == 422


def test_missing_message():
    response = client.post(
        "/predict",
        json={}
    )
    assert response.status_code == 422


def test_prediction_success():
    response = client.post(
        "/predict",
        json={
            "message": "Congratulations! You won a free prize."
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in ["Spam", "Ham"]
    assert 0 <= data["probability"] <= 1
    assert 0 <= data["spam_probability"] <= 1
    assert 0 <= data["ham_probability"] <= 1

    assert abs(
        data["spam_probability"] + data["ham_probability"] - 1
    ) < 0.0001
