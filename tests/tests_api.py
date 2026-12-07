"""
API tests for the FastAPI Customer Churn Prediction Service.

Tests:
- Root endpoint
- Health check
- Readiness check
- Model information
- Successful predictions
- Invalid input validation
- Model unavailable responses
- Prediction error handling
"""
import pytest
from fastapi.testclient import TestClient
from app import main

#Sample Customer Data
@pytest.fixture
def sample_customer():
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "Yes",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.50,
        "TotalCharges": 850.00
    }

#Mock Model Output
@pytest.fixture
def mock_prediction():
    return {
        "prediction": "Churn",
        "churn_probability": 0.75,
        "confidence": 0.75
    }

#Test Client 
@pytest.fixture
def client(monkeypatch, mock_prediction):
    """
    Creates a FastAPI test client with a mocked model.

    The real ML model is not loaded during API tests.
    """
    monkeypatch.setattr(
        main.churn_model,
        "load_model",
        lambda: None
    )

    monkeypatch.setattr(
        main.churn_model,
        "is_loaded",
        lambda: True
    )

    monkeypatch.setattr(
        main.churn_model,
        "predict",
        lambda customer_data: mock_prediction
    )

    with TestClient(main.app) as test_client:
        yield test_client

# 1. Root Endpoint Tests
def test_root_endpoint(client):
    """Root endpoint should return HTTP 200."""
    response = client.get("/")
    assert response.status_code == 200

#2. Health Check Tests
def test_health_check(client):
    """Health endpoint should return HTTP 200."""

    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()

    assert "status" in data
    assert "message" in data

# 3. Readiness Check Tests
def test_readiness_check(client):
    """Readiness endpoint should return HTTP 200."""
    response = client.get("/ready")
    assert response.status_code == 200

def test_readiness_when_model_not_loaded(monkeypatch):
    """Readiness should fail when the model is unavailable."""
    monkeypatch.setattr(
        main.churn_model,
        "load_model",
        lambda: None
    )
    monkeypatch.setattr(
        main.churn_model,
        "is_loaded",
        lambda: False
    )
    with TestClient(main.app) as test_client:
        response = test_client.get("/ready")

    assert response.status_code == 503

# 4. Model Information Tests
def test_model_info(client):
    """Model information endpoint should return HTTP 200."""

    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()

    assert "model_name" in data
    assert "model_status" in data
    assert "target_column" in data
    assert "supported_predictions" in data

def test_model_info_when_model_not_loaded(monkeypatch):
    """Model information should return 503 when unloaded."""
    monkeypatch.setattr(
        main.churn_model,
        "load_model",
        lambda: None
    )
    monkeypatch.setattr(
        main.churn_model,
        "is_loaded",
        lambda: False
    )
    with TestClient(main.app) as test_client:
        response = test_client.get("/model-info")
    assert response.status_code == 503

# 5. Successful Prediction Tests
def test_successful_prediction(client, sample_customer):
    """Valid customer data should generate a prediction."""
    response = client.post(
        "/predict",
        json=sample_customer
    )
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "Churn"
    assert data["churn_probability"] == 0.75
    assert data["confidence"] == 0.75

def test_prediction_response_structure(client, sample_customer):
    """Prediction response should contain expected fields."""
    response = client.post(
        "/predict",
        json=sample_customer
    )
    data = response.json()
    expected_fields = {
        "prediction",
        "churn_probability",
        "confidence",
        "message"
    }
    assert expected_fields.issubset(data.keys())

def test_no_churn_prediction(monkeypatch, sample_customer):
    """API should return No Churn when predicted by the model."""
    monkeypatch.setattr(
        main.churn_model,
        "load_model",
        lambda: None
    )
    monkeypatch.setattr(
        main.churn_model,
        "is_loaded",
        lambda: True
    )
    monkeypatch.setattr(
        main.churn_model,
        "predict",
        lambda customer_data: {
            "prediction": "No Churn",
            "churn_probability": 0.20,
            "confidence": 0.80
        }
    )
    with TestClient(main.app) as test_client:
        response = test_client.post(
            "/predict",
            json=sample_customer
        )
    assert response.status_code == 200
    assert response.json()["prediction"] == "No Churn"

# 6. Invalid Input Tests
def test_invalid_customer_input(client):
    """Invalid input should return HTTP 422."""
    invalid_data = {
        "gender": "InvalidGender",
        "tenure": -10
    }
    response = client.post(
        "/predict",
        json=invalid_data
    )
    assert response.status_code == 422
