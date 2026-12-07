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