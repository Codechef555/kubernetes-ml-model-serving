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

