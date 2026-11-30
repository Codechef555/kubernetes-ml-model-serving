"""
Unit tests for the churn prediction model.

Tests:
- Model loading
- Model loading failures
- Model readiness
- Input validation
- Prediction functionality
- Prediction output structure
- Churn probability and confidence
- Prediction error handling
"""

import pytest
import numpy as np
from app.model import ChurnPredictionModel


# ---------------------------------------------------------
# Mock ML Model
# ---------------------------------------------------------

class MockMLModel:
    """Mock machine learning model for testing."""

    def __init__(self, prediction=1, probabilities=None, classes=None):
        self.prediction = prediction

        self.probabilities = probabilities or [0.25, 0.75]

        self.classes_ = (
            np.array(classes)
            if classes is not None
            else np.array([0, 1])
        )

        self.predict_called = False
        self.predict_proba_called = False
        self.received_data = None

    def predict(self, data):
        self.predict_called = True
        self.received_data = data

        return np.array([self.prediction])

    def predict_proba(self, data):
        self.predict_proba_called = True
        self.received_data = data

        return np.array([self.probabilities])