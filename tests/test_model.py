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