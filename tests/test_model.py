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

# Mock ML Model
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

# Fixtures
@pytest.fixture
def sample_customer():
    """Sample customer data for prediction."""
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
        "TotalCharges": 850.00,
    }


@pytest.fixture
def mock_ml_model():
    """Returns a mock ML model."""

    return MockMLModel(
        prediction=1,
        probabilities=[0.25, 0.75],
        classes=[0, 1]
    )

@pytest.fixture
def loaded_model(tmp_path, monkeypatch, mock_ml_model):
    """
    Returns a ChurnPredictionModel instance
    with a mocked trained model loaded.
    """
    model_file = tmp_path / "model.pkl"
    model_file.touch()

    model_instance = ChurnPredictionModel(
        model_path=model_file
    )

    monkeypatch.setattr(
        "app.model.joblib.load",
        lambda path: mock_ml_model
    )

    model_instance.load_model()

    return model_instance

# 1. Model Initialization Tests

def test_model_initialization(tmp_path):
    """Model should initialize without loading the model."""

    model_path = tmp_path / "model.pkl"

    model = ChurnPredictionModel(
        model_path=model_path
    )

    assert model.model is None
    assert model.model_path == model_path

def test_model_not_loaded_initially(tmp_path):
    """Model readiness should be False before loading."""

    model = ChurnPredictionModel(
        model_path=tmp_path / "model.pkl"
    )

    assert model.is_loaded() is False

# 2. Model Loading Tests
def test_model_load_success(tmp_path, monkeypatch, mock_ml_model):
    """Model should load successfully from the model file."""
    model_file = tmp_path / "model.pkl"
    model_file.touch()

    model = ChurnPredictionModel(
        model_path=model_file
    )

    monkeypatch.setattr(
        "app.model.joblib.load",
        lambda path: mock_ml_model
    )

    model.load_model()

    assert model.model is mock_ml_model
    assert model.is_loaded() is True

def test_model_file_not_found(tmp_path):
    """Loading should fail if the model file doesn't exist."""

    missing_model_path = tmp_path / "missing_model.pkl"

    model = ChurnPredictionModel(
        model_path=missing_model_path
    )

    with pytest.raises(FileNotFoundError):
        model.load_model()

def test_model_loading_failure(tmp_path, monkeypatch):
    """Loading should raise RuntimeError if joblib fails."""

    model_file = tmp_path / "model.pkl"
    model_file.touch()

    model = ChurnPredictionModel(
        model_path=model_file
    )

    def mock_load_failure(path):
        raise Exception("Corrupted model file")

    monkeypatch.setattr(
        "app.model.joblib.load",
        mock_load_failure
    )

    with pytest.raises(RuntimeError):
        model.load_model()

# 3. Model Readiness Tests
def test_model_is_loaded(loaded_model):
    """is_loaded() should return True after model loading."""
    assert loaded_model.is_loaded() is True

# 4. Input Validation Tests
def test_prediction_without_loaded_model(tmp_path, sample_customer):
    """Prediction should fail when model isn't loaded."""

    model = ChurnPredictionModel(
        model_path=tmp_path / "model.pkl"
    )

    with pytest.raises(RuntimeError):
        model.predict(sample_customer)

def test_prediction_with_empty_input(loaded_model):
    """Prediction should fail with an empty dictionary."""
    with pytest.raises(ValueError):
        loaded_model.predict({})

def test_prediction_with_invalid_input_type(loaded_model):
    """Prediction should reject invalid input types."""
    with pytest.raises((TypeError, ValueError)):
        loaded_model.predict(None)

# 5. Prediction Functionality Tests
def test_predict_churn(loaded_model, sample_customer):
    """Model should predict customer churn correctly."""
    result = loaded_model.predict(sample_customer)
    assert result["prediction"] == "Churn"

def test_predict_no_churn(tmp_path, monkeypatch, sample_customer):
    """Model should predict No Churn correctly."""

    model_file = tmp_path / "model.pkl"
    model_file.touch()

    mock_model = MockMLModel(
        prediction=0,
        probabilities=[0.80, 0.20],
        classes=[0, 1]
    )
    model = ChurnPredictionModel(
        model_path=model_file
    )
    monkeypatch.setattr(
        "app.model.joblib.load",
        lambda path: mock_model
    )
    model.load_model()
    result = model.predict(sample_customer)
    assert result["prediction"] == "No Churn"

def test_predict_calls_model_methods(
    loaded_model,
    sample_customer
):
    """Prediction should call predict and predict_proba."""

    loaded_model.predict(sample_customer)

    mock_model = loaded_model.model

    assert mock_model.predict_called is True
    assert mock_model.predict_proba_called is True

# 6. Prediction Output Tests
def test_prediction_output_structure(loaded_model, sample_customer):
    """Prediction should return the expected dictionary."""
    result = loaded_model.predict(sample_customer)

    expected_keys = {
        "prediction",
        "churn_probability",
        "confidence"
    }

    assert set(result.keys()) == expected_keys

def test_prediction_output_types(loaded_model, sample_customer):
    """Prediction output should contain correct data types."""
    result = loaded_model.predict(sample_customer)

    assert isinstance(result["prediction"], str)
    assert isinstance(
        result["churn_probability"],
        (float, int)
    )
    assert isinstance(
        result["confidence"],
        (float, int)
    )

# 7. Probability & Confidence Tests
def test_churn_probability(loaded_model, sample_customer):
    """Churn probability should match class 1 probability."""
    result = loaded_model.predict(sample_customer)

    assert result["churn_probability"] == 0.75

def test_prediction_confidence(loaded_model, sample_customer):
    """Confidence should be the maximum probability."""
    result = loaded_model.predict(sample_customer)

    assert result["confidence"] == 0.75

def test_probability_values_are_between_zero_and_one(loaded_model, sample_customer):
    """Probability and confidence should be within [0, 1]."""
    result = loaded_model.predict(sample_customer)

    assert 0 <= result["churn_probability"] <= 1
    assert 0 <= result["confidence"] <= 1

# 8. Error Handling Tests
def test_prediction_error_handling(
    tmp_path,
    monkeypatch,
    sample_customer
):
    """Unexpected ML errors should be wrapped as RuntimeError."""

    model_file = tmp_path / "model.pkl"
    model_file.touch()

    class BrokenMLModel:
        classes_ = np.array([0, 1])

        def predict(self, data):
            raise Exception("Internal model error")

        def predict_proba(self, data):
            return np.array([[0.25, 0.75]])

    broken_model = BrokenMLModel()

    model = ChurnPredictionModel(
        model_path=model_file
    )

    monkeypatch.setattr(
        "app.model.joblib.load",
        lambda path: broken_model
    )

    model.load_model()

    with pytest.raises(RuntimeError):
        model.predict(sample_customer)

# 9. Input Data Conversion Tests
def test_customer_data_converted_to_dataframe(loaded_model, sample_customer):
    """Customer input should be converted to DataFrame."""
    loaded_model.predict(sample_customer)
    received_data = loaded_model.model.received_data

    assert received_data is not None
    assert len(received_data) == 1
    assert "tenure" in received_data.columns
    assert received_data.iloc[0]["tenure"] == 12


    