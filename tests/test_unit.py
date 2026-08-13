"""
Unit Tests
==========
Tests individual components in isolation.
Covers: DataIngestor, FeatureEngineer, ModelTrainer, ModelInference
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import DataConfig, ModelConfig  # noqa: E402
from src.data_ingestion import DataIngestor  # noqa: E402
from src.feature_engineering import FeatureEngineer  # noqa: E402
from src.model_trainer import ModelTrainer  # noqa: E402

# ============================================================
# Test Fixtures
# ============================================================


def get_sample_data():
    """Return a small sample dataset for testing."""
    return {
        "make": ["Toyota", "Honda", "Ford", "Toyota", "Honda", "BMW"],
        "model": ["Camry", "Civic", "Figo", "Corolla", "City", "X3"],
        "year": [2018, 2019, 2017, 2020, 2016, 2021],
        "mileage": [45000, 30000, 60000, 15000, 80000, 20000],
        "fuel_type": ["Petrol", "Petrol", "Diesel", "Petrol", "Diesel", "Diesel"],
        "transmission": [
            "Automatic",
            "Manual",
            "Manual",
            "Automatic",
            "Manual",
            "Automatic",
        ],
        "condition": ["Good", "Excellent", "Fair", "Excellent", "Good", "Excellent"],
        "engine_capacity": [2.5, 1.8, 1.2, 1.8, 1.5, 2.0],
        "ownership": ["First", "First", "Second", "First", "Second", "First"],
        "location": ["Delhi", "Mumbai", "Pune", "Delhi", "Chennai", "Bangalore"],
        "price": [18000, 19500, 12000, 23000, 11000, 42000],
    }


@pytest.fixture
def sample_df():
    return pd.DataFrame(get_sample_data())


@pytest.fixture
def data_config():
    return DataConfig()


@pytest.fixture
def model_config():
    return ModelConfig()


@pytest.fixture
def data_ingestor(data_config):
    return DataIngestor(config=data_config)


@pytest.fixture
def feature_engineer(data_config):
    return FeatureEngineer(config=data_config)


@pytest.fixture
def model_trainer(model_config, data_config):
    return ModelTrainer(model_config=model_config, data_config=data_config)


# ============================================================
# Unit Tests: DataIngestor
# ============================================================


class TestDataIngestor:
    """Unit tests for DataIngestor class."""

    def test_load_from_dataframe_success(self, data_ingestor, sample_df):
        """Test successful DataFrame loading."""
        result = data_ingestor.load_from_dataframe(sample_df)
        assert len(result) == 6
        assert "price" in result.columns

    def test_load_from_dataframe_empty(self, data_ingestor):
        """Test that empty DataFrame raises ValueError."""
        empty_df = pd.DataFrame()
        with pytest.raises(ValueError, match="empty"):
            data_ingestor.load_from_dataframe(empty_df)

    def test_load_from_dict_success(self, data_ingestor):
        """Test loading from dictionary."""
        data = get_sample_data()
        result = data_ingestor.load_from_dict(data)
        assert len(result) == 6

    def test_validate_schema_missing_columns(self, data_ingestor):
        """Test schema validation with missing columns."""
        incomplete_df = pd.DataFrame({"make": ["Toyota"], "year": [2020]})
        with pytest.raises(ValueError, match="Missing required columns"):
            data_ingestor.load_from_dataframe(incomplete_df)

    def test_check_data_quality(self, data_ingestor, sample_df):
        """Test data quality check returns expected structure."""
        report = data_ingestor.check_data_quality(sample_df)
        assert "total_rows" in report
        assert "missing_values" in report
        assert "duplicate_rows" in report
        assert report["total_rows"] == 6

    def test_split_features_target(self, data_ingestor, sample_df):
        """Test feature-target split."""
        X, y = data_ingestor.split_features_target(sample_df)
        assert "price" not in X.columns
        assert len(y) == 6
        assert y.name == "price"

    def test_split_features_target_missing_column(self, data_ingestor):
        """Test split raises error when target column is missing."""
        df = pd.DataFrame({"make": ["Toyota"], "year": [2020]})
        with pytest.raises(ValueError, match="Target column"):
            data_ingestor.split_features_target(df)

    def test_validate_input_ranges_valid(self, data_ingestor, sample_df):
        """Test range validation on valid data."""
        result = data_ingestor.validate_input_ranges(sample_df)
        assert result["valid"] is True
        assert len(result["warnings"]) == 0

    def test_validate_input_ranges_invalid_year(self, data_ingestor):
        """Test range validation detects invalid year."""
        df = pd.DataFrame({"year": [1950], "mileage": [1000], "engine_capacity": [2.0]})
        result = data_ingestor.validate_input_ranges(df)
        assert result["valid"] is False
        assert len(result["warnings"]) > 0


# ============================================================
# Unit Tests: FeatureEngineer
# ============================================================


class TestFeatureEngineer:
    """Unit tests for FeatureEngineer class."""

    def test_build_numeric_pipeline(self, feature_engineer):
        """Test numeric pipeline has imputer and scaler."""
        pipeline = feature_engineer.build_numeric_pipeline()
        step_names = [name for name, _ in pipeline.steps]
        assert "imputer" in step_names
        assert "scaler" in step_names

    def test_build_categorical_pipeline(self, feature_engineer):
        """Test categorical pipeline has imputer and encoder."""
        pipeline = feature_engineer.build_categorical_pipeline()
        step_names = [name for name, _ in pipeline.steps]
        assert "imputer" in step_names
        assert "encoder" in step_names

    def test_build_preprocessor(self, feature_engineer):
        """Test preprocessor builds successfully."""
        preprocessor = feature_engineer.build_preprocessor()
        assert preprocessor is not None
        assert len(preprocessor.transformers) == 2

    def test_validate_features_success(self, feature_engineer, sample_df):
        """Test feature validation passes for valid data."""
        assert feature_engineer.validate_features(sample_df) is True

    def test_validate_features_missing(self, feature_engineer):
        """Test feature validation fails for missing features."""
        incomplete_df = pd.DataFrame({"year": [2020]})
        with pytest.raises(ValueError, match="Missing required features"):
            feature_engineer.validate_features(incomplete_df)

    def test_get_feature_names(self, feature_engineer):
        """Test get_feature_names returns correct list."""
        names = feature_engineer.get_feature_names()
        assert "year" in names
        assert "make" in names
        assert "engine_capacity" in names


# ============================================================
# Unit Tests: ModelTrainer
# ============================================================


class TestModelTrainer:
    """Unit tests for ModelTrainer class."""

    def test_split_data(self, model_trainer, sample_df):
        """Test train/test splitting."""
        X = sample_df.drop("price", axis=1)
        y = sample_df["price"]
        X_train, X_test, y_train, y_test = model_trainer.split_data(X, y)
        assert len(X_train) + len(X_test) == len(X)
        assert len(y_train) + len(y_test) == len(y)

    def test_split_data_empty(self, model_trainer):
        """Test split raises error on empty data."""
        X = pd.DataFrame()
        y = pd.Series(dtype=float)
        with pytest.raises(ValueError, match="empty"):
            model_trainer.split_data(X, y)

    def test_build_pipeline(self, model_trainer):
        """Test pipeline builds successfully."""
        pipeline = model_trainer.build_pipeline()
        assert pipeline is not None
        step_names = [name for name, _ in pipeline.steps]
        assert "preprocessor" in step_names
        assert "regressor" in step_names

    def test_train_and_predict(self, model_trainer, sample_df):
        """Test full training cycle."""
        X = sample_df.drop("price", axis=1)
        y = sample_df["price"]
        model_trainer.build_pipeline()
        model_trainer.train(X, y)
        assert model_trainer.pipeline is not None

    def test_evaluate(self, model_trainer, sample_df):
        """Test evaluation returns metrics."""
        X = sample_df.drop("price", axis=1)
        y = sample_df["price"]
        model_trainer.build_pipeline()
        model_trainer.train(X, y)
        metrics = model_trainer.evaluate(X, y)
        assert "mae" in metrics
        assert "rmse" in metrics
        assert "r2_score" in metrics
        assert "mape" in metrics

    def test_evaluate_without_training(self, model_trainer, sample_df):
        """Test evaluate raises error if not trained."""
        X = sample_df.drop("price", axis=1)
        y = sample_df["price"]
        with pytest.raises(RuntimeError, match="not trained"):
            model_trainer.evaluate(X, y)

    def test_save_and_load_model(self, model_trainer, sample_df, tmp_path):
        """Test model save and load cycle."""
        X = sample_df.drop("price", axis=1)
        y = sample_df["price"]
        model_trainer.build_pipeline()
        model_trainer.train(X, y)

        filepath = str(tmp_path / "test_model.pkl")
        model_trainer.save_model(filepath)

        loaded = ModelTrainer.load_model(filepath)
        assert loaded is not None
        preds = loaded.predict(X)
        assert len(preds) == len(X)

    def test_save_without_training(self, model_trainer):
        """Test save raises error if not trained."""
        with pytest.raises(RuntimeError, match="not trained"):
            model_trainer.save_model("test.pkl")
