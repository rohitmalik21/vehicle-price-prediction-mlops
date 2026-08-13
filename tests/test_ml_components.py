"""
ML Component Tests
==================
Tests specific to ML training and inference behavior.
Covers Assignment Objective 2, Points 7 and 8a:
  - Testing model training (overfitting on small batch, loss decreases)
  - Testing model inference (output shape/range, directional tests)
  - Model Quality Metrics (R2, MAE)
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import ModelConfig  # noqa: E402
from src.model_trainer import ModelTrainer  # noqa: E402

# ============================================================
# Test Fixtures
# ============================================================


def get_training_data():
    """Return full training dataset."""
    return {
        "make": [
            "Toyota",
            "Honda",
            "Ford",
            "Toyota",
            "Honda",
            "BMW",
            "Hyundai",
            "Nissan",
            "Mercedes",
            "Audi",
            "Toyota",
            "Ford",
            "Honda",
            "Hyundai",
            "BMW",
        ],
        "model": [
            "Camry",
            "Civic",
            "Figo",
            "Corolla",
            "City",
            "X3",
            "Creta",
            "Altima",
            "C-Class",
            "A4",
            "Innova",
            "EcoSport",
            "Accord",
            "Verna",
            "X5",
        ],
        "year": [
            2018,
            2019,
            2017,
            2020,
            2016,
            2021,
            2020,
            2018,
            2022,
            2021,
            2019,
            2017,
            2020,
            2018,
            2022,
        ],
        "mileage": [
            45000,
            30000,
            60000,
            15000,
            80000,
            20000,
            25000,
            55000,
            12000,
            18000,
            40000,
            70000,
            22000,
            52000,
            10000,
        ],
        "fuel_type": [
            "Petrol",
            "Petrol",
            "Diesel",
            "Petrol",
            "Diesel",
            "Diesel",
            "Petrol",
            "Petrol",
            "Petrol",
            "Diesel",
            "Diesel",
            "Petrol",
            "Hybrid",
            "Diesel",
            "Petrol",
        ],
        "transmission": [
            "Automatic",
            "Manual",
            "Manual",
            "Automatic",
            "Manual",
            "Automatic",
            "Manual",
            "Automatic",
            "Automatic",
            "Automatic",
            "Manual",
            "Manual",
            "Automatic",
            "Manual",
            "Automatic",
        ],
        "condition": [
            "Good",
            "Excellent",
            "Fair",
            "Excellent",
            "Good",
            "Excellent",
            "Good",
            "Fair",
            "Excellent",
            "Good",
            "Good",
            "Fair",
            "Excellent",
            "Good",
            "Excellent",
        ],
        "engine_capacity": [
            2.5,
            1.8,
            1.2,
            1.8,
            1.5,
            2.0,
            1.5,
            2.0,
            2.0,
            2.0,
            2.4,
            1.5,
            2.0,
            1.5,
            3.0,
        ],
        "ownership": [
            "First",
            "First",
            "Second",
            "First",
            "Second",
            "First",
            "First",
            "Second",
            "First",
            "First",
            "Second",
            "Third",
            "First",
            "Second",
            "First",
        ],
        "location": [
            "Delhi",
            "Mumbai",
            "Pune",
            "Delhi",
            "Chennai",
            "Bangalore",
            "Delhi",
            "Mumbai",
            "Bangalore",
            "Pune",
            "Chennai",
            "Delhi",
            "Mumbai",
            "Pune",
            "Bangalore",
        ],
        "price": [
            18000,
            19500,
            12000,
            23000,
            11000,
            42000,
            21000,
            15000,
            50000,
            44000,
            26000,
            13000,
            28000,
            16000,
            62000,
        ],
    }


@pytest.fixture
def full_df():
    return pd.DataFrame(get_training_data())


@pytest.fixture
def trained_trainer(full_df):
    """Return a trained ModelTrainer."""
    X = full_df.drop("price", axis=1)
    y = full_df["price"]
    trainer = ModelTrainer()
    trainer.build_pipeline()
    trainer.train(X, y)
    return trainer, X, y


# ============================================================
# 7a: Testing Model Training
# ============================================================


class TestModelTraining:
    """Tests for model training behavior."""

    def test_overfit_on_small_batch(self, full_df):
        """
        Test that model can overfit on a small batch.
        A model that cannot fit a tiny dataset likely has a bug.
        Train on small data and check training error is very low.
        """
        # Use only 5 samples
        small_df = full_df.head(5)
        X_small = small_df.drop("price", axis=1)
        y_small = small_df["price"]

        trainer = ModelTrainer(
            model_config=ModelConfig(n_estimators=100, random_state=42)
        )
        trainer.build_pipeline()
        trainer.train(X_small, y_small)

        # Model should achieve near-zero training error on this tiny set
        predictions = trainer.pipeline.predict(X_small)
        mae = mean_absolute_error(y_small, predictions)
        r2 = r2_score(y_small, predictions)

        # RandomForest should easily overfit 5 samples
        assert r2 > 0.9, f"Model should overfit small batch. R2={r2:.4f}"
        assert mae < 3000, f"MAE should be very low on training data. MAE={mae:.2f}"

    def test_training_loss_decreases_with_more_estimators(self, full_df):
        """
        Test that increasing model capacity (more trees) reduces training error.
        This verifies the model is actually learning.
        """
        X = full_df.drop("price", axis=1)
        y = full_df["price"]

        # Train with few estimators
        trainer_small = ModelTrainer(model_config=ModelConfig(n_estimators=5))
        trainer_small.build_pipeline()
        trainer_small.train(X, y)
        preds_small = trainer_small.pipeline.predict(X)
        mae_small = mean_absolute_error(y, preds_small)

        # Train with many estimators
        trainer_large = ModelTrainer(model_config=ModelConfig(n_estimators=100))
        trainer_large.build_pipeline()
        trainer_large.train(X, y)
        preds_large = trainer_large.pipeline.predict(X)
        mae_large = mean_absolute_error(y, preds_large)

        # More estimators should give lower or equal training error
        assert mae_large <= mae_small, (
            f"More trees should reduce error: "
            f"mae(100)={mae_large:.2f} > mae(5)={mae_small:.2f}"
        )

    def test_model_trains_without_error(self, full_df):
        """Test that model training completes without exceptions."""
        X = full_df.drop("price", axis=1)
        y = full_df["price"]

        trainer = ModelTrainer()
        trainer.build_pipeline()
        pipeline = trainer.train(X, y)

        assert pipeline is not None
        assert trainer.pipeline is not None

    def test_model_training_is_reproducible(self, full_df):
        """Test that training with same seed gives same results."""
        X = full_df.drop("price", axis=1)
        y = full_df["price"]

        trainer1 = ModelTrainer(model_config=ModelConfig(random_state=42))
        trainer1.build_pipeline()
        trainer1.train(X, y)
        preds1 = trainer1.pipeline.predict(X)

        trainer2 = ModelTrainer(model_config=ModelConfig(random_state=42))
        trainer2.build_pipeline()
        trainer2.train(X, y)
        preds2 = trainer2.pipeline.predict(X)

        np.testing.assert_array_almost_equal(preds1, preds2)


# ============================================================
# 7b: Testing Model Inference
# ============================================================


class TestModelInference:
    """Tests for model inference behavior."""

    def test_output_shape(self, trained_trainer, full_df):
        """Test that prediction output has correct shape."""
        trainer, X, y = trained_trainer
        predictions = trainer.pipeline.predict(X)
        assert predictions.shape == (
            len(X),
        ), f"Expected shape ({len(X)},), got {predictions.shape}"

    def test_output_range_positive(self, trained_trainer, full_df):
        """Test that all predictions are positive (prices can't be negative)."""
        trainer, X, y = trained_trainer
        predictions = trainer.pipeline.predict(X)
        assert all(
            p > 0 for p in predictions
        ), "Vehicle prices should always be positive"

    def test_output_range_reasonable(self, trained_trainer, full_df):
        """Test that predictions are within a reasonable range."""
        trainer, X, y = trained_trainer
        predictions = trainer.pipeline.predict(X)

        # Prices should be between $1,000 and $200,000
        assert all(p > 1000 for p in predictions), "Predictions too low"
        assert all(p < 200000 for p in predictions), "Predictions too high"

    def test_directional_mileage(self, trained_trainer):
        """
        Directional test: Higher mileage should generally result in lower price.
        Create two identical vehicles differing only in mileage.
        """
        trainer, X, y = trained_trainer

        low_mileage = pd.DataFrame(
            [
                {
                    "make": "Toyota",
                    "model": "Camry",
                    "year": 2020,
                    "mileage": 10000,
                    "fuel_type": "Petrol",
                    "transmission": "Automatic",
                    "engine_capacity": 2.5,
                    "condition": "Good",
                    "ownership": "First",
                    "location": "Delhi",
                }
            ]
        )

        high_mileage = pd.DataFrame(
            [
                {
                    "make": "Toyota",
                    "model": "Camry",
                    "year": 2020,
                    "mileage": 100000,
                    "fuel_type": "Petrol",
                    "transmission": "Automatic",
                    "engine_capacity": 2.5,
                    "condition": "Good",
                    "ownership": "First",
                    "location": "Delhi",
                }
            ]
        )

        price_low_mileage = trainer.pipeline.predict(low_mileage)[0]
        price_high_mileage = trainer.pipeline.predict(high_mileage)[0]

        assert price_low_mileage >= price_high_mileage, (
            f"Lower mileage should give higher price: "
            f"${price_low_mileage:.2f} vs ${price_high_mileage:.2f}"
        )

    def test_directional_year(self, trained_trainer):
        """
        Directional test: Newer vehicle should generally have higher price.
        """
        trainer, X, y = trained_trainer

        old_vehicle = pd.DataFrame(
            [
                {
                    "make": "Toyota",
                    "model": "Camry",
                    "year": 2016,
                    "mileage": 40000,
                    "fuel_type": "Petrol",
                    "transmission": "Automatic",
                    "engine_capacity": 2.5,
                    "condition": "Good",
                    "ownership": "First",
                    "location": "Delhi",
                }
            ]
        )

        new_vehicle = pd.DataFrame(
            [
                {
                    "make": "Toyota",
                    "model": "Camry",
                    "year": 2022,
                    "mileage": 40000,
                    "fuel_type": "Petrol",
                    "transmission": "Automatic",
                    "engine_capacity": 2.5,
                    "condition": "Good",
                    "ownership": "First",
                    "location": "Delhi",
                }
            ]
        )

        price_old = trainer.pipeline.predict(old_vehicle)[0]
        price_new = trainer.pipeline.predict(new_vehicle)[0]

        assert price_new >= price_old, (
            f"Newer vehicle should cost more: "
            f"2022=${price_new:.2f} vs 2016=${price_old:.2f}"
        )

    def test_prediction_invariance_to_input_order(self, trained_trainer, full_df):
        """Test that predictions don't change based on row order."""
        trainer, X, y = trained_trainer

        preds_original = trainer.pipeline.predict(X)
        preds_reversed = trainer.pipeline.predict(X.iloc[::-1])

        np.testing.assert_array_almost_equal(preds_original, preds_reversed[::-1])


# ============================================================
# 8a: Model Quality Metrics
# ============================================================


class TestModelQualityMetrics:
    """Test model quality metrics (R2, MAE)."""

    def test_r2_score_computed(self, trained_trainer):
        """Test R2 score is computed and within valid range."""
        trainer, X, y = trained_trainer
        metrics = trainer.evaluate(X, y)

        assert "r2_score" in metrics
        # R2 should be between -inf and 1.0, but for a decent model > 0
        assert metrics["r2_score"] <= 1.0
        # On training data, should be reasonably good
        assert (
            metrics["r2_score"] > 0.5
        ), f"R2 on training data too low: {metrics['r2_score']:.4f}"

    def test_mae_computed(self, trained_trainer):
        """Test MAE is computed and non-negative."""
        trainer, X, y = trained_trainer
        metrics = trainer.evaluate(X, y)

        assert "mae" in metrics
        assert metrics["mae"] >= 0
        # On training data, MAE should be reasonable
        assert (
            metrics["mae"] < 10000
        ), f"MAE on training data too high: {metrics['mae']:.2f}"

    def test_rmse_computed(self, trained_trainer):
        """Test RMSE is computed and >= MAE."""
        trainer, X, y = trained_trainer
        metrics = trainer.evaluate(X, y)

        assert "rmse" in metrics
        assert metrics["rmse"] >= 0
        # RMSE is always >= MAE
        assert metrics["rmse"] >= metrics["mae"]

    def test_mape_computed(self, trained_trainer):
        """Test MAPE is computed as percentage."""
        trainer, X, y = trained_trainer
        metrics = trainer.evaluate(X, y)

        assert "mape" in metrics
        assert metrics["mape"] >= 0
        # On training data, MAPE should be reasonable (< 50%)
        assert (
            metrics["mape"] < 50
        ), f"MAPE on training data too high: {metrics['mape']:.2f}%"

    def test_all_metrics_returned(self, trained_trainer):
        """Test that all 4 expected metrics are returned."""
        trainer, X, y = trained_trainer
        metrics = trainer.evaluate(X, y)

        expected_keys = {"mae", "rmse", "r2_score", "mape"}
        assert set(metrics.keys()) == expected_keys
