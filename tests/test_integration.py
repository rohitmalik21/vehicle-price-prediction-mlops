"""
Integration Tests
=================
Tests the interaction between multiple components end-to-end.
Covers: Full pipeline (ingestion -> engineering -> training -> inference)
and API endpoint integration.
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_ingestion import DataIngestor  # noqa: E402
from src.inference import ModelInference  # noqa: E402
from src.model_trainer import ModelTrainer  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

# ============================================================
# Test Fixtures
# ============================================================


def get_full_dataset():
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
def trained_model_path(tmp_path):
    """Train and save a model, return the path."""
    data = get_full_dataset()
    df = pd.DataFrame(data)
    X = df.drop("price", axis=1)
    y = df["price"]

    trainer = ModelTrainer()
    trainer.build_pipeline()
    trainer.train(X, y)

    model_path = str(tmp_path / "test_model.pkl")
    trainer.save_model(model_path)
    return model_path


# ============================================================
# Integration Test: Full Pipeline
# ============================================================


class TestFullPipeline:
    """Integration tests for the full ML pipeline."""

    def test_end_to_end_pipeline(self):
        """
        Test complete flow:
        ingest -> split -> train -> evaluate -> save -> load -> predict.
        """
        # Step 1: Data Ingestion
        ingestor = DataIngestor()
        data = get_full_dataset()
        df = ingestor.load_from_dict(data)
        assert len(df) == 15

        # Step 2: Split features and target
        X, y = ingestor.split_features_target(df)
        assert "price" not in X.columns

        # Step 3: Train/Test Split
        trainer = ModelTrainer()
        X_train, X_test, y_train, y_test = trainer.split_data(X, y)

        # Step 4: Build and Train Pipeline
        trainer.build_pipeline()
        trainer.train(X_train, y_train)

        # Step 5: Evaluate
        metrics = trainer.evaluate(X_test, y_test)
        assert metrics["mae"] >= 0
        assert metrics["rmse"] >= 0
        assert metrics["mape"] >= 0

        # Step 6: Predictions should be positive numbers
        predictions = trainer.pipeline.predict(X_test)
        assert all(p > 0 for p in predictions)

    def test_data_quality_through_pipeline(self):
        """Test data quality checks integrate with pipeline."""
        ingestor = DataIngestor()
        data = get_full_dataset()
        df = ingestor.load_from_dict(data)

        quality_report = ingestor.check_data_quality(df)
        assert quality_report["total_rows"] == 15
        assert quality_report["duplicate_rows"] == 0

        range_check = ingestor.validate_input_ranges(df)
        assert range_check["valid"] is True

    def test_inference_service_integration(self, trained_model_path):
        """Test inference service with trained model."""
        service = ModelInference(model_path=trained_model_path)
        service.load_model()
        assert service.is_ready is True

        input_data = {
            "make": "Toyota",
            "model": "Camry",
            "year": 2019,
            "mileage": 35000,
            "fuel_type": "Petrol",
            "transmission": "Automatic",
            "engine_capacity": 2.5,
            "condition": "Good",
            "ownership": "First",
            "location": "Delhi",
        }

        result = service.predict(input_data)
        assert "estimated_price" in result
        assert result["estimated_price"] > 0
        assert "confidence_interval" in result

    def test_batch_prediction_integration(self, trained_model_path):
        """Test batch prediction with mixed valid/invalid inputs."""
        service = ModelInference(model_path=trained_model_path)
        service.load_model()

        inputs = [
            {
                "make": "Toyota",
                "model": "Camry",
                "year": 2019,
                "mileage": 35000,
                "fuel_type": "Petrol",
                "transmission": "Automatic",
                "engine_capacity": 2.5,
                "condition": "Good",
                "ownership": "First",
                "location": "Delhi",
            },
            {
                "make": "Honda",
                "model": "Civic",
                "year": 2020,
                "mileage": 20000,
                "fuel_type": "Petrol",
                "transmission": "Manual",
                "engine_capacity": 1.8,
                "condition": "Excellent",
                "ownership": "First",
                "location": "Mumbai",
            },
        ]

        results = service.predict_batch(inputs)
        assert len(results) == 2
        assert all("estimated_price" in r for r in results)


# ============================================================
# Integration Test: API Endpoints
# ============================================================


class TestAPIIntegration:
    """Integration tests for FastAPI endpoints."""

    @pytest.fixture(autouse=True)
    def setup_client(self):
        """Setup test client with app."""
        from app import app

        self.client = TestClient(app)

    def test_health_endpoint(self):
        """Test health check endpoint returns expected structure."""
        response = self.client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "api_version" in data

    def test_model_info_endpoint(self):
        """Test model info endpoint returns feature details."""
        response = self.client.get("/model/info")
        assert response.status_code == 200
        data = response.json()
        assert "features" in data
        assert "numeric" in data["features"]
        assert "categorical" in data["features"]

    def test_predict_endpoint_success(self):
        """Test prediction endpoint with valid input."""
        payload = {
            "make": "Toyota",
            "model": "Camry",
            "year": 2019,
            "mileage": 35000,
            "fuel_type": "Petrol",
            "transmission": "Automatic",
            "engine_capacity": 2.5,
            "condition": "Good",
            "ownership": "First",
            "location": "Delhi",
        }
        response = self.client.post("/predict", json=payload)
        # If model is loaded, expect 200; otherwise 503
        assert response.status_code in [200, 503]

        if response.status_code == 200:
            data = response.json()
            assert "estimated_price" in data
            assert data["estimated_price"] > 0

    def test_predict_endpoint_invalid_fuel_type(self):
        """Test prediction with invalid fuel type returns 422."""
        payload = {
            "make": "Toyota",
            "model": "Camry",
            "year": 2019,
            "mileage": 35000,
            "fuel_type": "Nuclear",
            "transmission": "Automatic",
            "engine_capacity": 2.5,
            "condition": "Good",
            "ownership": "First",
            "location": "Delhi",
        }
        response = self.client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_endpoint_invalid_year(self):
        """Test prediction with year out of range returns 422."""
        payload = {
            "make": "Toyota",
            "model": "Camry",
            "year": 1800,
            "mileage": 35000,
            "fuel_type": "Petrol",
            "transmission": "Automatic",
            "engine_capacity": 2.5,
            "condition": "Good",
            "ownership": "First",
            "location": "Delhi",
        }
        response = self.client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_endpoint_missing_fields(self):
        """Test prediction with missing fields returns 422."""
        payload = {"make": "Toyota", "year": 2020}
        response = self.client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_home_endpoint(self):
        """Test home page renders HTML."""
        response = self.client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]

    def test_batch_predict_endpoint(self):
        """Test batch prediction endpoint."""
        payload = {
            "vehicles": [
                {
                    "make": "Toyota",
                    "model": "Camry",
                    "year": 2019,
                    "mileage": 35000,
                    "fuel_type": "Petrol",
                    "transmission": "Automatic",
                    "engine_capacity": 2.5,
                    "condition": "Good",
                    "ownership": "First",
                    "location": "Delhi",
                }
            ]
        }
        response = self.client.post("/predict/batch", json=payload)
        assert response.status_code in [200, 503]
