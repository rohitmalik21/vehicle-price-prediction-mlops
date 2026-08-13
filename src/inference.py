"""
Inference Module
================
Handles model loading, input validation, and prediction serving.
Production-ready inference with proper error handling and logging.
"""

import logging
from typing import Any, Dict, List, Optional

import pandas as pd
from sklearn.pipeline import Pipeline

from .config import DataConfig, ModelConfig
from .data_ingestion import DataIngestor
from .model_trainer import ModelTrainer

logger = logging.getLogger("vehicle_price_prediction.inference")


class ModelInference:
    """
    Production inference service for vehicle price prediction.

    This class handles:
    - Model loading and readiness checks
    - Input validation and sanitization
    - Single and batch predictions
    - Confidence interval estimation
    - Prediction logging for monitoring
    """

    def __init__(
        self,
        model_path: str = None,
        model_config: ModelConfig = None,
        data_config: DataConfig = None,
    ):
        """
        Initialize the inference service.

        Args:
            model_path: Path to the trained model artifact.
            model_config: ModelConfig instance.
            data_config: DataConfig instance.
        """
        self.model_config = model_config or ModelConfig()
        self.data_config = data_config or DataConfig()
        self.model_path = model_path or self.model_config.model_artifact_path
        self.pipeline: Optional[Pipeline] = None
        self.data_ingestor = DataIngestor(self.data_config)
        self._is_ready = False

        logger.info("ModelInference initialized. Model path: %s", self.model_path)

    def load_model(self) -> None:
        """
        Load the trained model pipeline.

        Raises:
            RuntimeError: If model loading fails.
        """
        try:
            self.pipeline = ModelTrainer.load_model(self.model_path)
            self._is_ready = True
            logger.info("Inference service ready.")
        except Exception as e:
            self._is_ready = False
            logger.error("Failed to load model for inference: %s", str(e))
            raise RuntimeError(f"Inference service initialization failed: {str(e)}")

    @property
    def is_ready(self) -> bool:
        """Check if the inference service is ready to serve predictions."""
        return self._is_ready and self.pipeline is not None

    def validate_input(self, input_data: Dict) -> Dict:
        """
        Validate and sanitize prediction input.

        Args:
            input_data: Dictionary with vehicle features.

        Returns:
            Validated input dictionary.

        Raises:
            ValueError: If input validation fails.
        """
        logger.info("Validating prediction input")

        required_fields = (
            self.data_config.numeric_features + self.data_config.categorical_features
        )

        # Check for missing fields
        missing_fields = set(required_fields) - set(input_data.keys())
        if missing_fields:
            logger.error("Missing required fields: %s", missing_fields)
            raise ValueError(f"Missing required fields: {missing_fields}")

        # Validate numeric ranges
        if "year" in input_data:
            year = int(input_data["year"])
            if year < self.data_config.min_year or year > self.data_config.max_year:
                logger.warning("Year %d outside expected range", year)
                raise ValueError(
                    f"Year must be between {self.data_config.min_year} "
                    f"and {self.data_config.max_year}"
                )

        if "mileage" in input_data:
            mileage = float(input_data["mileage"])
            if mileage < self.data_config.min_mileage:
                raise ValueError("Mileage cannot be negative")
            if mileage > self.data_config.max_mileage:
                raise ValueError(
                    f"Mileage exceeds maximum ({self.data_config.max_mileage})"
                )

        if "engine_capacity" in input_data:
            ec = float(input_data["engine_capacity"])
            if (
                ec < self.data_config.min_engine_capacity
                or ec > self.data_config.max_engine_capacity
            ):
                raise ValueError(
                    f"Engine capacity must be between "
                    f"{self.data_config.min_engine_capacity} and "
                    f"{self.data_config.max_engine_capacity}"
                )

        # Validate categorical values
        if "fuel_type" in input_data:
            if input_data["fuel_type"] not in self.data_config.valid_fuel_types:
                raise ValueError(
                    f"Invalid fuel_type. Must be one of: "
                    f"{self.data_config.valid_fuel_types}"
                )

        if "transmission" in input_data:
            if input_data["transmission"] not in self.data_config.valid_transmissions:
                raise ValueError(
                    f"Invalid transmission. Must be one of: "
                    f"{self.data_config.valid_transmissions}"
                )

        logger.info("Input validation passed")
        return input_data

    def predict(self, input_data: Dict) -> Dict[str, Any]:
        """
        Make a single prediction for vehicle price.

        Args:
            input_data: Dictionary with vehicle features.

        Returns:
            Dictionary with prediction results.

        Raises:
            RuntimeError: If model is not loaded.
            ValueError: If input validation fails.
        """
        if not self.is_ready:
            logger.error("Prediction attempted but model not loaded")
            raise RuntimeError("Model not loaded. Call load_model() first.")

        validated_input = self.validate_input(input_data)
        input_df = pd.DataFrame([validated_input])

        try:
            prediction = self.pipeline.predict(input_df)[0]

            lower_bound = prediction * 0.95
            upper_bound = prediction * 1.05

            result = {
                "estimated_price": round(float(prediction), 2),
                "confidence_interval": {
                    "lower": round(float(lower_bound), 2),
                    "upper": round(float(upper_bound), 2),
                },
                "currency": "USD",
            }

            logger.info(
                "Prediction: $%.2f [%.2f - %.2f]",
                prediction,
                lower_bound,
                upper_bound,
            )

            return result

        except Exception as e:
            logger.error("Prediction failed: %s", str(e))
            raise RuntimeError(f"Prediction failed: {str(e)}")

    def predict_batch(self, inputs: List[Dict]) -> List[Dict[str, Any]]:
        """
        Make batch predictions for multiple vehicles.

        Args:
            inputs: List of dictionaries with vehicle features.

        Returns:
            List of prediction result dictionaries.
        """
        if not self.is_ready:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        logger.info("Batch prediction for %d inputs", len(inputs))

        results = []
        for i, input_data in enumerate(inputs):
            try:
                result = self.predict(input_data)
                results.append(result)
            except (ValueError, RuntimeError) as e:
                logger.warning("Input %d failed: %s", i, str(e))
                results.append({"error": str(e), "index": i})

        successful = sum(1 for r in results if "error" not in r)
        logger.info("Batch complete: %d/%d successful", successful, len(inputs))

        return results
