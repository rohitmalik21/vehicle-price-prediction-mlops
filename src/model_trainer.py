"""
Model Trainer Module
====================
Handles model training, evaluation, hyperparameter management,
and model artifact persistence.
"""

import logging
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .config import DataConfig, ModelConfig
from .feature_engineering import FeatureEngineer

logger = logging.getLogger("vehicle_price_prediction.model_trainer")


class ModelTrainer:
    """
    Responsible for training, evaluating, and persisting ML models.

    This class handles:
    - Train/test splitting
    - Pipeline construction (preprocessing + model)
    - Model training with configurable hyperparameters
    - Comprehensive model evaluation
    - Model artifact saving/loading
    """

    def __init__(
        self,
        model_config: ModelConfig = None,
        data_config: DataConfig = None,
    ):
        """
        Initialize ModelTrainer with configurations.

        Args:
            model_config: ModelConfig with training parameters.
            data_config: DataConfig with feature definitions.
        """
        self.model_config = model_config or ModelConfig()
        self.data_config = data_config or DataConfig()
        self.feature_engineer = FeatureEngineer(self.data_config)
        self.pipeline: Optional[Pipeline] = None
        self.evaluation_metrics: Optional[Dict] = None

        logger.info(
            "ModelTrainer initialized. n_estimators=%d, test_size=%.2f",
            self.model_config.n_estimators,
            self.model_config.test_size,
        )

    def split_data(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into training and test sets.

        Args:
            X: Feature DataFrame.
            y: Target Series.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test).

        Raises:
            ValueError: If input data is empty or has mismatched lengths.
        """
        if len(X) == 0:
            logger.error("Cannot split empty dataset")
            raise ValueError("Cannot split empty dataset")

        if len(X) != len(y):
            logger.error("Feature and target length mismatch: %d vs %d", len(X), len(y))
            raise ValueError(f"Feature rows ({len(X)}) != target rows ({len(y)})")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.model_config.test_size,
            random_state=self.model_config.random_state,
        )

        logger.info(
            "Data split: train=%d samples, test=%d samples",
            len(X_train),
            len(X_test),
        )

        return X_train, X_test, y_train, y_test

    def build_pipeline(self) -> Pipeline:
        """
        Build the complete ML pipeline (preprocessing + model).

        Returns:
            Sklearn Pipeline ready for training.
        """
        logger.info("Building ML pipeline")

        try:
            preprocessor = self.feature_engineer.build_preprocessor()

            self.pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    (
                        "regressor",
                        RandomForestRegressor(
                            n_estimators=self.model_config.n_estimators,
                            random_state=self.model_config.random_state,
                        ),
                    ),
                ]
            )

            logger.info("ML pipeline built successfully")
            return self.pipeline

        except Exception as e:
            logger.error("Failed to build pipeline: %s", str(e))
            raise RuntimeError(f"Pipeline construction failed: {str(e)}")

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """
        Train the ML pipeline on training data.

        Args:
            X_train: Training features.
            y_train: Training target.

        Returns:
            Trained pipeline.

        Raises:
            RuntimeError: If training fails.
        """
        if self.pipeline is None:
            self.build_pipeline()

        logger.info("Starting model training with %d samples", len(X_train))

        try:
            self.pipeline.fit(X_train, y_train)
            logger.info("Model training completed successfully")
            return self.pipeline

        except Exception as e:
            logger.error("Model training failed: %s", str(e))
            raise RuntimeError(f"Model training failed: {str(e)}")

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """
        Evaluate the trained model on test data.

        Args:
            X_test: Test features.
            y_test: Test target values.

        Returns:
            Dictionary with evaluation metrics (MAE, RMSE, R2, MAPE).

        Raises:
            RuntimeError: If model has not been trained.
        """
        if self.pipeline is None:
            logger.error("Cannot evaluate: model has not been trained")
            raise RuntimeError("Model not trained. Call train() first.")

        logger.info("Evaluating model on %d test samples", len(X_test))

        y_pred = self.pipeline.predict(X_test)

        self.evaluation_metrics = {
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "r2_score": float(r2_score(y_test, y_pred)),
            "mape": float(mean_absolute_percentage_error(y_test, y_pred) * 100),
        }

        logger.info("Evaluation results: %s", self.evaluation_metrics)

        if self.evaluation_metrics["r2_score"] < 0.5:
            logger.warning(
                "Low R2 score (%.2f). Model may be underfitting.",
                self.evaluation_metrics["r2_score"],
            )

        if self.evaluation_metrics["mape"] > 30:
            logger.warning(
                "High MAPE (%.2f%%). Predictions may be unreliable.",
                self.evaluation_metrics["mape"],
            )

        return self.evaluation_metrics

    def save_model(self, filepath: str = None) -> str:
        """
        Save the trained model pipeline to disk.

        Args:
            filepath: Path to save the model. Uses config default if None.

        Returns:
            Path where model was saved.

        Raises:
            RuntimeError: If model has not been trained.
        """
        if self.pipeline is None:
            logger.error("Cannot save: model has not been trained")
            raise RuntimeError("Model not trained. Call train() first.")

        filepath = filepath or self.model_config.model_artifact_path

        try:
            joblib.dump(self.pipeline, filepath)
            logger.info("Model saved to: %s", filepath)
            return filepath

        except Exception as e:
            logger.error("Failed to save model to %s: %s", filepath, str(e))
            raise RuntimeError(f"Failed to save model: {str(e)}")

    @staticmethod
    def load_model(filepath: str) -> Pipeline:
        """
        Load a trained model pipeline from disk.

        Args:
            filepath: Path to the saved model.

        Returns:
            Loaded sklearn Pipeline.

        Raises:
            FileNotFoundError: If model file does not exist.
        """
        logger.info("Loading model from: %s", filepath)

        try:
            pipeline = joblib.load(filepath)
            logger.info("Model loaded successfully from: %s", filepath)
            return pipeline

        except FileNotFoundError:
            logger.error("Model file not found: %s", filepath)
            raise FileNotFoundError(f"Model file not found: {filepath}")
        except Exception as e:
            logger.error("Failed to load model: %s", str(e))
            raise RuntimeError(f"Failed to load model: {str(e)}")
