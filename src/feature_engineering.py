"""
Feature Engineering Module
===========================
Handles feature preprocessing, transformation pipelines,
and feature validation for the Vehicle Price Prediction system.
"""

import logging
from typing import List, Optional

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DataConfig

logger = logging.getLogger("vehicle_price_prediction.feature_engineering")


class FeatureEngineer:
    """
    Responsible for building and applying feature transformation pipelines.

    This class encapsulates:
    - Numerical feature preprocessing (imputation + scaling)
    - Categorical feature preprocessing (imputation + encoding)
    - Combined preprocessing pipeline construction
    - Feature validation
    """

    def __init__(self, config: DataConfig = None):
        """
        Initialize FeatureEngineer with configuration.

        Args:
            config: DataConfig instance with feature definitions.
        """
        self.config = config or DataConfig()
        self.preprocessor: Optional[ColumnTransformer] = None
        logger.info(
            "FeatureEngineer initialized. Numeric: %s, Categorical: %s",
            self.config.numeric_features,
            self.config.categorical_features,
        )

    def build_numeric_pipeline(self) -> Pipeline:
        """
        Build the numerical feature preprocessing pipeline.

        Steps:
            1. Impute missing values using median strategy
            2. Scale features using StandardScaler

        Returns:
            Sklearn Pipeline for numeric features.
        """
        logger.info("Building numeric preprocessing pipeline")

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        return numeric_pipeline

    def build_categorical_pipeline(self) -> Pipeline:
        """
        Build the categorical feature preprocessing pipeline.

        Steps:
            1. Impute missing values using most frequent strategy
            2. Encode categories using OneHotEncoder

        Returns:
            Sklearn Pipeline for categorical features.
        """
        logger.info("Building categorical preprocessing pipeline")

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )

        return categorical_pipeline

    def build_preprocessor(self) -> ColumnTransformer:
        """
        Build the complete preprocessing pipeline combining numeric and categorical.

        Returns:
            Sklearn ColumnTransformer with all feature transformations.
        """
        logger.info("Building combined preprocessing pipeline")

        try:
            numeric_pipeline = self.build_numeric_pipeline()
            categorical_pipeline = self.build_categorical_pipeline()

            self.preprocessor = ColumnTransformer(
                transformers=[
                    ("num", numeric_pipeline, self.config.numeric_features),
                    ("cat", categorical_pipeline, self.config.categorical_features),
                ]
            )

            logger.info("Preprocessor built successfully")
            return self.preprocessor

        except Exception as e:
            logger.error("Failed to build preprocessor: %s", str(e))
            raise RuntimeError(f"Preprocessor construction failed: {str(e)}")

    def validate_features(self, df: pd.DataFrame) -> bool:
        """
        Validate that input DataFrame has the expected features.

        Args:
            df: DataFrame to validate.

        Returns:
            True if all expected features are present.

        Raises:
            ValueError: If required features are missing.
        """
        all_features = self.config.numeric_features + self.config.categorical_features
        missing = set(all_features) - set(df.columns)

        if missing:
            logger.error("Missing features for preprocessing: %s", missing)
            raise ValueError(f"Missing required features: {missing}")

        logger.info("Feature validation passed")
        return True

    def get_feature_names(self) -> List[str]:
        """
        Get the list of all feature names used by the preprocessor.

        Returns:
            List of feature names (numeric + categorical).
        """
        return self.config.numeric_features + self.config.categorical_features
