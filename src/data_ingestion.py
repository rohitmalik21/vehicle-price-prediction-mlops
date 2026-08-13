"""
Data Ingestion Module
=====================
Handles data loading, validation, and quality checks.
Implements proper error handling and logging for production use.
"""

import logging
from typing import Dict, Tuple

import pandas as pd

from .config import DataConfig

logger = logging.getLogger("vehicle_price_prediction.data_ingestion")


class DataIngestor:
    """
    Responsible for loading, validating, and preparing raw vehicle data.

    This class encapsulates all data ingestion logic including:
    - Loading data from various sources (CSV, DataFrame, dict)
    - Schema validation
    - Missing value detection
    - Data quality reporting
    """

    def __init__(self, config: DataConfig = None):
        """
        Initialize DataIngestor with configuration.

        Args:
            config: DataConfig instance. Uses defaults if None.
        """
        self.config = config or DataConfig()
        logger.info("DataIngestor initialized")

    def load_from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Load and validate data from an existing DataFrame.

        Args:
            df: Input DataFrame with vehicle data.

        Returns:
            Validated DataFrame.

        Raises:
            ValueError: If DataFrame is empty or missing required columns.
        """
        logger.info("Loading data from DataFrame with shape: %s", df.shape)

        if df.empty:
            logger.error("Input DataFrame is empty")
            raise ValueError("Input DataFrame is empty. Cannot proceed.")

        self._validate_schema(df)
        quality_report = self.check_data_quality(df)
        logger.info("Data quality report: %s", quality_report)

        return df

    def load_from_csv(self, filepath: str) -> pd.DataFrame:
        """
        Load and validate data from a CSV file.

        Args:
            filepath: Path to the CSV file.

        Returns:
            Validated DataFrame.

        Raises:
            FileNotFoundError: If CSV file does not exist.
            ValueError: If data validation fails.
        """
        logger.info("Loading data from CSV: %s", filepath)

        try:
            df = pd.read_csv(filepath)
            logger.info("Successfully loaded %d rows from %s", len(df), filepath)
        except FileNotFoundError:
            logger.error("CSV file not found: %s", filepath)
            raise FileNotFoundError(f"Data file not found: {filepath}")
        except pd.errors.EmptyDataError:
            logger.error("CSV file is empty: %s", filepath)
            raise ValueError(f"CSV file is empty: {filepath}")
        except Exception as e:
            logger.error("Unexpected error loading CSV: %s", str(e))
            raise

        return self.load_from_dataframe(df)

    def load_from_dict(self, data: Dict) -> pd.DataFrame:
        """
        Load and validate data from a dictionary.

        Args:
            data: Dictionary with column names as keys and lists as values.

        Returns:
            Validated DataFrame.

        Raises:
            ValueError: If data validation fails.
        """
        logger.info("Loading data from dictionary")

        try:
            df = pd.DataFrame(data)
        except Exception as e:
            logger.error("Failed to create DataFrame from dict: %s", str(e))
            raise ValueError(f"Invalid data dictionary: {str(e)}")

        return self.load_from_dataframe(df)

    def _validate_schema(self, df: pd.DataFrame) -> None:
        """
        Validate that the DataFrame has the expected schema.

        Args:
            df: DataFrame to validate.

        Raises:
            ValueError: If required columns are missing.
        """
        required_columns = (
            self.config.numeric_features
            + self.config.categorical_features
            + [self.config.target_column]
        )

        missing_columns = set(required_columns) - set(df.columns)

        if missing_columns:
            logger.error("Missing required columns: %s", missing_columns)
            raise ValueError(
                f"Missing required columns: {missing_columns}. "
                f"Expected columns: {required_columns}"
            )

        logger.info("Schema validation passed. All required columns present.")

    def check_data_quality(self, df: pd.DataFrame) -> Dict:
        """
        Perform comprehensive data quality checks.

        Args:
            df: DataFrame to check.

        Returns:
            Dictionary with data quality metrics.
        """
        quality_report = {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "missing_values": df.isnull().sum().to_dict(),
            "missing_percentage": (df.isnull().sum() / len(df) * 100).to_dict(),
            "duplicate_rows": int(df.duplicated().sum()),
            "numeric_stats": {},
        }

        for col in self.config.numeric_features:
            if col in df.columns:
                quality_report["numeric_stats"][col] = {
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                    "mean": float(df[col].mean()),
                    "null_count": int(df[col].isnull().sum()),
                }

        total_missing = df.isnull().sum().sum()
        if total_missing > 0:
            logger.warning(
                "Found %d total missing values across the dataset", total_missing
            )

        if quality_report["duplicate_rows"] > 0:
            logger.warning(
                "Found %d duplicate rows in the dataset",
                quality_report["duplicate_rows"],
            )

        return quality_report

    def split_features_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Split DataFrame into features (X) and target (y).

        Args:
            df: Input DataFrame with all columns.

        Returns:
            Tuple of (features DataFrame, target Series).

        Raises:
            ValueError: If target column is not in DataFrame.
        """
        if self.config.target_column not in df.columns:
            logger.error(
                "Target column '%s' not found in DataFrame",
                self.config.target_column,
            )
            raise ValueError(f"Target column '{self.config.target_column}' not found")

        X = df.drop(self.config.target_column, axis=1)
        y = df[self.config.target_column]

        logger.info(
            "Split data into features (%d cols) and target '%s'",
            X.shape[1],
            self.config.target_column,
        )

        return X, y

    def validate_input_ranges(self, df: pd.DataFrame) -> Dict:
        """
        Validate that input values are within expected ranges.

        Args:
            df: DataFrame to validate.

        Returns:
            Dictionary with validation results and any warnings.
        """
        warnings = []

        if "year" in df.columns:
            invalid_years = df[
                (df["year"] < self.config.min_year)
                | (df["year"] > self.config.max_year)
            ]
            if len(invalid_years) > 0:
                msg = (
                    f"Found {len(invalid_years)} rows with year outside "
                    f"[{self.config.min_year}, {self.config.max_year}]"
                )
                warnings.append(msg)
                logger.warning(msg)

        if "mileage" in df.columns:
            invalid_mileage = df[
                (df["mileage"] < self.config.min_mileage)
                | (df["mileage"] > self.config.max_mileage)
            ]
            if len(invalid_mileage) > 0:
                msg = (
                    f"Found {len(invalid_mileage)} rows with mileage outside "
                    f"[{self.config.min_mileage}, {self.config.max_mileage}]"
                )
                warnings.append(msg)
                logger.warning(msg)

        if "engine_capacity" in df.columns:
            invalid_engine = df[
                (df["engine_capacity"] < self.config.min_engine_capacity)
                | (df["engine_capacity"] > self.config.max_engine_capacity)
            ]
            if len(invalid_engine) > 0:
                msg = (
                    "Found "
                    f"{len(invalid_engine)} rows with engine_capacity "
                    f"outside [{self.config.min_engine_capacity}, "
                    f"{self.config.max_engine_capacity}]"
                )
                warnings.append(msg)
                logger.warning(msg)

        return {"valid": len(warnings) == 0, "warnings": warnings}
