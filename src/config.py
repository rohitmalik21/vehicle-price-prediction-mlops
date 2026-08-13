"""
Configuration Module
====================
Centralized configuration for the Vehicle Price Prediction system.
Separates configuration from code for maintainability and deployment flexibility.
"""

import logging
from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    """Configuration for model training parameters."""

    n_estimators: int = 100
    random_state: int = 42
    test_size: float = 0.25
    model_artifact_path: str = "vehicle_price_model.pkl"


@dataclass
class DataConfig:
    """Configuration for data-related settings."""

    numeric_features: List[str] = field(
        default_factory=lambda: ["year", "mileage", "engine_capacity"]
    )
    categorical_features: List[str] = field(
        default_factory=lambda: [
            "make",
            "model",
            "fuel_type",
            "transmission",
            "condition",
            "ownership",
            "location",
        ]
    )
    target_column: str = "price"
    valid_fuel_types: List[str] = field(
        default_factory=lambda: ["Petrol", "Diesel", "CNG", "Electric", "Hybrid"]
    )
    valid_transmissions: List[str] = field(
        default_factory=lambda: ["Manual", "Automatic"]
    )
    valid_conditions: List[str] = field(
        default_factory=lambda: ["Excellent", "Good", "Fair", "Poor"]
    )
    valid_ownerships: List[str] = field(
        default_factory=lambda: ["First", "Second", "Third"]
    )
    min_year: int = 1990
    max_year: int = 2026
    min_mileage: float = 0
    max_mileage: float = 500000
    min_engine_capacity: float = 0.5
    max_engine_capacity: float = 6.0


@dataclass
class APIConfig:
    """Configuration for the REST API."""

    host: str = "127.0.0.1"
    port: int = 8000
    title: str = "Vehicle Price Prediction API"
    description: str = "Production-grade REST API for predicting used vehicle prices"
    version: str = "2.0.0"


@dataclass
class LoggingConfig:
    """Configuration for logging settings."""

    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file: str = "vehicle_price_prediction.log"


def setup_logging(config: LoggingConfig = None) -> logging.Logger:
    """
    Configure and return the application logger.

    Args:
        config: LoggingConfig instance with logging parameters.

    Returns:
        Configured root logger for the application.
    """
    if config is None:
        config = LoggingConfig()

    log_level = getattr(logging, config.level.upper(), logging.INFO)

    logging.basicConfig(
        level=log_level,
        format=config.format,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(config.log_file, mode="a"),
        ],
    )

    logger = logging.getLogger("vehicle_price_prediction")
    logger.setLevel(log_level)

    return logger
