"""
Data Validation Tests
=====================
Tests data quality, schema validation, and drift detection.
Covers Assignment Objective 2, Point 8b: Data Quality Metrics.
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import DataConfig  # noqa: E402
from src.data_ingestion import DataIngestor  # noqa: E402

# ============================================================
# Test Fixtures
# ============================================================


def get_valid_data():
    """Return a valid dataset."""
    return {
        "make": ["Toyota", "Honda", "Ford", "BMW", "Hyundai"],
        "model": ["Camry", "Civic", "Figo", "X3", "Creta"],
        "year": [2018, 2019, 2017, 2021, 2020],
        "mileage": [45000, 30000, 60000, 20000, 25000],
        "fuel_type": ["Petrol", "Petrol", "Diesel", "Diesel", "Petrol"],
        "transmission": ["Automatic", "Manual", "Manual", "Automatic", "Manual"],
        "condition": ["Good", "Excellent", "Fair", "Excellent", "Good"],
        "engine_capacity": [2.5, 1.8, 1.2, 2.0, 1.5],
        "ownership": ["First", "First", "Second", "First", "First"],
        "location": ["Delhi", "Mumbai", "Pune", "Bangalore", "Delhi"],
        "price": [18000, 19500, 12000, 42000, 21000],
    }


@pytest.fixture
def valid_df():
    return pd.DataFrame(get_valid_data())


@pytest.fixture
def data_config():
    return DataConfig()


@pytest.fixture
def ingestor(data_config):
    return DataIngestor(config=data_config)


# ============================================================
# Data Quality Metric 1: Schema Validation Tests
# ============================================================


class TestSchemaValidation:
    """Test schema validation — all required columns present with correct types."""

    def test_all_required_columns_present(self, ingestor, valid_df):
        """Verify all required columns exist in dataset."""
        config = DataConfig()
        required = (
            config.numeric_features
            + config.categorical_features
            + [config.target_column]
        )
        for col in required:
            assert col in valid_df.columns, f"Missing column: {col}"

    def test_numeric_columns_are_numeric(self, valid_df):
        """Verify numeric columns have numeric dtype."""
        numeric_cols = ["year", "mileage", "engine_capacity", "price"]
        for col in numeric_cols:
            assert pd.api.types.is_numeric_dtype(
                valid_df[col]
            ), f"Column '{col}' should be numeric but is {valid_df[col].dtype}"

    def test_categorical_columns_are_strings(self, valid_df):
        """Verify categorical columns are string/object type."""
        cat_cols = [
            "make",
            "model",
            "fuel_type",
            "transmission",
            "condition",
            "ownership",
            "location",
        ]
        for col in cat_cols:
            assert pd.api.types.is_string_dtype(
                valid_df[col]
            ), f"Column '{col}' should be string type but is {valid_df[col].dtype}"

    def test_target_column_positive(self, valid_df):
        """Verify target (price) is always positive."""
        assert (valid_df["price"] > 0).all(), "Price should always be positive"

    def test_schema_validation_rejects_missing_columns(self, ingestor):
        """Verify schema validation catches missing columns."""
        incomplete_data = {"make": ["Toyota"], "year": [2020]}
        with pytest.raises(ValueError, match="Missing required columns"):
            ingestor.load_from_dict(incomplete_data)

    def test_schema_with_extra_columns_accepted(self, ingestor, valid_df):
        """Extra columns should not cause validation to fail."""
        valid_df["extra_col"] = "test"
        result = ingestor.load_from_dataframe(valid_df)
        assert "extra_col" in result.columns


# ============================================================
# Data Quality Metric 2: Missing Value Checks
# ============================================================


class TestMissingValueChecks:
    """Test detection and reporting of missing values."""

    def test_no_missing_values_in_clean_data(self, ingestor, valid_df):
        """Clean data should have zero missing values."""
        report = ingestor.check_data_quality(valid_df)
        total_missing = sum(report["missing_values"].values())
        assert total_missing == 0, f"Expected 0 missing values, got {total_missing}"

    def test_detects_missing_numeric_values(self, ingestor):
        """Detect missing values in numeric columns."""
        data = get_valid_data()
        data["mileage"][2] = None
        data["year"][0] = None
        df = pd.DataFrame(data)

        report = ingestor.check_data_quality(df)
        assert report["missing_values"]["mileage"] == 1
        assert report["missing_values"]["year"] == 1

    def test_detects_missing_categorical_values(self, ingestor):
        """Detect missing values in categorical columns."""
        data = get_valid_data()
        data["fuel_type"][1] = None
        data["make"][3] = None
        df = pd.DataFrame(data)

        report = ingestor.check_data_quality(df)
        assert report["missing_values"]["fuel_type"] == 1
        assert report["missing_values"]["make"] == 1

    def test_missing_percentage_calculation(self, ingestor):
        """Verify missing percentage is calculated correctly."""
        data = get_valid_data()
        data["mileage"][0] = None  # 1 out of 5 = 20%
        df = pd.DataFrame(data)

        report = ingestor.check_data_quality(df)
        assert abs(report["missing_percentage"]["mileage"] - 20.0) < 0.01

    def test_duplicate_detection(self, ingestor, valid_df):
        """Test duplicate row detection."""
        # Add a duplicate row
        df_with_dups = pd.concat([valid_df, valid_df.iloc[[0]]], ignore_index=True)
        report = ingestor.check_data_quality(df_with_dups)
        assert report["duplicate_rows"] >= 1


# ============================================================
# Data Quality Metric 3: Range/Drift Detection
# ============================================================


class TestRangeAndDrift:
    """Test data range validation and drift detection."""

    def test_valid_ranges_pass(self, ingestor, valid_df):
        """Valid data should pass range checks."""
        result = ingestor.validate_input_ranges(valid_df)
        assert result["valid"] is True

    def test_invalid_year_detected(self, ingestor):
        """Detect year values outside expected range."""
        data = get_valid_data()
        data["year"][0] = 1950  # Too old
        df = pd.DataFrame(data)
        result = ingestor.validate_input_ranges(df)
        assert result["valid"] is False
        assert any("year" in w for w in result["warnings"])

    def test_negative_mileage_detected(self, ingestor):
        """Detect negative mileage values."""
        data = get_valid_data()
        data["mileage"][0] = -1000
        df = pd.DataFrame(data)
        result = ingestor.validate_input_ranges(df)
        assert result["valid"] is False
        assert any("mileage" in w for w in result["warnings"])

    def test_extreme_mileage_detected(self, ingestor):
        """Detect unrealistically high mileage."""
        data = get_valid_data()
        data["mileage"][0] = 999999  # Way too high
        df = pd.DataFrame(data)
        result = ingestor.validate_input_ranges(df)
        assert result["valid"] is False

    def test_invalid_engine_capacity_detected(self, ingestor):
        """Detect engine capacity outside expected range."""
        data = get_valid_data()
        data["engine_capacity"][0] = 0.1  # Too small
        df = pd.DataFrame(data)
        result = ingestor.validate_input_ranges(df)
        assert result["valid"] is False
        assert any("engine_capacity" in w for w in result["warnings"])

    def test_numeric_stats_in_quality_report(self, ingestor, valid_df):
        """Verify numeric statistics are reported for drift monitoring."""
        report = ingestor.check_data_quality(valid_df)
        assert "numeric_stats" in report
        assert "year" in report["numeric_stats"]
        assert "mileage" in report["numeric_stats"]

        year_stats = report["numeric_stats"]["year"]
        assert "min" in year_stats
        assert "max" in year_stats
        assert "mean" in year_stats
        assert year_stats["min"] <= year_stats["max"]
