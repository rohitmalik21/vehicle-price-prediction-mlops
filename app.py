"""
Vehicle Price Prediction - REST API
=====================================
Production-grade FastAPI application with proper:
- Request/Response schemas (Pydantic models)
- Error handling with meaningful status codes
- Health check endpoint
- Logging integration
- Input validation
- API versioning
"""

import logging
from datetime import datetime, timezone
from typing import List

import uvicorn
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator

from src.config import APIConfig, DataConfig, LoggingConfig, setup_logging
from src.inference import ModelInference

# ============================================================
# Setup Logging
# ============================================================
setup_logging(LoggingConfig())
logger = logging.getLogger("vehicle_price_prediction.api")

# ============================================================
# API Configuration
# ============================================================
api_config = APIConfig()

app = FastAPI(
    title=api_config.title,
    description=api_config.description,
    version=api_config.version,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Templates
templates = Jinja2Templates(directory="templates")

# ============================================================
# Initialize Inference Service
# ============================================================
data_config = DataConfig()
inference_service = ModelInference(data_config=data_config)

try:
    inference_service.load_model()
    logger.info("Model loaded successfully on startup")
except Exception as e:
    logger.error("Failed to load model on startup: %s", str(e))


# ============================================================
# Request / Response Schemas
# ============================================================
class VehicleInput(BaseModel):
    """Request schema for vehicle price prediction."""

    make: str = Field(..., description="Vehicle manufacturer (e.g., Toyota, Honda)")
    model: str = Field(..., description="Vehicle model (e.g., Camry, Civic)")
    year: int = Field(..., ge=1990, le=2026, description="Manufacturing year")
    mileage: float = Field(..., ge=0, le=500000, description="Odometer reading in km")
    fuel_type: str = Field(
        ..., description="Fuel type (Petrol/Diesel/CNG/Electric/Hybrid)"
    )
    transmission: str = Field(..., description="Transmission type (Manual/Automatic)")
    engine_capacity: float = Field(
        ..., ge=0.5, le=6.0, description="Engine capacity in liters"
    )
    condition: str = Field(
        ..., description="Vehicle condition (Excellent/Good/Fair/Poor)"
    )
    ownership: str = Field(..., description="Ownership history (First/Second/Third)")
    location: str = Field(..., description="City location for price estimation")

    @field_validator("fuel_type")
    @classmethod
    def validate_fuel_type(cls, v):
        valid = ["Petrol", "Diesel", "CNG", "Electric", "Hybrid"]
        if v not in valid:
            raise ValueError(f"fuel_type must be one of: {valid}")
        return v

    @field_validator("transmission")
    @classmethod
    def validate_transmission(cls, v):
        valid = ["Manual", "Automatic"]
        if v not in valid:
            raise ValueError(f"transmission must be one of: {valid}")
        return v

    @field_validator("condition")
    @classmethod
    def validate_condition(cls, v):
        valid = ["Excellent", "Good", "Fair", "Poor"]
        if v not in valid:
            raise ValueError(f"condition must be one of: {valid}")
        return v

    @field_validator("ownership")
    @classmethod
    def validate_ownership(cls, v):
        valid = ["First", "Second", "Third"]
        if v not in valid:
            raise ValueError(f"ownership must be one of: {valid}")
        return v

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "make": "Toyota",
                    "model": "Camry",
                    "year": 2020,
                    "mileage": 25000,
                    "fuel_type": "Petrol",
                    "transmission": "Automatic",
                    "engine_capacity": 2.5,
                    "condition": "Good",
                    "ownership": "First",
                    "location": "Delhi",
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Response schema for a successful prediction."""

    estimated_price: float = Field(..., description="Estimated vehicle price in USD")
    confidence_interval: dict = Field(
        ..., description="Lower and upper bounds of the estimate"
    )
    currency: str = Field(default="USD", description="Currency of the estimate")
    timestamp: str = Field(..., description="Prediction timestamp (ISO format)")


class BatchInput(BaseModel):
    """Request schema for batch predictions."""

    vehicles: List[VehicleInput] = Field(
        ..., min_length=1, max_length=100, description="List of vehicles to predict"
    )


class BatchResponse(BaseModel):
    """Response schema for batch predictions."""

    predictions: list = Field(..., description="List of prediction results")
    total: int = Field(..., description="Total number of inputs")
    successful: int = Field(..., description="Number of successful predictions")


class HealthResponse(BaseModel):
    """Response schema for health check."""

    status: str
    model_loaded: bool
    api_version: str
    timestamp: str


class ErrorResponse(BaseModel):
    """Response schema for error responses."""

    detail: str
    error_code: str
    timestamp: str


# ============================================================
# API Endpoints
# ============================================================


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Serve the web-based prediction interface."""
    return templates.TemplateResponse(request, "index.html")


@app.get("/favicon.ico")
def favicon():
    """Return empty favicon response."""
    return JSONResponse(content={}, status_code=204)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health Check",
    description="Check API health and model readiness.",
)
def health_check():
    """
    Health check endpoint for monitoring and deployment readiness.

    Returns:
        HealthResponse with status, model state, and API version.
    """
    return HealthResponse(
        status="healthy" if inference_service.is_ready else "degraded",
        model_loaded=inference_service.is_ready,
        api_version=api_config.version,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Predict Vehicle Price",
    description="Predict the fair market value of a used vehicle.",
    responses={
        200: {"description": "Successful prediction"},
        400: {"description": "Invalid input data"},
        503: {"description": "Model not available"},
    },
)
def predict_price(vehicle: VehicleInput):
    """
    Predict the price of a vehicle based on its features.

    Args:
        vehicle: VehicleInput with vehicle characteristics.

    Returns:
        PredictionResponse with estimated price and confidence interval.

    Raises:
        HTTPException 503: If model is not loaded.
        HTTPException 400: If input validation fails.
        HTTPException 500: If prediction fails unexpectedly.
    """
    logger.info(
        "Prediction request received for %s %s (%d)",
        vehicle.make,
        vehicle.model,
        vehicle.year,
    )

    if not inference_service.is_ready:
        logger.error("Prediction request failed: model not loaded")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not available. Please try again later.",
        )

    try:
        input_data = vehicle.model_dump()
        result = inference_service.predict(input_data)

        response = PredictionResponse(
            estimated_price=result["estimated_price"],
            confidence_interval=result["confidence_interval"],
            currency=result["currency"],
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        logger.info("Prediction successful: $%.2f", result["estimated_price"])
        return response

    except ValueError as e:
        logger.warning("Validation error: %s", str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        logger.error("Prediction error: %s", str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during prediction.",
        )


@app.post(
    "/predict/batch",
    response_model=BatchResponse,
    tags=["Prediction"],
    summary="Batch Predict Vehicle Prices",
    description="Predict prices for multiple vehicles in a single request.",
    responses={
        200: {"description": "Batch prediction results"},
        503: {"description": "Model not available"},
    },
)
def predict_batch(batch: BatchInput):
    """
    Batch prediction for multiple vehicles.

    Args:
        batch: BatchInput containing a list of vehicles.

    Returns:
        BatchResponse with all prediction results.
    """
    logger.info("Batch prediction request: %d vehicles", len(batch.vehicles))

    if not inference_service.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not available. Please try again later.",
        )

    inputs = [v.model_dump() for v in batch.vehicles]
    results = inference_service.predict_batch(inputs)

    successful = sum(1 for r in results if "error" not in r)

    return BatchResponse(
        predictions=results,
        total=len(inputs),
        successful=successful,
    )


@app.get(
    "/model/info",
    tags=["System"],
    summary="Model Information",
    description="Get information about the loaded model.",
)
def model_info():
    """
    Return information about the currently loaded model.

    Returns:
        Dictionary with model metadata.
    """
    return {
        "model_type": "RandomForestRegressor",
        "features": {
            "numeric": data_config.numeric_features,
            "categorical": data_config.categorical_features,
        },
        "model_loaded": inference_service.is_ready,
        "api_version": api_config.version,
    }


# ============================================================
# Global Exception Handler
# ============================================================
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle any unhandled exceptions globally."""
    logger.error("Unhandled exception: %s", str(exc))
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "An internal server error occurred.",
            "error_code": "INTERNAL_ERROR",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


# ============================================================
# Entry Point
# ============================================================
if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=api_config.host,
        port=api_config.port,
        reload=True,
    )
