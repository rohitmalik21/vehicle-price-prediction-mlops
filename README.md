# Vehicle Price Prediction System - Assignment II

**Course:** AIMLCZG546 - Software Engineering for Machine Learning  
**Group No:** 118  
**Date:** August 2026

---

## Group Members

| Sl. No | BITS ID | Name | Contribution (Qualitative) | % Contribution |
|--------|---------|------|---------------------------|----------------|
| 1 | 2024AD05351 | There Sukanya | Code refactoring (OOP design), data ingestion module, documentation | 25% |
| 2 | 2024AC05813 | Shajna Thykeel | Feature engineering module, data validation tests, quality metrics | 25% |
| 3 | 2024AC05988 | Rohit Malik | REST API design (FastAPI), integration tests, deployment config | 25% |
| 4 | 2024AD05123 | Suraj Prakash Uniyal | ML pipeline implementation, model training/inference tests, linting | 25% |

---

## Project Overview

This project builds upon Assignment I and demonstrates **production-grade software engineering practices** for an ML-enabled system. The Vehicle Price Prediction system estimates the fair market value of used vehicles using a Random Forest model, exposed through a FastAPI REST API.

### Key Highlights (Assignment II)

- **Modular OOP Architecture** — Separated into `src/` package with dedicated classes for data ingestion, feature engineering, model training, and inference
- **Research vs Production Code** — Original `train_vehicle_price_model.py` (research) vs `src/` package (production)
- **Proper Error Handling & Logging** — Python `logging` module with INFO, WARNING, ERROR levels across all modules
- **Code Quality Tools** — `black` + `isort` + `flake8` applied with zero lint errors
- **Production REST API** — FastAPI with Pydantic schemas, validation, health checks, batch prediction, Swagger docs
- **Comprehensive Test Suite** — 67 pytest tests covering unit, integration, data validation, and ML-specific tests
- **Model Quality Metrics** — R², MAE, RMSE, MAPE
- **Data Quality Metrics** — Schema validation, missing value detection, range/drift checks

---

## Project Structure

```
SEML/
├── src/                              # Production code (OOP, modular)
│   ├── __init__.py                   # Package initialization
│   ├── config.py                     # Centralized configuration (dataclasses)
│   ├── data_ingestion.py             # DataIngestor class
│   ├── feature_engineering.py        # FeatureEngineer class
│   ├── model_trainer.py              # ModelTrainer class
│   └── inference.py                  # ModelInference class
├── tests/                            # pytest test suite
│   ├── __init__.py
│   ├── test_unit.py                  # Unit tests (17 tests)
│   ├── test_integration.py          # Integration + API tests (12 tests)
│   ├── test_data_validation.py      # Data quality tests (17 tests)
│   └── test_ml_components.py        # ML training & inference tests (15 tests)
├── templates/
│   └── index.html                    # Web UI (split-screen glassmorphism design)
├── app.py                            # Enhanced FastAPI REST API
├── train_vehicle_price_model.py      # Research/prototype code (Assignment I)
├── vehicle_price_model.pkl           # Trained model artifact
├── pyproject.toml                    # black/isort/flake8/pytest config
├── requirements.txt                  # Pinned dependencies
└── README.md                         # This file
```

---

## Setup & Installation

### Prerequisites
- Python 3.9+

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run the Application
```bash
python app.py
```
Or:
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open: http://127.0.0.1:8000

### Available Endpoints
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI for price prediction |
| `/predict` | POST | Single vehicle price prediction |
| `/predict/batch` | POST | Batch prediction (multiple vehicles) |
| `/health` | GET | Health check & model status |
| `/model/info` | GET | Model metadata & feature list |
| `/docs` | GET | Swagger interactive API docs |
| `/redoc` | GET | ReDoc API documentation |

---

## Running Tests

```bash
pytest tests/ -v
```

**Result:** 67 tests passed

### Test Categories
- **Unit Tests** (`test_unit.py`) — DataIngestor, FeatureEngineer, ModelTrainer
- **Integration Tests** (`test_integration.py`) — Full pipeline + API endpoints
- **Data Validation Tests** (`test_data_validation.py`) — Schema, missing values, drift
- **ML Component Tests** (`test_ml_components.py`) — Training overfit, loss decrease, directional tests, metrics

---

## Code Quality

### Linting & Formatting
```bash
black src/ tests/ app.py       # Code formatting
isort src/ tests/ app.py       # Import sorting
flake8 src/ tests/ app.py      # Lint check
```

**Result:** All checks pass with zero errors.

---

## Assignment II Objectives Mapping

### Objective 1: Implementation & Code Sharing [5 Marks]

| # | Requirement | Implementation |
|---|---|---|
| 1 | OOP/Modular refactoring | `src/` package with 5 separate classes |
| 2 | Research vs Production code | `train_vehicle_price_model.py` vs `src/` package |
| 3 | Error handling & Logging | `logging` module across data_ingestion, model_trainer, inference |
| 4 | Code formatting & linting | `black`, `isort`, `flake8` — 0 errors |
| 5 | REST API (FastAPI) | Pydantic schemas, validation, health check, batch API |

### Objective 2: Quality Assurance [5 Marks]

| # | Requirement | Implementation |
|---|---|---|
| 6 | 2+ test types | Unit tests, Integration tests, Data validation tests |
| 7a | Training tests | Overfit small batch, loss decreases with capacity |
| 7b | Inference tests | Output shape, range, directional (mileage/year) |
| 8a | Model quality metrics | R², MAE, RMSE, MAPE |
| 8b | Data quality metrics | Schema validation, missing values, range/drift |
| 9 | Production testing & Security | See below |

### Point 9: Production Testing & Security

**Production Testing Approach — Shadow Deployment:**
The system supports a shadow deployment strategy where the new model version runs in parallel with the existing production model. Both models receive the same live traffic, but only the current model serves responses to users. The shadow model's predictions are logged and compared against actual sale prices to validate performance before promotion. This approach allows safe evaluation without impacting end users.

**Security Consideration — Input Validation:**
The API implements strict input validation using Pydantic field validators and custom range checks to prevent adversarial inputs. All numeric inputs are bounded (year: 1990-2026, mileage: 0-500000, engine: 0.5-6.0L), and categorical inputs are restricted to known valid values. This prevents model exploitation through out-of-distribution inputs that could produce misleading predictions or cause system errors.

---

## Tech Stack

- **ML:** scikit-learn, pandas, numpy, joblib
- **API:** FastAPI, Pydantic, Uvicorn
- **Testing:** pytest, httpx
- **Code Quality:** black, isort, flake8
- **Frontend:** HTML5, CSS3, JavaScript (vanilla)

---

## License

Academic project for BITS Pilani WILP — AIMLCZG546 course.
