# Vehicle Price Prediction System - Assignment II

**Course:** AIMLCZG546 - Software Engineering for Machine Learning  
**Group No:** 118  
**Date:** August 2026

---

## Group Members

| Sl. No | BITS ID | Name | Contribution (Qualitative) | % Contribution |
|--------|---------|------|---------------------------|----------------|
| 1 | 2024AC05988 | Rohit Malik | Overall solution architecture and integration, FastAPI/API implementation, notebook consolidation, repository management, test-result integration, and final report preparation | 25% |
| 2 | 2024AD05123 | Suraj Prakash Uniyal | ML pipeline review, model training and inference testing, model-quality metrics verification, pytest execution, and code-quality/lint validation | 25% |
| 3 | 2024AD05351 | There Sukanya | OOP refactoring review, data-ingestion validation, research-vs-production analysis, and documentation review | 25% |
| 4 | 2024AC05813 | Shajna Thykeel | Feature-engineering review, data-quality validation, schema/missing-value/range testing, and data-quality metrics verification | 25% |

---

## Project Overview

This project builds upon Assignment I and demonstrates **deployment-ready software engineering practices** for an ML-enabled system. The Vehicle Price Prediction system estimates the fair market value of used vehicles using a Random Forest model, exposed through a FastAPI REST API.

> **Note:** This project uses a small demonstration dataset (15 samples) to illustrate the engineering practices. Model accuracy metrics reflect this limitation and are not representative of production performance.

### Key Highlights (Assignment II)

- **Modular OOP Architecture** — Separated into `src/` package with dedicated classes for data ingestion, feature engineering, model training, and inference
- **Research vs Production Code** — Original `train_vehicle_price_model.py` (research) vs `src/` package (production)
- **Proper Error Handling & Logging** — Python `logging` module with INFO, WARNING, ERROR levels across all modules
- **Code Quality Tools** — `black` + `isort` + `flake8` applied with zero lint errors
- **Production REST API** — FastAPI with Pydantic schemas, validation, health checks, batch prediction, Swagger docs
- **Comprehensive Test Suite** — 67 pytest tests covering unit, integration, data validation, and ML-specific tests
- **Model Quality Metrics** — R², MAE, RMSE, MAPE (measured and reported)
- **Data Quality Metrics** — Schema validation, missing value detection, range validation and drift-monitoring indicators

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
├── tests/                            # pytest test suite (67 tests)
│   ├── __init__.py
│   ├── test_unit.py                  # Unit tests (23 tests)
│   ├── test_integration.py           # Integration + API tests (12 tests)
│   ├── test_data_validation.py       # Data quality tests (17 tests)
│   └── test_ml_components.py         # ML training & inference tests (15 tests)
├── templates/
│   └── index.html                    # Web UI (split-screen design)
├── 118.ipynb                         # Assignment notebook with full demo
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

## Model Evaluation Results

### Test Set Metrics (4 samples)

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| R² Score | 0.6910 | > 0.90 | Not Met |
| MAE | $4,668.75 | < $2,000 | Not Met |
| RMSE | $6,891.67 | — | Reported |
| MAPE | 16.06% | ≤ 5% | Not Met |

### Training Set Metrics (11 samples)

| Metric | Value |
|--------|-------|
| R² Score | 0.9500 |
| MAE | $2,785.91 |
| MAPE | 11.02% |

### Why Targets Are Not Met

The demonstration dataset contains only **15 samples** (11 train / 4 test). With such a small dataset:
- The model cannot generalize well to unseen data
- Test set metrics are highly sensitive to which 4 samples end up in the test split
- The model achieves R² = 0.95 on training data, confirming it learns patterns correctly

**With a real-world dataset of 1,000+ samples, these targets would be achievable.**

---

## Running Tests

```bash
pytest tests/ -v
```

### Test Results: 67 passed in 6.24s

| Test File | Type | Count | Coverage |
|-----------|------|-------|----------|
| `test_unit.py` | Unit Tests | 23 | DataIngestor, FeatureEngineer, ModelTrainer |
| `test_integration.py` | Integration Tests | 12 | Full pipeline + API endpoints |
| `test_data_validation.py` | Data Validation | 17 | Schema, missing values, range checks |
| `test_ml_components.py` | ML-Specific | 15 | Training overfit/loss, inference directional/shape |
| **Total** | | **67** | |

---

## Code Quality

### Lint & Format Evidence

```
$ python -m flake8 src/ tests/ app.py --max-line-length=88 --extend-ignore=E203,W503
(no output — 0 errors, 0 warnings)

$ python -m isort --check-only src/ tests/ app.py
(no output — all imports correctly sorted)

$ python -m black --check src/ tests/ app.py
All done! 12 files would be left unchanged.
```

### Tools & Configuration (in `pyproject.toml`)
- **black** — code formatting, line-length=88
- **isort** — import sorting, black-compatible profile
- **flake8** — linting, max-line-length=88, ignores E203/W503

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
| 7b | Inference tests | Output shape, range, directional (mileage/year), invariance |
| 8a | Model quality metrics | R², MAE, RMSE, MAPE (measured on test set) |
| 8b | Data quality metrics | Schema validation, missing value checks, range validation |
| 9 | Production testing & Security | Shadow deployment + input validation (see below) |

### Point 9: Production Testing & Security

**Production Testing Approach — Shadow Deployment:**  
The system supports a shadow deployment strategy where the new model version runs in parallel with the existing production model. Both models receive the same live traffic, but only the current model serves responses to users. The shadow model's predictions are logged and compared against actual sale prices to validate performance before promotion.

**Security Consideration — Input Validation:**  
The API implements strict input validation using Pydantic field validators and custom range checks. All numeric inputs are bounded (year: 1990-2026, mileage: 0-500,000, engine: 0.5-6.0L), and categorical inputs are restricted to known valid values. This prevents model exploitation through out-of-distribution inputs that could produce misleading predictions.

---

## Dataset Limitation

This project uses a **small demonstration dataset (15 samples)** to illustrate software engineering practices. The model and predictions are for demonstration purposes only. In a real deployment:
- A dataset of 1,000+ labeled samples would be required
- Feature engineering would include additional signals (service history, accident records, market trends)
- Model selection would involve cross-validation and hyperparameter tuning
- Production monitoring would track prediction drift over time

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
