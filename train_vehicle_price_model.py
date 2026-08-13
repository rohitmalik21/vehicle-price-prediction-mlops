# ============================================================
# Step A: Pipeline Implementation using Pipes and Filters Pattern
# Vehicle Price Prediction System
# ============================================================

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error


# ------------------------------------------------------------
# 1. Sample Historical Vehicle Dataset
# In real implementation, this data can come from dealer logs,
# online listings, sales records, or vehicle databases.
# ------------------------------------------------------------

data = {
    "make": [
        "Toyota", "Honda", "Ford", "Toyota", "Honda",
        "BMW", "Hyundai", "Nissan", "Mercedes", "Audi",
        "Toyota", "Ford", "Honda", "Hyundai", "BMW"
    ],
    "model": [
        "Camry", "Civic", "Figo", "Corolla", "City",
        "X3", "Creta", "Altima", "C-Class", "A4",
        "Innova", "EcoSport", "Accord", "Verna", "X5"
    ],
    "year": [
        2018, 2019, 2017, 2020, 2016,
        2021, 2020, 2018, 2022, 2021,
        2019, 2017, 2020, 2018, 2022
    ],
    "mileage": [
        45000, 30000, 60000, 15000, 80000,
        20000, 25000, 55000, 12000, 18000,
        40000, 70000, 22000, 52000, 10000
    ],
    "fuel_type": [
        "Petrol", "Petrol", "Diesel", "Petrol", "Diesel",
        "Diesel", "Petrol", "Petrol", "Petrol", "Diesel",
        "Diesel", "Petrol", "Hybrid", "Diesel", "Petrol"
    ],
    "transmission": [
        "Automatic", "Manual", "Manual", "Automatic", "Manual",
        "Automatic", "Manual", "Automatic", "Automatic", "Automatic",
        "Manual", "Manual", "Automatic", "Manual", "Automatic"
    ],
    "condition": [
        "Good", "Excellent", "Fair", "Excellent", "Good",
        "Excellent", "Good", "Fair", "Excellent", "Good",
        "Good", "Fair", "Excellent", "Good", "Excellent"
    ],
    "engine_capacity": [
        2.5, 1.8, 1.2, 1.8, 1.5,
        2.0, 1.5, 2.0, 2.0, 2.0,
        2.4, 1.5, 2.0, 1.5, 3.0
    ],
    "ownership": [
        "First", "First", "Second", "First", "Second",
        "First", "First", "Second", "First", "First",
        "Second", "Third", "First", "Second", "First"
    ],
    "location": [
        "Delhi", "Mumbai", "Pune", "Delhi", "Chennai",
        "Bangalore", "Delhi", "Mumbai", "Bangalore", "Pune",
        "Chennai", "Delhi", "Mumbai", "Pune", "Bangalore"
    ],
    "price": [
        18000, 19500, 12000, 23000, 11000,
        42000, 21000, 15000, 50000, 44000,
        26000, 13000, 28000, 16000, 62000
    ]
}

df = pd.DataFrame(data)

print("Dataset Preview:")
print(df.head())


# ------------------------------------------------------------
# 2. Separate Input Features and Target Variable
# ------------------------------------------------------------

X = df.drop("price", axis=1)
y = df["price"]


# ------------------------------------------------------------
# 3. Train-Test Split
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)


# ------------------------------------------------------------
# 4. Define Numerical and Categorical Features
# ------------------------------------------------------------

numeric_features = ["year", "mileage", "engine_capacity"]

categorical_features = [
    "make",
    "model",
    "fuel_type",
    "transmission",
    "condition",
    "ownership",
    "location"
]


# ------------------------------------------------------------
# 5. Define Filters / Pipeline Components
# ------------------------------------------------------------

# Numerical filter:
# Step 1: Fill missing numerical values using median
# Step 2: Scale numerical values using StandardScaler

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# Categorical filter:
# Step 1: Fill missing categorical values using most frequent value
# Step 2: Convert categories into numerical form using OneHotEncoder

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)


# Combine numerical and categorical filters
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# ------------------------------------------------------------
# 6. Build Complete ML Pipeline
# ------------------------------------------------------------

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ))
    ]
)


# ------------------------------------------------------------
# 7. Train the Pipeline
# ------------------------------------------------------------

model_pipeline.fit(X_train, y_train)

print("\nModel pipeline trained successfully.")


# ------------------------------------------------------------
# 8. Evaluate the Model
# ------------------------------------------------------------

y_pred = model_pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
mape = mean_absolute_percentage_error(y_test, y_pred) * 100

print("\nModel Evaluation Results:")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.2f}")
print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")


# ------------------------------------------------------------
# 9. Save the Trained Pipeline as Model Artifact
# ------------------------------------------------------------

joblib.dump(model_pipeline, "vehicle_price_model.pkl")

print("\nModel pipeline saved as vehicle_price_model.pkl")