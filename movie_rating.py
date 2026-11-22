# Movie Rating Prediction
# CodSoft Data Science Internship

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Load Dataset
data = pd.read_csv("data/IMDb Movies India.csv", encoding="latin1")

print("Dataset Loaded Successfully!")
print(data.head())

# Select Features
features = [
    "Genre",
    "Director",
    "Actor 1",
    "Actor 2",
    "Actor 3",
    "Year",
    "Duration",
    "Votes"
]

# Check available columns
features = [col for col in features if col in data.columns]

X = data[features].copy()
y = pd.to_numeric(data["Rating"], errors="coerce")

# Remove missing target values
valid = y.notna()
X = X[valid]
y = y[valid]

# Identify numeric and categorical columns
numeric_cols = []
categorical_cols = []

for col in X.columns:
    converted = pd.to_numeric(X[col], errors="coerce")

    if converted.notna().mean() >= 0.5:
        X[col] = converted
        numeric_cols.append(col)
    else:
        categorical_cols.append(col)

# Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore",
                              min_frequency=2))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

# Machine Learning Model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=150,
        random_state=42,
        n_jobs=-1
    ))
])

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Model Evaluation
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nMovie Rating Prediction Results")
print("--------------------------------")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

print("\nModel Training Completed Successfully!")
