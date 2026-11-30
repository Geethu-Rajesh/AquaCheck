
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "water_potability.csv"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Separate features and target
X = df.drop(columns=["Potability"])
y = df["Potability"]

# Identify numerical features
numeric_features = X.columns.tolist()

# Preprocessing pipeline:
# 1. Replace missing values with median
# 2. Standardize features
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features)
    ]
)

# Split dataset (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Fit preprocessing only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Save processed datasets
feature_names = numeric_features

X_train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names,
    index=X_train.index
)

X_test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names,
    index=X_test.index
)

X_train_df.to_csv(RESULTS_DIR / "X_train_processed.csv", index=False)
X_test_df.to_csv(RESULTS_DIR / "X_test_processed.csv", index=False)
y_train.to_csv(RESULTS_DIR / "y_train.csv", index=False)
y_test.to_csv(RESULTS_DIR / "y_test.csv", index=False)

# Save preprocessing pipeline for future predictions
joblib.dump(preprocessor, MODELS_DIR / "preprocessor.pkl")

# Summary
print("=" * 60)
print("DATA PREPROCESSING COMPLETED")
print("=" * 60)

print("\nOriginal dataset shape:", df.shape)
print("Training features shape:", X_train_processed.shape)
print("Testing features shape:", X_test_processed.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nMissing values after preprocessing:")
print(pd.DataFrame(X_train_processed, columns=feature_names).isnull().sum())

print("\nGenerated files:")
print("- X_train_processed.csv")
print("- X_test_processed.csv")
print("- y_train.csv")
print("- y_test.csv")
print("- preprocessor.pkl")

print("\n" + "=" * 60)
