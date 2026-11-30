
import pandas as pd

from pathlib import Path
from scipy.stats import randint

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier

import joblib

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

# ==========================================
# LOAD RAW DATA
# ==========================================

df = pd.read_csv(
    BASE_DIR / "dataset" / "water_potability.csv"
)

X = df.drop(columns=["Potability"])
y = df["Potability"]

# Recreate the original stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("=" * 60)
print("EXTRA TREES HYPERPARAMETER OPTIMIZATION")
print("=" * 60)

# ==========================================
# PIPELINE
# ==========================================

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", ExtraTreesClassifier(
        random_state=42,
        n_jobs=1
    ))
])

# ==========================================
# PARAMETER DISTRIBUTIONS
# ==========================================

param_distributions = {
    "model__n_estimators": [300, 500, 700],
    "model__max_depth": [None, 8, 12, 16, 20, 30],
    "model__min_samples_split": randint(2, 15),
    "model__min_samples_leaf": [1, 2, 3, 4, 5, 8],
    "model__max_features": ["sqrt", 0.7, 1.0],
    "model__class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ]
}

# ==========================================
# RANDOMIZED SEARCH
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=40,
    scoring="accuracy",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1,
    refit=True
)

print("\nStarting RandomizedSearchCV...")

search.fit(X_train, y_train)

# ==========================================
# RESULTS
# ==========================================

print("\n" + "=" * 60)
print("OPTIMIZATION RESULTS")
print("=" * 60)

print("\nBest CV Accuracy:")
print(round(search.best_score_, 4))

print("\nBest Parameters:")
for key, value in search.best_params_.items():
    print(f"{key}: {value}")

# ==========================================
# TEST EVALUATION
# ==========================================

best_model = search.best_estimator_

y_pred = best_model.predict(X_test)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

test_accuracy = accuracy_score(y_test, y_pred)

print("\nTest Accuracy:")
print(round(test_accuracy, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ==========================================
# SAVE MODEL AND RESULTS
# ==========================================

joblib.dump(
    best_model,
    MODELS_DIR / "optimized_extra_trees.pkl"
)

cv_results = pd.DataFrame(search.cv_results_)

cv_results.to_csv(
    RESULTS_DIR / "extra_trees_random_search.csv",
    index=False
)

summary = pd.DataFrame([{
    "Best CV Accuracy": search.best_score_,
    "Test Accuracy": test_accuracy,
    "Best Parameters": str(search.best_params_)
}])

summary.to_csv(
    RESULTS_DIR / "optimized_extra_trees_summary.csv",
    index=False
)

print("\nModel saved: models/optimized_extra_trees.pkl")
print("Results saved in results folder.")
