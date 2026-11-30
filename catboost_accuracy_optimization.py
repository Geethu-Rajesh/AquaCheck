
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score
)

print("=" * 60)
print("CATBOOST VALIDATION THRESHOLD OPTIMIZATION")
print("=" * 60)

# Load existing training data
X = pd.read_csv("results/X_train_processed.csv")
y = pd.read_csv("results/y_train.csv").squeeze()

X = X.loc[:, ~X.columns.astype(str).str.contains("^Unnamed")]
y = np.asarray(y).ravel()

# Create a validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

# Load original CatBoost and clone it
original_model = joblib.load("models/catboost_model.pkl")
model = clone(original_model)

# Train only on the training portion
print("\nTraining CatBoost...")
model.fit(X_train, y_train)

# Get validation probabilities
probabilities = model.predict_proba(X_val)[:, 1]

# Test thresholds
results = []

for threshold in np.arange(0.20, 0.801, 0.01):
    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "Threshold": round(threshold, 2),
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions, zero_division=0),
        "Recall": recall_score(y_val, predictions, zero_division=0),
        "F1": f1_score(y_val, predictions, zero_division=0),
        "Macro_F1": f1_score(y_val, predictions, average="macro"),
        "Balanced_Accuracy": balanced_accuracy_score(y_val, predictions)
    })

results_df = pd.DataFrame(results)

# Best thresholds by different metrics
best_accuracy = results_df.loc[results_df["Accuracy"].idxmax()]
best_macro_f1 = results_df.loc[results_df["Macro_F1"].idxmax()]

print("\nBEST THRESHOLD FOR ACCURACY")
print(best_accuracy.to_string())

print("\nBEST THRESHOLD FOR MACRO F1")
print(best_macro_f1.to_string())

# Compare with default threshold
default = results_df.iloc[
    (results_df["Threshold"] - 0.50).abs().argmin()
]

print("\nDEFAULT THRESHOLD (0.50)")
print(default.to_string())

# Save results
results_df.to_csv(
    "results/catboost_threshold_optimization.csv",
    index=False
)

print("\nResults saved successfully.")
