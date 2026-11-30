
import os
import gc
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

print("=" * 65)
print("WATER POTABILITY - SOFT VOTING EXPERIMENT")
print("=" * 65)

# --------------------------------------------------
# 1. LOAD TEST DATA
# --------------------------------------------------

print("\n1. Loading test dataset...")

X_test = pd.read_csv("results/X_test_processed.csv")
y_test = pd.read_csv("results/y_test.csv").squeeze()

# Remove unwanted index columns
X_test = X_test.loc[
    :, ~X_test.columns.astype(str).str.contains("^Unnamed")
]

y_test = np.asarray(y_test).ravel()

print("Test shape:", X_test.shape)
print("Target shape:", y_test.shape)

# --------------------------------------------------
# 2. DEFINE SAVED MODELS
# --------------------------------------------------

model_paths = {
    "Random Forest": "models/best_tuned_model.pkl",
    "CatBoost": "models/catboost_model.pkl",
    "XGBoost": "models/xgboost_model.pkl"
}

probabilities = {}

# --------------------------------------------------
# 3. LOAD MODELS AND GENERATE PROBABILITIES
# --------------------------------------------------

print("\n2. Loading saved models and generating predictions...")

for name, path in model_paths.items():

    print(f"\nLoading {name}...")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")

    model = joblib.load(path)

    print("Model loaded:", type(model).__name__)

    # Check feature compatibility
    if name == "CatBoost":

        expected_features = list(model.feature_names_)

        if expected_features != list(X_test.columns):
            raise ValueError(
                f"Feature mismatch for {name}.\n"
                f"Expected: {expected_features}\n"
                f"Received: {list(X_test.columns)}"
            )

    elif hasattr(model, "feature_names_in_"):

        expected_features = list(model.feature_names_in_)

        if expected_features != list(X_test.columns):
            raise ValueError(
                f"Feature mismatch for {name}.\n"
                f"Expected: {expected_features}\n"
                f"Received: {list(X_test.columns)}"
            )

    # Find probability column corresponding to class 1
    model_classes = np.asarray(model.classes_)
    positive_indices = np.where(model_classes == 1)[0]

    if len(positive_indices) == 0:
        raise ValueError(f"Class 1 not found in {name}")

    # Generate class-1 probabilities
    model_probability = model.predict_proba(X_test)[
        :, positive_indices[0]
    ]

    probabilities[name] = model_probability

    print("Predictions generated successfully.")

    del model
    gc.collect()

# --------------------------------------------------
# 4. SOFT VOTING
# --------------------------------------------------

print("\n3. Combining model probabilities...")

probability_matrix = np.column_stack(
    list(probabilities.values())
)

ensemble_probability = np.mean(
    probability_matrix,
    axis=1
)

# Standard classification threshold
threshold = 0.50

ensemble_prediction = (
    ensemble_probability >= threshold
).astype(int)

print("Soft voting completed.")
print("Threshold:", threshold)

# --------------------------------------------------
# 5. EVALUATE ENSEMBLE
# --------------------------------------------------

print("\n4. Evaluating ensemble...")

accuracy = accuracy_score(
    y_test, ensemble_prediction
)

precision = precision_score(
    y_test, ensemble_prediction, zero_division=0
)

recall = recall_score(
    y_test, ensemble_prediction, zero_division=0
)

f1 = f1_score(
    y_test, ensemble_prediction, zero_division=0
)

macro_f1 = f1_score(
    y_test, ensemble_prediction, average="macro"
)

roc_auc = roc_auc_score(
    y_test, ensemble_probability
)

balanced_acc = balanced_accuracy_score(
    y_test, ensemble_prediction
)

print("\n" + "=" * 65)
print("SOFT VOTING RESULTS")
print("=" * 65)

print(f"Accuracy:           {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision:          {precision:.4f}")
print(f"Recall:             {recall:.4f}")
print(f"F1 Score:           {f1:.4f}")
print(f"Macro F1:           {macro_f1:.4f}")
print(f"ROC-AUC:            {roc_auc:.4f}")
print(f"Balanced Accuracy:  {balanced_acc:.4f}")

# --------------------------------------------------
# 6. CLASSIFICATION REPORT
# --------------------------------------------------

print("\n5. Classification Report:")

print(
    classification_report(
        y_test,
        ensemble_prediction,
        target_names=["Not Potable", "Potable"],
        zero_division=0
    )
)

# --------------------------------------------------
# 7. CONFUSION MATRIX
# --------------------------------------------------

print("\n6. Confusion Matrix:")

cm = confusion_matrix(y_test, ensemble_prediction)

print(cm)

# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

print("\n7. Saving results...")

output_dir = "results/ensemble"
os.makedirs(output_dir, exist_ok=True)

results = pd.DataFrame([{
    "Model": "Soft Voting (RF + CatBoost + XGBoost)",
    "Threshold": threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "Macro_F1": macro_f1,
    "ROC_AUC": roc_auc,
    "Balanced_Accuracy": balanced_acc
}])

output_path = os.path.join(
    output_dir,
    "soft_voting_results.csv"
)

results.to_csv(output_path, index=False)

print("Results saved to:", output_path)

print("\n" + "=" * 65)
print("SOFT VOTING EXPERIMENT COMPLETED")
print("=" * 65)

print(
    "\nNOTE: These results use the previously reused test set "
    "and are exploratory, not an unbiased final evaluation."
)
