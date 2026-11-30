
import os
import gc
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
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
print("WATER POTABILITY - FINAL ENSEMBLE EVALUATION")
print("=" * 65)

# 1. Load training and test data
print("\n1. Loading datasets...")

X_train = pd.read_csv("results/X_train_processed.csv")
X_test = pd.read_csv("results/X_test_processed.csv")

y_train = np.asarray(
    pd.read_csv("results/y_train.csv").squeeze()
).ravel()

y_test = np.asarray(
    pd.read_csv("results/y_test.csv").squeeze()
).ravel()

X_train = X_train.loc[
    :, ~X_train.columns.astype(str).str.contains("^Unnamed")
]

X_test = X_test.loc[
    :, ~X_test.columns.astype(str).str.contains("^Unnamed")
]

if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and test feature columns differ.")

print("Training:", X_train.shape)
print("Testing:", X_test.shape)

# 2. Load selected threshold
threshold_data = pd.read_csv(
    "results/ensemble/best_threshold.csv"
)

threshold = float(
    threshold_data.loc[0, "Best_Threshold"]
)

print("\nSelected threshold:", threshold)

# 3. Define models
model_paths = {
    "Random Forest": "models/best_tuned_model.pkl",
    "CatBoost": "models/catboost_model.pkl",
    "XGBoost": "models/xgboost_model.pkl"
}

test_probabilities = {}

# 4. Train fresh model copies on full training data
print("\n2. Training models on full training data...")

for name, path in model_paths.items():

    print("\nTraining:", name)

    original_model = joblib.load(path)
    model = clone(original_model)

    params = model.get_params(deep=False)

    if "n_jobs" in params:
        model.set_params(n_jobs=1)

    if "thread_count" in params:
        model.set_params(thread_count=1)

    if name == "CatBoost":
        model.set_params(verbose=False)

    model.fit(X_train, y_train)

    classes = np.asarray(model.classes_)
    positive_index = np.where(classes == 1)[0]

    if len(positive_index) == 0:
        raise ValueError("Potable class missing.")

    probability = model.predict_proba(X_test)[
        :, positive_index[0]
    ]

    test_probabilities[name] = probability

    print("Test predictions generated.")

    del model
    del original_model
    gc.collect()

# 5. Soft voting
print("\n3. Generating ensemble predictions...")

probability_matrix = np.column_stack(
    list(test_probabilities.values())
)

ensemble_probability = np.mean(
    probability_matrix,
    axis=1
)

prediction = (
    ensemble_probability >= threshold
).astype(int)

# 6. Metrics
print("\n4. Evaluating ensemble...")

metrics = {
    "Accuracy": accuracy_score(y_test, prediction),
    "Precision": precision_score(
        y_test, prediction, zero_division=0
    ),
    "Recall": recall_score(
        y_test, prediction, zero_division=0
    ),
    "F1_Score": f1_score(
        y_test, prediction, zero_division=0
    ),
    "Macro_F1": f1_score(
        y_test, prediction, average="macro"
    ),
    "ROC_AUC": roc_auc_score(
        y_test, ensemble_probability
    ),
    "Balanced_Accuracy": balanced_accuracy_score(
        y_test, prediction
    )
}

print("\n" + "=" * 65)
print("FINAL ENSEMBLE TEST RESULTS")
print("=" * 65)

for name, value in metrics.items():
    print(f"{name:22}: {value:.4f} ({value * 100:.2f}%)" if name == "Accuracy" else f"{name:22}: {value:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        prediction,
        target_names=["Not Potable", "Potable"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, prediction))

# 7. Save results
os.makedirs("results/ensemble", exist_ok=True)

pd.DataFrame([{
    "Model": "Soft Voting - Validation Selected Threshold",
    "Threshold": threshold,
    **metrics
}]).to_csv(
    "results/ensemble/final_ensemble_results.csv",
    index=False
)

print("\nResults saved to:")
print("results/ensemble/final_ensemble_results.csv")

print("\nEvaluation completed.")
