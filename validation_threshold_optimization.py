
import os
import gc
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

print("=" * 65)
print("WATER POTABILITY - VALIDATION THRESHOLD OPTIMIZATION")
print("=" * 65)

# --------------------------------------------------
# 1. LOAD TRAINING DATA
# --------------------------------------------------

print("\n1. Loading training data...")

X = pd.read_csv("results/X_train_processed.csv")
y = pd.read_csv("results/y_train.csv").squeeze()

X = X.loc[:, ~X.columns.astype(str).str.contains("^Unnamed")]
y = np.asarray(y).ravel()

print("Dataset shape:", X.shape)
print("Target shape:", y.shape)

# --------------------------------------------------
# 2. CREATE VALIDATION SPLIT
# --------------------------------------------------

print("\n2. Creating stratified validation split...")

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

# --------------------------------------------------
# 3. LOAD MODEL CONFIGURATIONS
# --------------------------------------------------

model_paths = {
    "Random Forest": "models/best_tuned_model.pkl",
    "CatBoost": "models/catboost_model.pkl",
    "XGBoost": "models/xgboost_model.pkl"
}

validation_probabilities = {}

# --------------------------------------------------
# 4. TRAIN FRESH MODEL COPIES
# --------------------------------------------------

print("\n3. Training fresh model copies...")

for name, path in model_paths.items():

    print("\n" + "-" * 50)
    print("Model:", name)

    original_model = joblib.load(path)

    # Create an unfitted copy with the saved hyperparameters
    model = clone(original_model)

    # Limit CPU usage
    params = model.get_params(deep=False)

    if "n_jobs" in params:
        model.set_params(n_jobs=1)

    if "thread_count" in params:
        model.set_params(thread_count=1)

    if name == "CatBoost":
        model.set_params(verbose=False)

    print("Fitting model...")

    model.fit(X_train, y_train)

    classes = np.asarray(model.classes_)
    positive_index = np.where(classes == 1)[0]

    if len(positive_index) == 0:
        raise ValueError("Potable class not found.")

    probabilities = model.predict_proba(X_val)[
        :, positive_index[0]
    ]

    validation_probabilities[name] = probabilities

    print("Validation predictions generated.")

    del model
    del original_model
    gc.collect()

# --------------------------------------------------
# 5. CREATE SOFT VOTING PROBABILITIES
# --------------------------------------------------

print("\n4. Combining validation probabilities...")

probability_matrix = np.column_stack(
    list(validation_probabilities.values())
)

ensemble_probability = np.mean(
    probability_matrix,
    axis=1
)

# --------------------------------------------------
# 6. SEARCH FOR BEST THRESHOLD
# --------------------------------------------------

print("\n5. Searching classification thresholds...")

threshold_results = []

for threshold in np.arange(0.20, 0.801, 0.01):

    predictions = (
        ensemble_probability >= threshold
    ).astype(int)

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1_Score": f1_score(
            y_val, predictions, zero_division=0
        ),
        "Macro_F1": f1_score(
            y_val, predictions, average="macro"
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_val, predictions
        )
    })

results_df = pd.DataFrame(threshold_results)

# Select threshold using validation Macro F1
best_row = results_df.loc[
    results_df["Macro_F1"].idxmax()
]

best_threshold = float(best_row["Threshold"])

# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("BEST VALIDATION THRESHOLD")
print("=" * 65)

print(f"Threshold:          {best_threshold:.2f}")
print(f"Accuracy:           {best_row['Accuracy']:.4f}")
print(f"Precision:          {best_row['Precision']:.4f}")
print(f"Recall:             {best_row['Recall']:.4f}")
print(f"F1 Score:           {best_row['F1_Score']:.4f}")
print(f"Macro F1:           {best_row['Macro_F1']:.4f}")
print(f"Balanced Accuracy:  {best_row['Balanced_Accuracy']:.4f}")

print("\nTop 10 thresholds by Macro F1:")

print(
    results_df.sort_values(
        "Macro_F1",
        ascending=False
    ).head(10).to_string(index=False)
)

# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

output_dir = "results/ensemble"
os.makedirs(output_dir, exist_ok=True)

results_df.to_csv(
    os.path.join(output_dir, "threshold_comparison.csv"),
    index=False
)

pd.DataFrame([{
    "Best_Threshold": best_threshold,
    "Validation_Accuracy": best_row["Accuracy"],
    "Validation_Precision": best_row["Precision"],
    "Validation_Recall": best_row["Recall"],
    "Validation_F1": best_row["F1_Score"],
    "Validation_Macro_F1": best_row["Macro_F1"],
    "Validation_Balanced_Accuracy": best_row["Balanced_Accuracy"]
}]).to_csv(
    os.path.join(output_dir, "best_threshold.csv"),
    index=False
)

print("\nResults saved:")
print("results/ensemble/threshold_comparison.csv")
print("results/ensemble/best_threshold.csv")

print("\n" + "=" * 65)
print("THRESHOLD OPTIMIZATION COMPLETED")
print("=" * 65)
