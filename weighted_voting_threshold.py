
import os
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    VotingClassifier
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score
)

print("=" * 65)
print("WEIGHTED SOFT VOTING - THRESHOLD OPTIMIZATION")
print("=" * 65)

# Load training data only
X = pd.read_csv("results/X_train_processed.csv")
y = pd.read_csv("results/y_train.csv").squeeze()

X = X.loc[:, ~X.columns.astype(str).str.contains("^Unnamed")]
y = np.asarray(y).ravel()

# Validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

# Base models
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_split=4,
    class_weight="balanced",
    random_state=42,
    n_jobs=1
)

cat = CatBoostClassifier(
    depth=5,
    learning_rate=0.05,
    iterations=400,
    l2_leaf_reg=7,
    loss_function="Logloss",
    random_seed=42,
    verbose=False,
    thread_count=1,
    allow_writing_files=False
)

et = ExtraTreesClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_split=4,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=1
)

# Weighted soft voting
model = VotingClassifier(
    estimators=[
        ("rf", rf),
        ("cat", cat),
        ("et", et)
    ],
    voting="soft",
    weights=[1, 1, 2],
    n_jobs=1
)

print("\nTraining weighted ensemble...")
model.fit(X_train, y_train)

# Validation probabilities
probabilities = model.predict_proba(X_val)[:, 1]

print("\nOptimizing thresholds...")

results = []

for threshold in np.arange(0.30, 0.701, 0.01):
    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "Threshold": round(threshold, 2),
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1": f1_score(y_val, predictions, zero_division=0),
        "Macro_F1": f1_score(
            y_val, predictions, average="macro"
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_val, predictions
        ),
        "ROC_AUC": roc_auc_score(y_val, probabilities)
    })

results_df = pd.DataFrame(results)

best_accuracy = results_df.loc[
    results_df["Accuracy"].idxmax()
]

best_macro_f1 = results_df.loc[
    results_df["Macro_F1"].idxmax()
]

best_balanced = results_df.loc[
    results_df["Balanced_Accuracy"].idxmax()
]

print("\nBEST THRESHOLD FOR ACCURACY")
print(best_accuracy.to_string())

print("\nBEST THRESHOLD FOR MACRO-F1")
print(best_macro_f1.to_string())

print("\nBEST THRESHOLD FOR BALANCED ACCURACY")
print(best_balanced.to_string())

default = results_df.iloc[
    (results_df["Threshold"] - 0.50).abs().argmin()
]

print("\nDEFAULT THRESHOLD (0.50)")
print(default.to_string())

os.makedirs("results/ensemble", exist_ok=True)

results_df.to_csv(
    "results/ensemble/weighted_voting_threshold_results.csv",
    index=False
)

print("\nTOP 10 THRESHOLDS BY ACCURACY")
print(
    results_df.sort_values(
        "Accuracy", ascending=False
    ).head(10).to_string(index=False)
)

print("\nResults saved successfully.")
