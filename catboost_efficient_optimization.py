
import os
import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

print("=" * 65)
print("CATBOOST EFFICIENT OPTIMIZATION")
print("=" * 65)

# Load training data only
X = pd.read_csv("results/X_train_processed.csv")
y = pd.read_csv("results/y_train.csv").squeeze()

X = X.loc[:, ~X.columns.astype(str).str.contains("^Unnamed")]
y = np.asarray(y).ravel()

print("Training data:", X.shape)

# Small, controlled experiment
configurations = [
    {
        "depth": 4,
        "learning_rate": 0.03,
        "iterations": 500,
        "l2_leaf_reg": 5
    },
    {
        "depth": 5,
        "learning_rate": 0.03,
        "iterations": 500,
        "l2_leaf_reg": 5
    },
    {
        "depth": 6,
        "learning_rate": 0.03,
        "iterations": 500,
        "l2_leaf_reg": 7
    },
    {
        "depth": 5,
        "learning_rate": 0.05,
        "iterations": 400,
        "l2_leaf_reg": 7
    }
]

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

results = []

for i, params in enumerate(configurations, 1):
    print(f"\nConfiguration {i}/{len(configurations)}")
    print(params)

    model = CatBoostClassifier(
        **params,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=42,
        verbose=False,
        thread_count=1,
        allow_writing_files=False
    )

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "macro_f1": "f1_macro",
            "roc_auc": "roc_auc"
        },
        n_jobs=1,
        return_train_score=False
    )

    row = {
        "Configuration": i,
        **params,
        "CV_Accuracy": scores["test_accuracy"].mean(),
        "CV_Macro_F1": scores["test_macro_f1"].mean(),
        "CV_ROC_AUC": scores["test_roc_auc"].mean()
    }

    results.append(row)

    print("CV Accuracy:", round(row["CV_Accuracy"], 4))
    print("CV Macro-F1:", round(row["CV_Macro_F1"], 4))
    print("CV ROC-AUC:", round(row["CV_ROC_AUC"], 4))

results_df = pd.DataFrame(results)

# Choose using a balance of accuracy and Macro-F1
results_df["Combined_Score"] = (
    0.5 * results_df["CV_Accuracy"] +
    0.5 * results_df["CV_Macro_F1"]
)

results_df = results_df.sort_values(
    "Combined_Score",
    ascending=False
)

os.makedirs("results", exist_ok=True)
results_df.to_csv(
    "results/catboost_efficient_optimization.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL CONFIGURATION COMPARISON")
print("=" * 65)
print(results_df.to_string(index=False))

print("\nExperiment saved successfully.")
