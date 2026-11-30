
import os
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    VotingClassifier
)
from sklearn.model_selection import StratifiedKFold, cross_validate

print("=" * 65)
print("SOFT VOTING - FAIR MODEL COMPARISON")
print("=" * 65)

# Load training data only
X = pd.read_csv("results/X_train_processed.csv")
y = pd.read_csv("results/y_train.csv").squeeze()

X = X.loc[:, ~X.columns.astype(str).str.contains("^Unnamed")]
y = np.asarray(y).ravel()

print("Training samples:", len(X))
print("Features:", X.shape[1])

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

models = {
    "Random Forest": rf,
    "CatBoost": cat,
    "Extra Trees": et,
    "Soft Voting": VotingClassifier(
        estimators=[
            ("rf", rf),
            ("cat", cat),
            ("et", et)
        ],
        voting="soft",
        weights=[1, 1, 1],
        n_jobs=1
    )
}

# Identical CV splits for every model
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "macro_f1": "f1_macro",
    "roc_auc": "roc_auc"
}

results = []

for name, model in models.items():
    print("\n" + "-" * 55)
    print("Evaluating:", name)

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False
    )

    row = {
        "Model": name,
        "CV_Accuracy": scores["test_accuracy"].mean(),
        "CV_Accuracy_Std": scores["test_accuracy"].std(),
        "CV_Macro_F1": scores["test_macro_f1"].mean(),
        "CV_ROC_AUC": scores["test_roc_auc"].mean()
    }

    results.append(row)

    print("Accuracy:", round(row["CV_Accuracy"], 4))
    print("Accuracy Std:", round(row["CV_Accuracy_Std"], 4))
    print("Macro-F1:", round(row["CV_Macro_F1"], 4))
    print("ROC-AUC:", round(row["CV_ROC_AUC"], 4))

# Save comparison
results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/ensemble/soft_voting_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(
    results_df.sort_values(
        "CV_Accuracy",
        ascending=False
    ).to_string(index=False)
)

print("\nResults saved successfully.")
