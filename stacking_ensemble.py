
import os
import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    StackingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

print("=" * 65)
print("WATER POTABILITY - STACKING ENSEMBLE")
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
    class_weight="balanced",
    random_state=42,
    n_jobs=1
)

# Meta-model
meta_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        C=0.5,
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
)

# Stacking
stacking_model = StackingClassifier(
    estimators=[
        ("random_forest", rf),
        ("catboost", cat),
        ("extra_trees", et)
    ],
    final_estimator=meta_model,
    stack_method="predict_proba",
    cv=3,
    n_jobs=1,
    passthrough=False
)

print("\nRunning 3-fold cross-validation...")
print("Please wait. Models are trained sequentially.")

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

scores = cross_validate(
    stacking_model,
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

print("\nSTACKING CROSS-VALIDATION RESULTS")
print("Accuracy:", round(scores["test_accuracy"].mean(), 4))
print("Macro-F1:", round(scores["test_macro_f1"].mean(), 4))
print("ROC-AUC:", round(scores["test_roc_auc"].mean(), 4))

print("\nTraining final stacking model on all training data...")
stacking_model.fit(X, y)

os.makedirs("models", exist_ok=True)
os.makedirs("results/ensemble", exist_ok=True)

joblib.dump(
    stacking_model,
    "models/stacking_ensemble.pkl"
)

summary = pd.DataFrame([{
    "Model": "Stacking Ensemble",
    "CV_Accuracy": scores["test_accuracy"].mean(),
    "CV_Macro_F1": scores["test_macro_f1"].mean(),
    "CV_ROC_AUC": scores["test_roc_auc"].mean()
}])

summary.to_csv(
    "results/ensemble/stacking_results.csv",
    index=False
)

print("\nStacking model saved successfully!")
print("Model: models/stacking_ensemble.pkl")
print("Results: results/ensemble/stacking_results.csv")
