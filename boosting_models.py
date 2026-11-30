
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    classification_report
)

from xgboost import XGBClassifier
from catboost import CatBoostClassifier


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


# ==========================================
# LOAD PROCESSED DATA
# ==========================================

X_train = pd.read_csv(RESULTS_DIR / "X_train_processed.csv")
X_test = pd.read_csv(RESULTS_DIR / "X_test_processed.csv")

y_train = pd.read_csv(RESULTS_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(RESULTS_DIR / "y_test.csv").squeeze()

# Remove accidental index columns, if present
X_train = X_train.loc[:, ~X_train.columns.str.contains("^Unnamed")]
X_test = X_test.loc[:, ~X_test.columns.str.contains("^Unnamed")]

print("=" * 60)
print("XGBOOST AND CATBOOST MODEL COMPARISON")
print("=" * 60)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# ==========================================
# DEFINE MODELS
# ==========================================

models = {
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ),

    "CatBoost": CatBoostClassifier(
        iterations=400,
        depth=5,
        learning_rate=0.03,
        loss_function="Logloss",
        verbose=False,
        random_seed=42,
        thread_count=-1
    )
}


# ==========================================
# CROSS VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "macro_f1": "f1_macro",
    "roc_auc": "roc_auc"
}

results = []
trained_models = {}

for name, model in models.items():

    print("\n" + "=" * 60)
    print(f"TRAINING {name}")
    print("=" * 60)

    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    cv_accuracy = np.mean(cv_results["test_accuracy"])
    cv_macro_f1 = np.mean(cv_results["test_macro_f1"])
    cv_roc_auc = np.mean(cv_results["test_roc_auc"])

    print("\nCross-validation results:")
    print(f"Accuracy : {cv_accuracy:.4f}")
    print(f"Macro F1 : {cv_macro_f1:.4f}")
    print(f"ROC-AUC  : {cv_roc_auc:.4f}")

    # Fit on complete training data
    model.fit(X_train, y_train)

    # Test predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    test_accuracy = accuracy_score(y_test, y_pred)
    test_precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    test_recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    test_f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    test_macro_f1 = f1_score(
        y_test, y_pred, average="macro"
    )
    test_roc_auc = roc_auc_score(y_test, y_prob)
    test_balanced_accuracy = balanced_accuracy_score(
        y_test, y_pred
    )

    print("\nTest results:")
    print(f"Accuracy          : {test_accuracy:.4f}")
    print(f"Precision         : {test_precision:.4f}")
    print(f"Recall            : {test_recall:.4f}")
    print(f"F1 Score          : {test_f1:.4f}")
    print(f"Macro F1          : {test_macro_f1:.4f}")
    print(f"ROC-AUC           : {test_roc_auc:.4f}")
    print(f"Balanced Accuracy : {test_balanced_accuracy:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    results.append({
        "Model": name,
        "CV Accuracy": cv_accuracy,
        "CV Macro F1": cv_macro_f1,
        "CV ROC-AUC": cv_roc_auc,
        "Test Accuracy": test_accuracy,
        "Test Precision": test_precision,
        "Test Recall": test_recall,
        "Test F1": test_f1,
        "Test Macro F1": test_macro_f1,
        "Test ROC-AUC": test_roc_auc,
        "Test Balanced Accuracy": test_balanced_accuracy
    })

    trained_models[name] = model

    print(f"\n{name} training completed!")


# ==========================================
# SAVE RESULTS
# ==========================================

comparison_df = pd.DataFrame(results)

comparison_df = comparison_df.sort_values(
    by="CV Macro F1",
    ascending=False
)

comparison_df.to_csv(
    RESULTS_DIR / "boosting_model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL BOOSTING MODEL COMPARISON")
print("=" * 60)

print(comparison_df.to_string(index=False))

print("\nResults saved to:")
print(RESULTS_DIR / "boosting_model_comparison.csv")


# ==========================================
# SAVE TRAINED MODELS
# ==========================================

joblib.dump(
    trained_models["XGBoost"],
    MODELS_DIR / "xgboost_model.pkl"
)

joblib.dump(
    trained_models["CatBoost"],
    MODELS_DIR / "catboost_model.pkl"
)

print("\nTrained models saved successfully!")
