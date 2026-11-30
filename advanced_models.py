
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    AdaBoostClassifier,
    RandomForestClassifier
)

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

X_train = pd.read_csv(RESULTS_DIR / "X_train_processed.csv")
X_test = pd.read_csv(RESULTS_DIR / "X_test_processed.csv")
y_train = pd.read_csv(RESULTS_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(RESULTS_DIR / "y_test.csv").squeeze()

models = {
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),

    "Hist Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42
    ),

    "AdaBoost": AdaBoostClassifier(
        n_estimators=150,
        learning_rate=0.05,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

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
    print("EVALUATING:", name)
    print("=" * 60)

    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = model.decision_function(X_test)

    cv_accuracy = cv_results["test_accuracy"].mean()
    cv_macro_f1 = cv_results["test_macro_f1"].mean()
    cv_roc_auc = cv_results["test_roc_auc"].mean()

    test_accuracy = accuracy_score(y_test, y_pred)
    test_macro_f1 = f1_score(
        y_test, y_pred, average="macro"
    )

    test_roc_auc = roc_auc_score(y_test, y_score)

    results.append({
        "Model": name,
        "CV_Accuracy": cv_accuracy,
        "CV_Macro_F1": cv_macro_f1,
        "CV_ROC_AUC": cv_roc_auc,
        "Test_Accuracy": test_accuracy,
        "Test_Macro_F1": test_macro_f1,
        "Test_ROC_AUC": test_roc_auc,
        "Balanced_Accuracy": balanced_accuracy_score(
            y_test, y_pred
        )
    })

    trained_models[name] = model

    print(f"CV Accuracy: {cv_accuracy:.4f}")
    print(f"CV Macro F1: {cv_macro_f1:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Macro F1: {test_macro_f1:.4f}")
    print(f"Test ROC-AUC: {test_roc_auc:.4f}")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV_Accuracy",
    ascending=False
)

print("\n" + "=" * 65)
print("ADVANCED MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

results_df.to_csv(
    RESULTS_DIR / "advanced_model_comparison.csv",
    index=False
)

print("\nSaved: results/advanced_model_comparison.csv")
print("\nADVANCED MODEL EVALUATION COMPLETED!")
