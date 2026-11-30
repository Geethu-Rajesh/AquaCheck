
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import GridSearchCV, StratifiedKFold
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

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Project paths
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

# Load processed datasets
X_train = pd.read_csv(RESULTS_DIR / "X_train_processed.csv")
X_test = pd.read_csv(RESULTS_DIR / "X_test_processed.csv")
y_train = pd.read_csv(RESULTS_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(RESULTS_DIR / "y_test.csv").squeeze()

# Define models and parameter grids
model_parameters = {
    "Logistic Regression": {
        "model": LogisticRegression(max_iter=2000, random_state=42),
        "params": {
            "C": [0.01, 0.1, 1, 10, 100],
            "class_weight": [None, "balanced"]
        }
    },

    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {
            "max_depth": [3, 5, 8, 10, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "class_weight": [None, "balanced"]
        }
    },

    "Random Forest": {
        "model": RandomForestClassifier(random_state=42, n_jobs=-1),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "class_weight": [None, "balanced"]
        }
    },

    "KNN": {
        "model": KNeighborsClassifier(),
        "params": {
            "n_neighbors": [3, 5, 7, 9, 11],
            "weights": ["uniform", "distance"],
            "p": [1, 2]
        }
    },

    "SVM": {
        "model": SVC(random_state=42),
        "params": {
            "C": [0.1, 1, 10],
            "kernel": ["linear", "rbf"],
            "gamma": ["scale", "auto"],
            "class_weight": [None, "balanced"]
        }
    }
}

# Stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

tuning_results = []
best_models = {}

# Tune each model
for name, configuration in model_parameters.items():

    print("\n" + "=" * 65)
    print("TUNING:", name)
    print("=" * 65)

    grid = GridSearchCV(
        estimator=configuration["model"],
        param_grid=configuration["params"],
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    best_models[name] = best_model

    # Evaluate on untouched test data
    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    balanced_acc = balanced_accuracy_score(y_test, y_pred)

    # SVC does not expose predict_proba by default.
    if hasattr(best_model, "predict_proba"):
        y_score = best_model.predict_proba(X_test)[:, 1]
    else:
        y_score = best_model.decision_function(X_test)

    roc_auc = roc_auc_score(y_test, y_score)

    tuning_results.append({
        "Model": name,
        "CV_Macro_F1": grid.best_score_,
        "Accuracy": accuracy,
        "Precision_Class_1": precision,
        "Recall_Class_1": recall,
        "F1_Class_1": f1,
        "Macro_F1": macro_f1,
        "Balanced_Accuracy": balanced_acc,
        "ROC_AUC": roc_auc
    })

    print("\nBest Parameters:")
    print(grid.best_params_)

    print("\nBest Cross-Validation Macro F1:")
    print(round(grid.best_score_, 4))

    print("\nTest Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("\nTest Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

# Compare tuned models
tuning_df = pd.DataFrame(tuning_results)
tuning_df = tuning_df.sort_values(
    by="Macro_F1",
    ascending=False
)

print("\n" + "=" * 65)
print("TUNED MODEL COMPARISON")
print("=" * 65)

print(tuning_df.to_string(index=False))

# Save results
tuning_df.to_csv(
    RESULTS_DIR / "tuned_model_comparison.csv",
    index=False
)

# Select best tuned model using test macro F1 for reporting.
# Final model selection should also consider CV performance.
best_name = tuning_df.iloc[0]["Model"]
best_model = best_models[best_name]

joblib.dump(
    best_model,
    MODELS_DIR / "best_tuned_model.pkl"
)

print("\nBest tuned model:", best_name)
print("Test Macro F1:", round(tuning_df.iloc[0]["Macro_F1"], 4))

print("\nSaved:")
print("- results/tuned_model_comparison.csv")
print("- models/best_tuned_model.pkl")

print("\nHYPERPARAMETER TUNING COMPLETED!")
