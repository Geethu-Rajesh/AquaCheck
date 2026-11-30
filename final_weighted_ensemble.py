
import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

from catboost import CatBoostClassifier

print("=" * 65)
print("FINAL WATER POTABILITY - WEIGHTED SOFT VOTING")
print("=" * 65)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

X_train = pd.read_csv("results/X_train_processed.csv")
X_test = pd.read_csv("results/X_test_processed.csv")

y_train = pd.read_csv("results/y_train.csv").squeeze()
y_test = pd.read_csv("results/y_test.csv").squeeze()

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Features:", X_train.shape[1])

# --------------------------------------------------
# 2. DEFINE BASE MODELS
# --------------------------------------------------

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
    random_seed=42,
    verbose=False,
    thread_count=1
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

# --------------------------------------------------
# 3. BUILD WEIGHTED SOFT VOTING ENSEMBLE
# --------------------------------------------------

ensemble = VotingClassifier(
    estimators=[
        ("random_forest", rf),
        ("catboost", cat),
        ("extra_trees", et)
    ],
    voting="soft",
    weights=[1, 1, 2],
    n_jobs=1
)

# --------------------------------------------------
# 4. TRAIN FINAL MODEL
# --------------------------------------------------

print("\nTraining final ensemble...")
ensemble.fit(X_train, y_train)

print("Training completed!")

# --------------------------------------------------
# 5. TEST EVALUATION
# --------------------------------------------------

print("\nEvaluating on held-out test set...")

probabilities = ensemble.predict_proba(X_test)[:, 1]

# Threshold selected using validation experiments
threshold = 0.50
predictions = (probabilities >= threshold).astype(int)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
macro_f1 = f1_score(y_test, predictions, average="macro")
roc_auc = roc_auc_score(y_test, probabilities)
balanced_acc = balanced_accuracy_score(y_test, predictions)

# --------------------------------------------------
# 6. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL TEST RESULTS")
print("=" * 65)

print(f"Accuracy:           {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision:          {precision:.4f}")
print(f"Recall:             {recall:.4f}")
print(f"F1 Score:           {f1:.4f}")
print(f"Macro F1:           {macro_f1:.4f}")
print(f"ROC-AUC:            {roc_auc:.4f}")
print(f"Balanced Accuracy:  {balanced_acc:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Not Potable", "Potable"],
    zero_division=0
))

# --------------------------------------------------
# 7. SAVE MODEL AND RESULTS
# --------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("results/ensemble", exist_ok=True)

joblib.dump(ensemble, "models/final_water_potability_model.pkl")

results = pd.DataFrame([{
    "Model": "Weighted Soft Voting",
    "Weights": "[1, 1, 2]",
    "Threshold": threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "Macro_F1": macro_f1,
    "ROC_AUC": roc_auc,
    "Balanced_Accuracy": balanced_acc
}])

results.to_csv(
    "results/ensemble/final_test_results.csv",
    index=False
)

print("\nModel saved: models/final_water_potability_model.pkl")
print("Metrics saved: results/ensemble/final_test_results.csv")

print("\nFINAL EVALUATION COMPLETED!")
