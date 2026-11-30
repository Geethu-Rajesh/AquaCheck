
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    balanced_accuracy_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

# Load test data and tuned model
X_test = pd.read_csv(RESULTS_DIR / "X_test_processed.csv")
y_test = pd.read_csv(RESULTS_DIR / "y_test.csv").squeeze()

model = joblib.load(MODELS_DIR / "best_tuned_model.pkl")

# Predictions
y_pred = model.predict(X_test)

# Prediction scores
if hasattr(model, "predict_proba"):
    y_score = model.predict_proba(X_test)[:, 1]
else:
    y_score = model.decision_function(X_test)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
macro_f1 = f1_score(y_test, y_pred, average="macro")
roc_auc = roc_auc_score(y_test, y_score)
balanced_acc = balanced_accuracy_score(y_test, y_pred)

# Print results
print("=" * 65)
print("FINAL MODEL EVALUATION - RANDOM FOREST")
print("=" * 65)

print(f"\nAccuracy:           {accuracy:.4f}")
print(f"Precision (class 1): {precision:.4f}")
print(f"Recall (class 1):    {recall:.4f}")
print(f"F1 Score (class 1):  {f1:.4f}")
print(f"Macro F1 Score:      {macro_f1:.4f}")
print(f"Balanced Accuracy:   {balanced_acc:.4f}")
print(f"ROC-AUC Score:       {roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Save metrics
metrics_df = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision_Class_1",
        "Recall_Class_1",
        "F1_Score_Class_1",
        "Macro_F1",
        "Balanced_Accuracy",
        "ROC_AUC"
    ],
    "Score": [
        accuracy,
        precision,
        recall,
        f1,
        macro_f1,
        balanced_acc,
        roc_auc
    ]
})

metrics_df.to_csv(
    RESULTS_DIR / "final_evaluation_metrics.csv",
    index=False
)

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Potable", "Potable"],
    yticklabels=["Not Potable", "Potable"]
)

plt.title("Final Confusion Matrix - Random Forest")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "final_confusion_matrix.png",
    dpi=300
)
plt.close()

# 2. ROC Curve
fig, ax = plt.subplots(figsize=(7, 5))

RocCurveDisplay.from_predictions(
    y_test,
    y_score,
    ax=ax,
    name="Random Forest"
)

ax.set_title("ROC Curve - Random Forest")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "roc_curve.png", dpi=300)
plt.close()

# 3. Precision-Recall Curve
fig, ax = plt.subplots(figsize=(7, 5))

PrecisionRecallDisplay.from_predictions(
    y_test,
    y_score,
    ax=ax,
    name="Random Forest"
)

ax.set_title("Precision-Recall Curve - Random Forest")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "precision_recall_curve.png", dpi=300)
plt.close()

# 4. Class-wise recall analysis
report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

class_recall = pd.DataFrame({
    "Class": ["Not Potable (0)", "Potable (1)"],
    "Recall": [
        report["0"]["recall"],
        report["1"]["recall"]
    ]
})

print("\nClass-wise Recall:")
print(class_recall.to_string(index=False))

# Save class-wise recall
class_recall.to_csv(
    RESULTS_DIR / "class_wise_recall.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL EVALUATION COMPLETED!")
print("=" * 65)

print("\nGenerated files:")
print("- final_evaluation_metrics.csv")
print("- final_confusion_matrix.png")
print("- roc_curve.png")
print("- precision_recall_curve.png")
print("- class_wise_recall.csv")
