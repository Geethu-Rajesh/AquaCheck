
import os
import gc
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    VotingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

from catboost import CatBoostClassifier


print("=" * 65)
print("FINAL WATER POTABILITY - WEIGHTED SOFT VOTING")
print("=" * 65)


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

print("\n1. Loading datasets...")

X_train = pd.read_csv("results/X_train_processed.csv")
X_test = pd.read_csv("results/X_test_processed.csv")

y_train = pd.read_csv("results/y_train.csv").squeeze()
y_test = pd.read_csv("results/y_test.csv").squeeze()

# Remove accidental index columns
X_train = X_train.loc[
    :, ~X_train.columns.astype(str).str.contains("^Unnamed")
]

X_test = X_test.loc[
    :, ~X_test.columns.astype(str).str.contains("^Unnamed")
]

if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing features do not match.")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Features:", X_train.shape[1])


# --------------------------------------------------
# 2. DEFINE BASE MODELS
# --------------------------------------------------

print("\n2. Defining base models...")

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

print("\n3. Building weighted ensemble...")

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

print("\n4. Training final ensemble...")

ensemble.fit(X_train, y_train)

print("Training completed!")


# --------------------------------------------------
# 5. GENERATE TEST PREDICTIONS
# --------------------------------------------------

print("\n5. Generating test predictions...")

probabilities = ensemble.predict_proba(X_test)[:, 1]

threshold = 0.50

predictions = (
    probabilities >= threshold
).astype(int)


# --------------------------------------------------
# 6. CALCULATE EVALUATION METRICS
# --------------------------------------------------

print("\n6. Calculating evaluation metrics...")

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

macro_f1 = f1_score(
    y_test, predictions, average="macro"
)

roc_auc = roc_auc_score(
    y_test, probabilities
)

balanced_acc = balanced_accuracy_score(
    y_test, predictions
)

ap_score = average_precision_score(
    y_test, probabilities
)


# --------------------------------------------------
# 7. DISPLAY FINAL RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL ENSEMBLE TEST RESULTS")
print("=" * 65)

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Macro F1": macro_f1,
    "ROC-AUC": roc_auc,
    "Balanced Accuracy": balanced_acc,
    "Average Precision": ap_score
}

for name, value in metrics.items():
    print(f"{name:22}: {value:.4f} ({value * 100:.2f}%)")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        target_names=["Not Potable", "Potable"],
        zero_division=0
    )
)

cm = confusion_matrix(y_test, predictions)

print("\nConfusion Matrix:")
print(cm)


# --------------------------------------------------
# 8. CREATE OUTPUT DIRECTORY
# --------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("results/ensemble", exist_ok=True)


# --------------------------------------------------
# 9. FIGURE 5 - CONFUSION MATRIX
# --------------------------------------------------

print("\n7. Generating confusion matrix...")

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Potable", "Potable"],
    yticklabels=["Not Potable", "Potable"],
    annot_kws={"size": 14}
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Final Ensemble")

plt.tight_layout()

plt.savefig(
    "results/ensemble/final_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Confusion matrix saved.")


# --------------------------------------------------
# 10. FIGURE 6 - ROC CURVE
# --------------------------------------------------

print("\n8. Generating ROC curve...")

fpr, tpr, _ = roc_curve(
    y_test,
    probabilities
)

plt.figure(figsize=(7, 6))

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"Weighted Soft Voting (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1,
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Final AquaCheck Ensemble")

plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/ensemble/final_ensemble_roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("ROC curve saved.")


# --------------------------------------------------
# 11. FIGURE 7 - PRECISION-RECALL CURVE
# --------------------------------------------------

print("\n9. Generating Precision-Recall curve...")

precision_values, recall_values, _ = precision_recall_curve(
    y_test,
    probabilities
)

plt.figure(figsize=(7, 6))

plt.plot(
    recall_values,
    precision_values,
    linewidth=2,
    label=f"Weighted Soft Voting (AP = {ap_score:.4f})"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Final AquaCheck Ensemble")

plt.legend(loc="best")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/ensemble/final_precision_recall_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Precision-Recall curve saved.")


# --------------------------------------------------
# 12. SAVE FINAL MODEL
# --------------------------------------------------

print("\n10. Saving final model...")

joblib.dump(
    ensemble,
    "models/final_water_potability_model.pkl"
)

print("Model saved successfully.")


# --------------------------------------------------
# 13. SAVE FINAL METRICS
# --------------------------------------------------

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
    "Average_Precision": ap_score,
    "Balanced_Accuracy": balanced_acc
}])

results.to_csv(
    "results/ensemble/final_test_results.csv",
    index=False
)

print("Metrics saved successfully.")


# --------------------------------------------------
# 14. COMPLETION SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL EVALUATION COMPLETED")
print("=" * 65)

print("\nGenerated research figures:")

print("1. results/ensemble/final_confusion_matrix.png")
print("2. results/ensemble/final_ensemble_roc_curve.png")
print("3. results/ensemble/final_precision_recall_curve.png")

print("\nSaved model:")
print("models/final_water_potability_model.pkl")

print("\nSaved metrics:")
print("results/ensemble/final_test_results.csv")

print("\nFinal Accuracy:", round(accuracy * 100, 2), "%")
print("Final ROC-AUC:", round(roc_auc, 4))

print("\nAll operations completed successfully!")
