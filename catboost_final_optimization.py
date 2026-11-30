
import os
import gc
import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

print("=" * 65)
print("CATBOOST - FINAL HYPERPARAMETER EXPERIMENT")
print("=" * 65)

# 1. Load training data
print("\n1. Loading training data...")

X = pd.read_csv("results/X_train_processed.csv")
y = pd.read_csv("results/y_train.csv").squeeze()

X = X.loc[:, ~X.columns.astype(str).str.contains("^Unnamed")]
y = np.asarray(y).ravel()

print("Dataset:", X.shape)

# 2. Cross-validation setup
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# 3. Carefully selected configurations
configurations = [
    {
        "depth": 4,
        "learning_rate": 0.03,
        "iterations": 500,
        "l2_leaf_reg": 3,
        "auto_class_weights": None
    },
    {
        "depth": 5,
        "learning_rate": 0.03,
        "iterations": 500,
        "l2_leaf_reg": 5,
        "auto_class_weights": None
    },
    {
        "depth": 6,
        "learning_rate": 0.03,
        "iterations": 500,
        "l2_leaf_reg": 5,
        "auto_class_weights": None
    },
    {
        "depth": 5,
        "learning_rate": 0.05,
        "iterations": 500,
        "l2_leaf_reg": 5,
        "auto_class_weights": None
    },
    {
        "depth": 5,
        "learning_rate": 0.03,
        "iterations": 500,
        "l2_leaf_reg": 5,
        "auto_class_weights": "Balanced"
    }
]

results = []

# 4. Evaluate configurations
print("\n2. Running 3-fold cross-validation...")

for index, config in enumerate(configurations, start=1):

    print("\n" + "-" * 55)
    print(f"Configuration {index}/{len(configurations)}")
    print(config)

    model = CatBoostClassifier(
        **config,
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

    result = {
        **config,
        "CV_Accuracy": scores["test_accuracy"].mean(),
        "CV_Macro_F1": scores["test_macro_f1"].mean(),
        "CV_ROC_AUC": scores["test_roc_auc"].mean()
    }

    results.append(result)

    print(f"CV Accuracy: {result['CV_Accuracy']:.4f}")
    print(f"CV Macro F1: {result['CV_Macro_F1']:.4f}")
    print(f"CV ROC-AUC:  {result['CV_ROC_AUC']:.4f}")

    del model
    gc.collect()

# 5. Compare results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV_Macro_F1",
    ascending=False
)

print("\n" + "=" * 65)
print("CATBOOST CONFIGURATION COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

# 6. Save comparison
os.makedirs("results/ensemble", exist_ok=True)

results_df.to_csv(
    "results/ensemble/catboost_optimization_results.csv",
    index=False
)

# 7. Save best configuration
best = results_df.iloc[0]

print("\n" + "=" * 65)
print("BEST CONFIGURATION")
print("=" * 65)

print(best.to_string())

best_params = {
    "depth": int(best["depth"]),
    "learning_rate": float(best["learning_rate"]),
    "iterations": int(best["iterations"]),
    "l2_leaf_reg": float(best["l2_leaf_reg"]),
    "auto_class_weights": best["auto_class_weights"]
}

best_model = CatBoostClassifier(
    **best_params,
    loss_function="Logloss",
    random_seed=42,
    verbose=False,
    thread_count=1,
    allow_writing_files=False
)

print("\nTraining best configuration on full training data...")

best_model.fit(X, y)

joblib.dump(
    best_model,
    "models/catboost_optimized_candidate.pkl"
)

print("Saved: models/catboost_optimized_candidate.pkl")
print("Comparison saved: results/ensemble/catboost_optimization_results.csv")

del best_model
gc.collect()

print("\nEXPERIMENT COMPLETED")
