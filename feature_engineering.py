
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.base import clone

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

# ==========================================
# LOAD ORIGINAL DATA
# ==========================================

df = pd.read_csv(
    BASE_DIR / "dataset" / "water_potability.csv"
)

X = df.drop(columns=["Potability"])
y = df["Potability"]

# ==========================================
# CREATE FEATURE SETS
# ==========================================

# Original features
X_original = X.copy()

# Add missing value indicators BEFORE imputation
X_engineered = X.copy()

for column in ["ph", "Sulfate", "Trihalomethanes"]:
    X_engineered[f"{column}_missing"] = (
        X_engineered[column].isnull().astype(int)
    )

# Median imputation for generating derived features
imputer = SimpleImputer(strategy="median")

X_imputed = pd.DataFrame(
    imputer.fit_transform(X_engineered),
    columns=X_engineered.columns
)

# Squared features for original measurements
for column in X.columns:
    X_imputed[f"{column}_squared"] = (
        X_imputed[column] ** 2
    )

# Selected pairwise interactions
interactions = [
    ("ph", "Sulfate"),
    ("ph", "Hardness"),
    ("Sulfate", "Conductivity"),
    ("Chloramines", "Turbidity"),
    ("Hardness", "Solids")
]

for first, second in interactions:
    X_imputed[f"{first}_x_{second}"] = (
        X_imputed[first] * X_imputed[second]
    )

# ==========================================
# DEFINE EXPERIMENTS
# ==========================================

experiments = {
    "Original Features": X_original,
    "Engineered Features": X_imputed
}

models = {
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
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

results = []

# ==========================================
# MODEL EVALUATION
# ==========================================

for feature_name, X_features in experiments.items():

    for model_name, model in models.items():

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", clone(model))
        ])

        scores = cross_validate(
            pipeline,
            X_features,
            y,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "macro_f1": "f1_macro",
                "roc_auc": "roc_auc"
            },
            n_jobs=1
        )

        results.append({
            "Feature Set": feature_name,
            "Model": model_name,
            "CV Accuracy": scores["test_accuracy"].mean(),
            "CV Macro F1": scores["test_macro_f1"].mean(),
            "CV ROC-AUC": scores["test_roc_auc"].mean()
        })

        print(
            f"\n{feature_name} | {model_name}"
        )

        print(
            "CV Accuracy:",
            round(scores["test_accuracy"].mean(), 4)
        )

        print(
            "CV Macro F1:",
            round(scores["test_macro_f1"].mean(), 4)
        )

        print(
            "CV ROC-AUC:",
            round(scores["test_roc_auc"].mean(), 4)
        )

# ==========================================
# SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV Accuracy",
    ascending=False
)

results_df.to_csv(
    RESULTS_DIR / "feature_engineering_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("FEATURE ENGINEERING COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nSaved: feature_engineering_comparison.csv")
