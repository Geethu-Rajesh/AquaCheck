
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.feature_selection import mutual_info_classif

# =====================================
# PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

# Use existing training data only
X_train = pd.read_csv(
    RESULTS_DIR / "X_train_processed.csv"
)

y_train = pd.read_csv(
    RESULTS_DIR / "y_train.csv"
).squeeze()

X_train = X_train.loc[
    :, ~X_train.columns.str.contains("^Unnamed")
]

# =====================================
# MUTUAL INFORMATION
# =====================================

print("=" * 60)
print("MUTUAL INFORMATION FEATURE ANALYSIS")
print("=" * 60)

mi_scores = mutual_info_classif(
    X_train,
    y_train,
    random_state=42,
    n_neighbors=5
)

mi_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Mutual Information": mi_scores
})

mi_df = mi_df.sort_values(
    by="Mutual Information",
    ascending=False
)

print("\nFeature relevance ranking:\n")
print(mi_df.to_string(index=False))

mi_df.to_csv(
    RESULTS_DIR / "mutual_information_scores.csv",
    index=False
)

print("\nSaved: results/mutual_information_scores.csv")

# =====================================
# SUMMARY
# =====================================

print("\nTop 3 features:")

for _, row in mi_df.head(3).iterrows():
    print(
        f"{row['Feature']}: "
        f"{row['Mutual Information']:.5f}"
    )

print("\nAnalysis completed!")
