

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS AND DATA LOADING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "water_potability.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

print("=" * 60)
print("WATER POTABILITY DATASET - INITIAL INSPECTION")
print("=" * 60)


# ==========================================
# 2. BASIC DATASET INFORMATION
# ==========================================

print("\nDataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())


# ==========================================
# 3. MISSING VALUE ANALYSIS
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

print("\nMissing Value Percentages:")
print((df.isnull().mean() * 100).round(2))


# ==========================================
# 4. TARGET DISTRIBUTION
# ==========================================

print("\nPotability Distribution:")
print(df["Potability"].value_counts())

print("\nPotability Percentage:")
print(df["Potability"].value_counts(normalize=True) * 100)


# ==========================================
# 5. TARGET DISTRIBUTION VISUALIZATION
# ==========================================

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Potability")

plt.title("Water Potability Distribution")
plt.xlabel("Potability (0 = Not Potable, 1 = Potable)")
plt.ylabel("Number of Samples")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "target_distribution.png", dpi=300)
plt.show()


# ==========================================
# 6. FEATURE DISTRIBUTIONS
# ==========================================

df.drop(columns=["Potability"]).hist(
    figsize=(16, 12),
    bins=30,
    edgecolor="black"
)

plt.suptitle(
    "Distribution of Water Quality Features",
    fontsize=16
)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "feature_distributions.png", dpi=300)
plt.show()


# ==========================================
# 7. CORRELATION HEATMAP
# ==========================================

plt.figure(figsize=(12, 9))

correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "correlation_heatmap.png", dpi=300)
plt.show()


# ==========================================
# 8. OUTLIER INSPECTION USING BOXPLOTS
# ==========================================

features = df.drop(columns=["Potability"])

fig, axes = plt.subplots(3, 3, figsize=(15, 10))

for column, ax in zip(features.columns, axes.flatten()):
    sns.boxplot(y=df[column], ax=ax)
    ax.set_title(column)

plt.suptitle(
    "Outlier Inspection Across Features",
    fontsize=16
)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "feature_boxplots.png", dpi=300)
plt.show()


# ==========================================
# 9. SAVE CORRELATION MATRIX
# ==========================================

correlation.to_csv(
    RESULTS_DIR / "correlation_matrix.csv"
)


# ==========================================
# 10. COMPLETION MESSAGE
# ==========================================

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nGenerated Files:")
print("- target_distribution.png")
print("- feature_distributions.png")
print("- correlation_heatmap.png")
print("- feature_boxplots.png")
print("- correlation_matrix.csv")
