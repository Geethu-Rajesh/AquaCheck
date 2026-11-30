
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "water_potability.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

print("=" * 65)
print("WATER POTABILITY - DATA QUALITY ANALYSIS")
print("=" * 65)

# ==========================================
# 1. DUPLICATE ANALYSIS
# ==========================================

print("\n1. DUPLICATE ANALYSIS")

duplicates = df.duplicated().sum()

print("Total duplicate rows:", duplicates)
print("Duplicate percentage:", round(duplicates / len(df) * 100, 2), "%")

# ==========================================
# 2. MISSING VALUE ANALYSIS
# ==========================================

print("\n2. MISSING VALUE ANALYSIS")

missing = pd.DataFrame({
    "Missing Count": df.isnull().sum(),
    "Missing Percentage": df.isnull().mean() * 100
})

print(missing.round(2))

# ==========================================
# 3. OUTLIER ANALYSIS USING IQR
# ==========================================

print("\n3. OUTLIER ANALYSIS")

features = df.drop(columns=["Potability"])

outlier_results = []

for column in features.columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = (
        (df[column] < lower) |
        (df[column] > upper)
    ).sum()

    percentage = outliers / len(df) * 100

    outlier_results.append({
        "Feature": column,
        "Lower Bound": lower,
        "Upper Bound": upper,
        "Outlier Count": outliers,
        "Outlier Percentage": percentage
    })

outlier_df = pd.DataFrame(outlier_results)

print(outlier_df.round(3).to_string(index=False))

outlier_df.to_csv(
    RESULTS_DIR / "outlier_analysis.csv",
    index=False
)

# ==========================================
# 4. FEATURE CORRELATION WITH TARGET
# ==========================================

print("\n4. FEATURE CORRELATION WITH POTABILITY")

correlations = (
    df.corr(numeric_only=True)["Potability"]
    .drop("Potability")
    .sort_values(key=abs, ascending=False)
)

print(correlations.round(4))

correlations.to_csv(
    RESULTS_DIR / "target_correlations.csv"
)

# ==========================================
# 5. TARGET DISTRIBUTION
# ==========================================

print("\n5. TARGET DISTRIBUTION")

print(df["Potability"].value_counts())

print(
    (df["Potability"].value_counts(normalize=True) * 100)
    .round(2)
)

# ==========================================
# 6. FEATURE DISTRIBUTIONS BY TARGET
# ==========================================

fig, axes = plt.subplots(3, 3, figsize=(16, 13))

for ax, column in zip(axes.flatten(), features.columns):

    sns.histplot(
        data=df,
        x=column,
        hue="Potability",
        kde=True,
        stat="density",
        common_norm=False,
        ax=ax
    )

    ax.set_title(f"{column} Distribution")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "feature_target_distributions.png",
    dpi=300
)

plt.close()

# ==========================================
# 7. BOXPLOTS BY TARGET
# ==========================================

fig, axes = plt.subplots(3, 3, figsize=(16, 13))

for ax, column in zip(axes.flatten(), features.columns):

    sns.boxplot(
        data=df,
        x="Potability",
        y=column,
        ax=ax
    )

    ax.set_title(f"{column} vs Potability")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "feature_target_boxplots.png",
    dpi=300
)

plt.close()

# ==========================================
# 8. CORRELATION HEATMAP
# ==========================================

plt.figure(figsize=(12, 9))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0
)

plt.title("Water Quality Feature Correlation")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "data_quality_correlation.png",
    dpi=300
)

plt.close()

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("DATA QUALITY ANALYSIS COMPLETED")
print("=" * 65)

print("\nGenerated files:")
print("- outlier_analysis.csv")
print("- target_correlations.csv")
print("- feature_target_distributions.png")
print("- feature_target_boxplots.png")
print("- data_quality_correlation.png")
