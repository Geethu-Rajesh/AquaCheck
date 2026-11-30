
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

# Load tuned Random Forest
model = joblib.load(MODELS_DIR / "best_tuned_model.pkl")

# Load feature names
X_train = pd.read_csv(RESULTS_DIR / "X_train_processed.csv")

# Extract feature importance
importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("=" * 60)
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 60)

print(importance_df.to_string(index=False))

# Save CSV
importance_df.to_csv(
    RESULTS_DIR / "feature_importance.csv",
    index=False
)

# Plot
plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance - Tuned Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Water Quality Parameters")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "feature_importance.png",
    dpi=300
)

plt.show()

print("\nGenerated:")
print("- feature_importance.csv")
print("- feature_importance.png")
