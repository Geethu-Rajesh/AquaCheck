
import joblib
import gc
import os

MODEL_FILES = [
    "models/best_model.pkl",
    "models/best_tuned_model.pkl",
    "models/catboost_model.pkl",
    "models/optimized_extra_trees.pkl",
    "models/xgboost_model.pkl",
    "models/preprocessor.pkl"
]

print("=" * 65)
print("SAVED POTABILITY MODEL INSPECTION")
print("=" * 65)

for path in MODEL_FILES:

    print("\n" + "-" * 65)
    print("FILE:", path)

    if not os.path.exists(path):
        print("File not found!")
        continue

    try:
        obj = joblib.load(path)

        print("Object type:", type(obj).__name__)

        # Check pipeline structure
        if hasattr(obj, "steps"):
            print("\nPipeline steps:")

            for name, step in obj.steps:
                print(" ", name, ":", type(step).__name__)

        # Check model feature information
        if hasattr(obj, "n_features_in_"):
            print("Number of input features:", obj.n_features_in_)

        if hasattr(obj, "feature_names_in_"):
            print("Feature names:")
            print(list(obj.feature_names_in_))

        if hasattr(obj, "classes_"):
            print("Classes:", obj.classes_)

        # Print selected model parameters
        if hasattr(obj, "get_params"):
            params = obj.get_params(deep=False)

            selected = {
                key: value
                for key, value in params.items()
                if key in [
                    "n_estimators",
                    "max_depth",
                    "learning_rate",
                    "class_weight",
                    "C",
                    "kernel",
                    "random_state"
                ]
            }

            if selected:
                print("Important parameters:", selected)

        del obj
        gc.collect()

    except Exception as e:
        print("Inspection error:", repr(e))

print("\n" + "=" * 65)
print("INSPECTION COMPLETED")
print("=" * 65)
