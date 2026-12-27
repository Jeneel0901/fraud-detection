
import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    classification_report
)

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("reports")

print("TRAINING FRAUD DETECTION MODEL")
print("=" * 45)

# Load training and validation data
train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")

X_train = train.drop(columns=["Class"])
y_train = train["Class"]

X_val = validation.drop(columns=["Class"])
y_val = validation["Class"]

# Build model pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        solver="liblinear",
        random_state=42
    ))
])

# Train model
print("\nTraining model...")
model.fit(X_train, y_train)

# Evaluate ranking performance on validation data
val_probabilities = model.predict_proba(X_val)[:, 1]

pr_auc = average_precision_score(y_val, val_probabilities)
roc_auc = roc_auc_score(y_val, val_probabilities)

print("\nVALIDATION RESULTS")
print("-" * 30)
print(f"PR-AUC: {pr_auc:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")

# Save model
MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_DIR / "fraud_detection_model.joblib")

print("\nModel saved to reports/fraud_detection_model.joblib")
print("\nTRAINING COMPLETED")
