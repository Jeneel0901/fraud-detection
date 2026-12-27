
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

DATA_DIR = Path("data/processed")
MODEL_PATH = Path("reports/fraud_detection_model.joblib")
THRESHOLD_PATH = Path("reports/selected_threshold.txt")

print("FINAL FRAUD DETECTION MODEL EVALUATION")
print("=" * 50)

# Load model, threshold and test dataset
model = joblib.load(MODEL_PATH)

threshold = float(
    THRESHOLD_PATH.read_text(encoding="utf-8").strip()
)

test = pd.read_csv(DATA_DIR / "test.csv")

X_test = test.drop(columns=["Class"])
y_test = test["Class"]

# Predict fraud probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Apply selected threshold
predictions = (probabilities >= threshold).astype(int)

# Calculate evaluation metrics
precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

pr_auc = average_precision_score(
    y_test, probabilities
)

roc_auc = roc_auc_score(
    y_test, probabilities
)

matrix = confusion_matrix(y_test, predictions)

# Display results
print(f"\nSelected threshold: {threshold:.8f}")

print("\nTEST PERFORMANCE")
print("-" * 35)
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"PR-AUC:    {pr_auc:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nCONFUSION MATRIX")
print("Rows = Actual, Columns = Predicted")
print(matrix)

tn, fp, fn, tp = matrix.ravel()

print("\nDETECTION SUMMARY")
print("-" * 35)
print(f"True negatives:  {tn}")
print(f"False positives: {fp}")
print(f"False negatives: {fn}")
print(f"True positives:  {tp}")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    target_names=["Normal", "Fraud"],
    zero_division=0
))

# Save evaluation report
report_path = Path("reports/final_evaluation.txt")

report_path.write_text(
    f"Selected threshold: {threshold:.8f}\n"
    f"Precision: {precision:.4f}\n"
    f"Recall: {recall:.4f}\n"
    f"F1-score: {f1:.4f}\n"
    f"PR-AUC: {pr_auc:.4f}\n"
    f"ROC-AUC: {roc_auc:.4f}\n\n"
    f"Confusion matrix:\n{matrix}\n",
    encoding="utf-8"
)

print("\nEvaluation saved to reports/final_evaluation.txt")
print("\nFINAL EVALUATION COMPLETED")
