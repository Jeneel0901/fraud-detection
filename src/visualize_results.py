
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score
)

# File locations
DATA_DIR = Path("data/processed")
REPORT_DIR = Path("reports")
IMAGE_DIR = Path("images")

MODEL_PATH = REPORT_DIR / "fraud_detection_model.joblib"
THRESHOLD_PATH = REPORT_DIR / "selected_threshold.txt"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

print("GENERATING FRAUD DETECTION VISUALIZATIONS")
print("=" * 50)

# Load trained model and test data
model = joblib.load(MODEL_PATH)
test = pd.read_csv(DATA_DIR / "test.csv")

threshold = float(
    THRESHOLD_PATH.read_text(encoding="utf-8").strip()
)

X_test = test.drop(columns=["Class"])
y_test = test["Class"]

# Generate predictions
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

# -------------------------------------------------
# CHART 1: PRECISION-RECALL CURVE
# -------------------------------------------------

precision, recall, thresholds = precision_recall_curve(
    y_test, probabilities
)

pr_auc = average_precision_score(y_test, probabilities)

selected_precision = precision_score(
    y_test, predictions, zero_division=0
)

selected_recall = recall_score(
    y_test, predictions, zero_division=0
)

plt.figure(figsize=(9, 6))

plt.plot(
    recall,
    precision,
    label=f"PR-AUC = {pr_auc:.4f}"
)

plt.scatter(
    selected_recall,
    selected_precision,
    marker="o",
    s=90,
    label=f"Selected threshold = {threshold:.6f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Fraud Detection - Precision-Recall Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    IMAGE_DIR / "precision_recall_curve.png",
    dpi=160
)
plt.close()

print("Created: precision_recall_curve.png")

# -------------------------------------------------
# CHART 2: CONFUSION MATRIX
# -------------------------------------------------

matrix = confusion_matrix(y_test, predictions)

tn, fp, fn, tp = matrix.ravel()

fig, ax = plt.subplots(figsize=(7, 6))

image = ax.imshow(matrix)

ax.set_title("Fraud Detection - Confusion Matrix")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Normal", "Fraud"])
ax.set_yticklabels(["Normal", "Fraud"])

for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            str(matrix[i, j]),
            ha="center",
            va="center",
            fontsize=14
        )

fig.colorbar(image, ax=ax, label="Transaction Count")
plt.tight_layout()

plt.savefig(
    IMAGE_DIR / "confusion_matrix.png",
    dpi=160
)
plt.close()

print("Created: confusion_matrix.png")

# -------------------------------------------------
# CHART 3: FRAUD PROBABILITY DISTRIBUTION
# -------------------------------------------------

normal_scores = probabilities[y_test.to_numpy() == 0]
fraud_scores = probabilities[y_test.to_numpy() == 1]

plt.figure(figsize=(9, 6))

plt.hist(
    normal_scores,
    bins=50,
    alpha=0.65,
    density=True,
    label="Normal transactions"
)

plt.hist(
    fraud_scores,
    bins=50,
    alpha=0.65,
    density=True,
    label="Fraud transactions"
)

plt.axvline(
    threshold,
    linestyle="--",
    linewidth=2,
    label=f"Selected threshold = {threshold:.6f}"
)

plt.xlabel("Predicted Fraud Probability")
plt.ylabel("Density")
plt.title("Distribution of Predicted Fraud Probabilities")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    IMAGE_DIR / "fraud_probability_distribution.png",
    dpi=160
)
plt.close()

print("Created: fraud_probability_distribution.png")

# -------------------------------------------------
# COMPLETION
# -------------------------------------------------

print("\nVISUALIZATION SUMMARY")
print("-" * 35)
print(f"Test PR-AUC: {pr_auc:.4f}")
print(f"Precision: {selected_precision:.4f}")
print(f"Recall: {selected_recall:.4f}")
print(f"Threshold: {threshold:.6f}")

print("\nAll charts saved in the images folder.")
print("VISUALIZATION COMPLETED")
