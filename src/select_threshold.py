
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

DATA_DIR = Path("data/processed")
MODEL_PATH = Path("reports/fraud_detection_model.joblib")
THRESHOLD_PATH = Path("reports/selected_threshold.txt")

FALSE_ALARM_COST = 10.0

print("REFINED FRAUD DETECTION THRESHOLD SELECTION")
print("=" * 50)

# 1. Load model and validation data
model = joblib.load(MODEL_PATH)
validation = pd.read_csv(DATA_DIR / "validation.csv")

X_val = validation.drop(columns=["Class"])
y_val = validation["Class"].to_numpy()
amounts = validation["Amount"].to_numpy()

# 2. Generate fraud probabilities
probabilities = model.predict_proba(X_val)[:, 1]

# 3. Test thresholds, including values close to 1.0
thresholds = np.unique(np.concatenate([
    np.linspace(0.001, 0.999, 999),
    np.linspace(0.999, 1.0, 1001)
]))

results = []

# 4. Calculate estimated cost at each threshold
for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    missed_fraud = (y_val == 1) & (predictions == 0)
    false_positives = (y_val == 0) & (predictions == 1)

    missed_fraud_amount = amounts[missed_fraud].sum()
    false_positive_count = int(false_positives.sum())

    total_cost = (
        missed_fraud_amount
        + FALSE_ALARM_COST * false_positive_count
    )

    results.append({
        "threshold": threshold,
        "missed_fraud_amount": missed_fraud_amount,
        "false_positives": false_positive_count,
        "total_cost": total_cost
    })

# 5. Find the minimum-cost threshold
results_df = pd.DataFrame(results)

best = results_df.loc[results_df["total_cost"].idxmin()]

# 6. Display results
print("\nBEST THRESHOLD")
print("-" * 35)
print(f"Threshold: {best['threshold']:.6f}")
print(f"Missed fraud amount: {best['missed_fraud_amount']:.2f}")
print(f"False positives: {int(best['false_positives'])}")
print(f"Estimated total cost: {best['total_cost']:.2f}")

print("\nTOP 10 THRESHOLDS")
print(
    results_df
    .sort_values("total_cost")
    .head(10)
    .to_string(index=False)
)

# 7. Check whether the optimum is at the upper boundary
if best["threshold"] >= 1.0:
    print("\nWARNING: Best threshold is at the upper boundary.")
    print("Review the cost assumptions before proceeding.")

elif best["threshold"] >= 0.999:
    print("\nNOTE: Best threshold is very close to 1.0.")

# 8. Save selected threshold
THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)

THRESHOLD_PATH.write_text(
    f"{best['threshold']:.8f}",
    encoding="utf-8"
)

print(f"\nThreshold saved to: {THRESHOLD_PATH}")
print("\nTHRESHOLD SELECTION COMPLETED")
