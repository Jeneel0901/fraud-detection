
import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/creditcard.csv")
OUTPUT_PATH = Path("data/processed/creditcard_clean.csv")

print("FRAUD DATA PREPARATION")
print("=" * 40)

# Load original dataset
df = pd.read_csv(RAW_PATH)

print(f"Original rows: {len(df)}")

# Remove exact duplicate rows
df = df.drop_duplicates().copy()

print(f"Rows after removing duplicates: {len(df)}")
print(f"Duplicates remaining: {df.duplicated().sum()}")

# Validate the dataset
assert df.isnull().sum().sum() == 0, "Missing values found!"
assert set(df["Class"].unique()).issubset({0, 1}), "Unexpected target values!"
assert (df["Amount"] >= 0).all(), "Negative transaction amounts found!"

# Check fraud distribution
print("\nCLEANED TARGET DISTRIBUTION")
print(df["Class"].value_counts())

print("\nCLEANED TARGET PERCENTAGES")
print((df["Class"].value_counts(normalize=True) * 100).round(4))

# Save cleaned dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("\nCLEANED DATASET SHAPE")
print(df.shape)

print(f"\nSaved to: {OUTPUT_PATH}")
print("\nDATA PREPARATION COMPLETED")
