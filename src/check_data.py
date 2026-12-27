
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/creditcard.csv")

print("LOADING FRAUD DETECTION DATASET")
print("=" * 40)

df = pd.read_csv(DATA_PATH)

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nFIRST FIVE ROWS")
print(df.head())

print("\nMISSING VALUES")
print(df.isnull().sum().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

print("\nTARGET DISTRIBUTION")
print(df["Class"].value_counts())

print("\nTARGET PERCENTAGES")
print(df["Class"].value_counts(normalize=True) * 100)

print("\nTRANSACTION AMOUNT SUMMARY")
print(df["Amount"].describe())

print("\nDATASET INSPECTION COMPLETED")
