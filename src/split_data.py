
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

INPUT_PATH = Path("data/processed/creditcard_clean.csv")
OUTPUT_DIR = Path("data/processed")

print("CREATING TRAIN / VALIDATION / TEST SPLITS")
print("=" * 45)

df = pd.read_csv(INPUT_PATH)

# Separate features and target
X = df.drop(columns=["Class"])
y = df["Class"]

# First split: 60% training, 40% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

# Second split: divide temporary data equally
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Save each split
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train = X_train.copy()
train["Class"] = y_train

validation = X_val.copy()
validation["Class"] = y_val

test = X_test.copy()
test["Class"] = y_test

train.to_csv(OUTPUT_DIR / "train.csv", index=False)
validation.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test.to_csv(OUTPUT_DIR / "test.csv", index=False)

# Report split sizes and fraud counts
for name, dataset in [
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:
    print(f"\n{name}")
    print("Rows:", len(dataset))
    print("Fraud cases:", int(dataset["Class"].sum()))
    print("Fraud percentage:", round(dataset["Class"].mean() * 100, 4), "%")

print("\nSPLIT COMPLETED")
