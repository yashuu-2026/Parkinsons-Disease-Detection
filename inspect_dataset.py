
import pandas as pd

train_path = "dataset/dataset/train_data.txt"
test_path = "dataset/dataset/test_data.txt"

train = pd.read_csv(train_path, header=None)
test = pd.read_csv(test_path, header=None)

print("\n========== TRAINING DATA ==========")
print("Shape:", train.shape)

print("\nColumn details:")
for col in train.columns:
    print(
        f"Column {col}: "
        f"Unique values = {train[col].nunique()}, "
        f"Minimum = {train[col].min()}, "
        f"Maximum = {train[col].max()}"
    )

print("\nFirst row:")
print(train.iloc[0].to_string())

print("\n========== TESTING DATA ==========")
print("Shape:", test.shape)

print("\nColumn details:")
for col in test.columns:
    print(
        f"Column {col}: "
        f"Unique values = {test[col].nunique()}, "
        f"Minimum = {test[col].min()}, "
        f"Maximum = {test[col].max()}"
    )

print("\nFirst row:")
print(test.iloc[0].to_string())

print("\n========== COLUMN COMPARISON ==========")
print("Training columns:", len(train.columns))
print("Testing columns:", len(test.columns))

print("\nConstant training columns:")
print(train.columns[train.nunique() == 1].tolist())

print("\nConstant testing columns:")
print(test.columns[test.nunique() == 1].tolist())


print("\n========== TARGET INVESTIGATION ==========")

print("\nTraining column 28 distribution:")
print(train[28].value_counts(dropna=False))

print("\nTraining column 27 distribution:")
print(train[27].value_counts(dropna=False).sort_index())

print("\nTesting column 27 distribution:")
print(test[27].value_counts(dropna=False))

print("\nTraining last 5 columns:")
print(train.iloc[:, -5:].head(10).to_string(index=False))

print("\nTesting last 5 columns:")
print(test.iloc[:, -5:].head(10).to_string(index=False))

print("\nTraining data types:")
print(train.dtypes)

