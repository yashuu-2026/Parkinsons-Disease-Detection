
import pandas as pd
import os

train_path = "dataset/dataset/train_data.txt"
test_path = "dataset/dataset/test_data.txt"

# Check whether files exist
print("Training file exists:", os.path.exists(train_path))
print("Testing file exists:", os.path.exists(test_path))

# Load datasets
train_data = pd.read_csv(train_path, header=None)
test_data = pd.read_csv(test_path, header=None)

print("\nTRAINING DATA")
print("Shape:", train_data.shape)
print(train_data.head())

print("\nTESTING DATA")
print("Shape:", test_data.shape)
print(test_data.head())

print("\nMissing values:")
print(train_data.isnull().sum())
