
import pandas as pd

train = pd.read_csv("dataset/dataset/train_data.txt", header=None)
test = pd.read_csv("dataset/dataset/test_data.txt", header=None)

print("TRAINING DATA - FIRST 5 ROWS")
print(train.iloc[:5, :5])

print("\nTESTING DATA - FIRST 5 ROWS")
print(test.iloc[:5, :5])

print("\nTRAINING COLUMN 27 VALUES")
print(train.iloc[:, 27].value_counts().head(20))

print("\nTRAINING COLUMN 28 VALUES")
print(train.iloc[:, 28].value_counts())

print("\nTESTING COLUMN 27 VALUES")
print(test.iloc[:, 27].value_counts())
