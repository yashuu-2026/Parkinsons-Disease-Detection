
import pandas as pd

train = pd.read_csv(
    "dataset/dataset/train_data.txt",
    header=None
)

test = pd.read_csv(
    "dataset/dataset/test_data.txt",
    header=None
)

print("\n--- TRAINING LABEL DISTRIBUTION ---")
print(train[28].value_counts())

print("\n--- COLUMN 27 DISTRIBUTION ---")
print(train[27].value_counts().sort_index())

print("\n--- LABELS BY PARTICIPANT ---")
print(
    train.groupby(0)[28]
    .nunique()
    .value_counts()
)

print("\n--- TESTING LAST COLUMN ---")
print(test[27].value_counts())

print("\n--- COLUMN 27 AND LABEL RELATIONSHIP ---")
print(pd.crosstab(train[27], train[28]))

print("\n--- TRAINING DATA SAMPLE ---")
print(train.iloc[:, 25:29].head(15))

