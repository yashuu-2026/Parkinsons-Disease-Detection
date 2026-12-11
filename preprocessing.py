
import pandas as pd

# Load datasets
train = pd.read_csv("dataset/train_data.txt", header=None)
test = pd.read_csv("dataset/test_data.txt", header=None)

# Separate input features
X_train = train.iloc[:, 1:27]
X_test = test.iloc[:, 1:27]

# Separate target labels
y_train = train.iloc[:, 28]
y_test = test.iloc[:, 27]

# Display dataset information
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining labels:")
print(y_train.value_counts())

print("\nTesting labels:")
print(y_test.value_counts())

print("\nDataset preparation completed!")
