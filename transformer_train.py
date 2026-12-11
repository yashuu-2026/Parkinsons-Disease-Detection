
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from transformer_model import ParkinsonTransformer

# 1. Load processed audio features
X = np.load("X.npy")
y = np.load("y.npy")
groups = np.load("groups.npy")

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)

# X shape: (samples, sequence_length, 14)
# y: 0 = Healthy, 1 = Parkinson's
# groups: participant IDs

# 2. Split data by participant
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

# 3. Normalize using training data only
scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train.reshape(-1, X_train.shape[-1])
).reshape(X_train.shape)

X_test = scaler.transform(
    X_test.reshape(-1, X_test.shape[-1])
).reshape(X_test.shape)

# 4. Convert data into PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(
    train_dataset, batch_size=16, shuffle=True
)

# 5. Initialize Transformer
model = ParkinsonTransformer()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

# 6. Train the model
epochs = 20

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for features, labels in train_loader:
        optimizer.zero_grad()

        outputs = model(features)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {total_loss / len(train_loader):.4f}"
    )

# 7. Evaluate the model
model.eval()

with torch.no_grad():
    predictions = model(X_test).argmax(dim=1)

print("\nAccuracy:", accuracy_score(
    y_test.numpy(), predictions.numpy()
))

print("\nClassification Report:")
print(classification_report(
    y_test.numpy(), predictions.numpy()
))

# 8. Save the trained model
torch.save(model.state_dict(), "models/transformer_model.pth")

print("Model saved successfully!")
