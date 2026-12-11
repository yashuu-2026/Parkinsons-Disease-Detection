
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from transformer_model import ParkinsonTransformer

# Temporary sample data (not real patient data)
X = torch.randn(20, 100, 14)
y = torch.tensor([0, 1] * 10)

dataset = TensorDataset(X, y)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

model = ParkinsonTransformer()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Test one training epoch
model.train()

for features, labels in loader:
    optimizer.zero_grad()
    outputs = model(features)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

print("Training pipeline test successful!")
print("Last batch loss:", round(loss.item(), 4))

# Test prediction
model.eval()

with torch.no_grad():
    predictions = model(X).argmax(dim=1)

print("Prediction shape:", predictions.shape)
print("Pipeline test completed!")
