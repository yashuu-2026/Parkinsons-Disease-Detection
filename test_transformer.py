import torch
from transformer_model import ParkinsonTransformer

model = ParkinsonTransformer()

# Create sample input
dummy_input = torch.randn(2, 100, 14)

# Test the model
output = model(dummy_input)

print("Input shape:", dummy_input.shape)
print("Output shape:", output.shape)
print("Transformer model test successful!")