
import torch
from model import EdgeVisionCNN

# Select GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create model
model = EdgeVisionCNN().to(device)

# Create a sample batch of 8 images
sample_images = torch.randn(8, 3, 32, 32).to(device)

# Run model
outputs = model(sample_images)

print("Device:", device)
print("Input shape:", sample_images.shape)
print("Output shape:", outputs.shape)
print("Model parameters:", sum(p.numel() for p in model.parameters()))
