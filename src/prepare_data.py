
import torch
from torchvision import datasets, transforms

# Convert images into PyTorch tensors
transform = transforms.ToTensor()

# Download and load training dataset
train_dataset = datasets.CIFAR10(
    root="data",
    train=True,
    download=True,
    transform=transform
)

# Download and load testing dataset
test_dataset = datasets.CIFAR10(
    root="data",
    train=False,
    download=True,
    transform=transform
)

# Dataset categories
classes = train_dataset.classes

print("\nDATASET INFORMATION")
print("-------------------")
print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))
print("Number of classes:", len(classes))
print("Classes:", classes)

# Inspect one image
image, label = train_dataset[0]

print("\nIMAGE INFORMATION")
print("-----------------")
print("Image shape:", image.shape)
print("Image label:", label)
print("Image category:", classes[label])
print("Image data type:", image.dtype)
print("GPU available:", torch.cuda.is_available())
