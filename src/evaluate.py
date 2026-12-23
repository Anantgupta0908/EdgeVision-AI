
import time
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import EdgeVisionCNN

# 1. Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Evaluation device:", device)

# 2. Load test dataset with the same normalization used during training
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

test_dataset = datasets.CIFAR10(
    root="data",
    train=False,
    download=False,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

classes = test_dataset.classes

# 3. Load trained model
model = EdgeVisionCNN().to(device)
model.load_state_dict(
    torch.load("models/cifar10_cnn_augmented.pth", map_location=device, weights_only=True)
)
model.eval()

# 4. Evaluate overall and per-class accuracy
correct = 0
total = 0
class_correct = [0] * 10
class_total = [0] * 10
confusion = torch.zeros(10, 10, dtype=torch.int64)

with torch.inference_mode():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        total += labels.size(0)
        correct += (predictions == labels).sum().item()

        for label, prediction in zip(labels, predictions):
            actual = label.item()
            predicted = prediction.item()

            class_total[actual] += 1
            if actual == predicted:
                class_correct[actual] += 1

            confusion[actual, predicted] += 1

print("\nOVERALL TEST ACCURACY")
print("---------------------")
print(f"Accuracy: {100 * correct / total:.2f}%")
print(f"Correct predictions: {correct}/{total}")

print("\nPER-CLASS ACCURACY")
print("------------------")
for i in range(10):
    accuracy = 100 * class_correct[i] / class_total[i]
    print(f"{classes[i]:12s}: {accuracy:.2f}%")

print("\nCONFUSION MATRIX")
print("(Rows = actual class, columns = predicted class)")
print("Class       " + " ".join(f"{i:4d}" for i in range(10)))

for i, row in enumerate(confusion):
    print(f"{classes[i]:12s}" + " ".join(f"{value.item():4d}" for value in row))

# 5. Measure single-image inference latency on GPU and CPU
sample_image = test_dataset[0][0].unsqueeze(0)

def measure_latency(model, image, target_device):
    model = model.to(target_device)
    image = image.to(target_device)
    model.eval()

    with torch.inference_mode():
        # Warm-up
        for _ in range(20):
            model(image)

        if target_device.type == "cuda":
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()
            for _ in range(100):
                model(image)
            end.record()
            torch.cuda.synchronize()

            return start.elapsed_time(end) / 100

        start_time = time.perf_counter()
        for _ in range(100):
            model(image)
        end_time = time.perf_counter()

        return (end_time - start_time) * 1000 / 100

print("\nSINGLE-IMAGE INFERENCE LATENCY")
print("-----------------------------")

gpu_model = EdgeVisionCNN()
gpu_model.load_state_dict(
    torch.load("models/cifar10_cnn_augmented.pth", map_location="cpu", weights_only=True)
)

gpu_latency = measure_latency(gpu_model, sample_image, device)
print(f"{device.type.upper()} latency: {gpu_latency:.3f} ms")

cpu_model = EdgeVisionCNN()
cpu_model.load_state_dict(
    torch.load("models/cifar10_cnn_augmented.pth", map_location="cpu", weights_only=True)
)

cpu_latency = measure_latency(cpu_model, sample_image, torch.device("cpu"))
print(f"CPU latency: {cpu_latency:.3f} ms")
# 6. Measure model size
import os

model_path = "models/cifar10_cnn_augmented.pth"
model_size = os.path.getsize(model_path) / (1024 * 1024)

print("\nMODEL INFORMATION")
print("-----------------")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Model size: {model_size:.2f} MB")
print("\nEvaluation completed.")
