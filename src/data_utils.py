"""Shared CIFAR-10 loading. Whole dataset is kept in memory as uint8 tensors."""

import torch
import torch.nn.functional as F
from torchvision import datasets

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
VAL_SIZE = 5000


def _load(train, root):
    ds = datasets.CIFAR10(root=root, train=train, download=True)
    images = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
    return images, torch.tensor(ds.targets)


def load_splits(root="data", seed=42):
    """45,000 train / 5,000 validation / 10,000 test, all uint8 NCHW."""
    images, labels = _load(True, root)
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed))
    val, train = order[:VAL_SIZE], order[VAL_SIZE:]
    return ((images[train], labels[train]),
            (images[val], labels[val]),
            _load(False, root))


def normalize(images):
    x = images.float() / 255.0
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def augment(images):
    """Random 32 x 32 crop after 4 px padding, plus random horizontal flip."""
    n = images.size(0)
    device = images.device
    padded = F.pad(images, (4, 4, 4, 4))
    top = torch.randint(0, 9, (n, 1, 1), device=device)
    left = torch.randint(0, 9, (n, 1, 1), device=device)
    span = torch.arange(32, device=device)
    rows = top + span.view(1, 32, 1)
    cols = left + span.view(1, 1, 32)
    flip = torch.rand(n, 1, 1, device=device) < 0.5
    cols = torch.where(flip, cols.flip(2), cols)
    batch = torch.arange(n, device=device).view(n, 1, 1)
    return padded.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2)


@torch.inference_mode()
def predict(model, images, batch_size=500):
    device = next(model.parameters()).device
    model.eval()
    return torch.cat([model(normalize(b.to(device))).cpu()
                      for b in images.split(batch_size)])


def accuracy(logits, labels):
    return 100.0 * (logits.argmax(1) == labels).float().mean().item()
