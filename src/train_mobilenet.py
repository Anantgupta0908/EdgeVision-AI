"""Stage 4: train MobileNetV3-Small on CIFAR-10.

    python src/train_mobilenet.py --epochs 40

The test set is used once, after training. Progress is judged on a separate
validation split of 5,000 training images.
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn

from data_utils import accuracy, augment, load_splits, normalize, predict
from mobilenet_model import build_mobilenet_v3_small


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="models/mobilenet_v3_small.pth")
    parser.add_argument("--resume", action="store_true", help="continue a stopped run")
    parser.add_argument("--max-steps", type=int, default=0, help="stop early (smoke test)")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training device:", device, flush=True)

    (x, y), (vx, vy), (tx, ty) = load_splits(args.data)
    model = build_mobilenet_v3_small().to(device)

    steps = len(x) // args.batch_size
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * steps, pct_start=0.2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    history = []
    done = 0
    first = 1
    checkpoint = args.out + ".resume"
    if args.resume and os.path.exists(checkpoint):
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history = saved["history"]
        first = len(history) + 1
        print("Resuming at epoch", first, flush=True)

    for epoch in range(first, args.epochs + 1):
        model.train()
        started = time.time()
        order = torch.randperm(len(x))
        loss_sum = correct = seen = 0
        for i in range(steps):
            idx = order[i * args.batch_size:(i + 1) * args.batch_size]
            images = normalize(augment(x[idx].to(device)))
            labels = y[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(idx)
            correct += (outputs.argmax(1) == labels).sum().item()
            seen += len(idx)
            done += 1
            if args.max_steps and done >= args.max_steps:
                print(f"{done} steps in {time.time() - started:.1f}s")
                return

        val = accuracy(predict(model, vx), vy)
        history.append({"epoch": epoch, "loss": loss_sum / seen,
                        "train_acc": 100 * correct / seen, "val_acc": val})
        print(f"Epoch [{epoch}/{args.epochs}] loss {loss_sum / seen:.4f} "
              f"train {100 * correct / seen:.2f}% val {val:.2f}% "
              f"({time.time() - started:.0f}s)", flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        torch.save(model.state_dict(), args.out)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "history": history}, checkpoint)

    test = accuracy(predict(model, tx), ty)
    print(f"\nFinal test accuracy: {test:.2f}%")
    os.makedirs("results", exist_ok=True)
    with open("results/mobilenet_history.json", "w") as f:
        json.dump({"device": str(device), "args": vars(args),
                   "history": history, "test_acc": test}, f, indent=2)


if __name__ == "__main__":
    main()
