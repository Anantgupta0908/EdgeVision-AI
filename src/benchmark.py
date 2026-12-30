"""Stage 5: accuracy, size and CPU latency of every exported model.

    python src/benchmark.py

Writes results/benchmark.json and results/benchmark.png. Latency is for the
computer that runs this script. Phone numbers come from the Android app.
"""

import argparse
import json
import os
import platform
import time

import numpy as np
import onnxruntime as ort

from data_utils import CLASSES, load_splits

NAMES = {"cnn": "Custom CNN", "mobilenet": "MobileNetV3-Small"}


def session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def predict(sess, images, batch=250):
    return np.concatenate([sess.run(None, {"image": images[i:i + batch]})[0]
                           for i in range(0, len(images), batch)])


def latency(sess, image, warmup=50, runs=500):
    times = []
    for i in range(warmup + runs):
        start = time.perf_counter()
        sess.run(None, {"image": image})
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times)), float(np.percentile(times, 90))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    _, _, (images, labels) = load_splits(args.data)
    images = images.numpy().astype(np.float32)
    labels = labels.numpy()

    rows = []
    for key, name in NAMES.items():
        reference = None
        for kind in ("fp32", "fp16", "int8"):
            path = f"models/{key}_{kind}.onnx"
            sess = session(path, args.threads)
            predicted = predict(sess, images).argmax(1)
            if reference is None:
                reference = predicted
            median, p90 = latency(sess, images[:1])
            confusion = np.zeros((10, 10), dtype=int)
            np.add.at(confusion, (labels, predicted), 1)
            rows.append({
                "model": name, "precision": kind.upper(),
                "accuracy": 100 * float((predicted == labels).mean()),
                "agrees_with_fp32": 100 * float((predicted == reference).mean()),
                "size_mb": os.path.getsize(path) / 1e6,
                "median_ms": median, "p90_ms": p90,
                "per_class": dict(zip(CLASSES, (confusion.diagonal() / 10).tolist())),
                "confusion": confusion.tolist(),
            })
            print(f"{name:18s} {kind.upper():5s} acc {rows[-1]['accuracy']:.2f}%  "
                  f"{rows[-1]['size_mb']:.2f} MB  median {median:.3f} ms  p90 {p90:.3f} ms")

    os.makedirs("results", exist_ok=True)
    with open("results/benchmark.json", "w") as f:
        json.dump({"machine": platform.processor() or platform.machine(),
                   "system": platform.system(), "threads": args.threads,
                   "onnxruntime": ort.__version__, "rows": rows}, f, indent=2)
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("accuracy", "Test accuracy (%)", "{:.1f}"),
              ("size_mb", "File size (MB)", "{:.2f}"),
              ("median_ms", "Median latency (ms)", "{:.2f}")]
    labels = [f"{r['model']}\n{r['precision']}" for r in rows]
    colors = ["#2a78d6" if r["model"] == "Custom CNN" else "#1baf7a" for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, (key, title, fmt) in zip(axes, panels):
        bars = ax.barh(labels, [r[key] for r in rows], color=colors, height=0.6)
        ax.bar_label(bars, labels=[fmt.format(r[key]) for r in rows], padding=4)
        ax.set_title(title, loc="left")
        ax.margins(x=0.18)
        ax.set_xticks([])
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.tick_params(left=False)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig("results/benchmark.png", dpi=150)


if __name__ == "__main__":
    main()
