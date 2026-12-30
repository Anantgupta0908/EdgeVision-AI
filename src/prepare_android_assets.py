"""Stage 6: copy the models and 500 test images into the Android app.

test_images.bin holds 500 records: 1 label byte, then 3 x 32 x 32 RGB bytes
(all red, all green, all blue). The first 50 test images of each class are used.
"""

import json
import os
import shutil

import numpy as np
import onnxruntime as ort

from data_utils import CLASSES, load_splits

ASSETS = "android_app/app/src/main/assets"
MODELS = ["mobilenet_int8", "mobilenet_fp32", "cnn_int8", "cnn_fp32"]


def main():
    os.makedirs(ASSETS, exist_ok=True)
    for name in MODELS:
        shutil.copy(f"models/{name}.onnx", ASSETS)

    _, _, (images, labels) = load_splits()
    images, labels = images.numpy(), labels.numpy()
    chosen = np.sort(np.concatenate([np.flatnonzero(labels == c)[:50] for c in range(10)]))
    with open(f"{ASSETS}/test_images.bin", "wb") as f:
        for i in chosen:
            f.write(bytes([labels[i]]) + images[i].tobytes())
    with open(f"{ASSETS}/labels.txt", "w", newline="\n") as f:
        f.write("\n".join(CLASSES) + "\n")

    # Expected correct counts: the app must reproduce these.
    batch = images[chosen].astype(np.float32)
    expected = {}
    for name in MODELS:
        out = ort.InferenceSession(f"models/{name}.onnx").run(None, {"image": batch})[0]
        expected[name] = int((out.argmax(1) == labels[chosen]).sum())
    with open("results/android_expected.json", "w") as f:
        json.dump({"images": len(chosen), "correct": expected}, f, indent=2)
    print(expected)


if __name__ == "__main__":
    main()
