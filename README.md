# EdgeVision AI

An image classifier that runs entirely on an Android phone, with no internet connection. It covers the full path: train in PyTorch, shrink with INT8 quantization, export to ONNX, and run in a Kotlin app.

## Results

Measured on all 10,000 CIFAR-10 test images. Latency is for one image on one thread of a 2.1 GHz Intel Xeon server CPU. **It is not phone latency.**

| Model | Precision | Test accuracy | File size | Median latency |
|---|---|---:|---:|---:|
| Custom CNN | FP32 | 77.50% | 2.50 MB | 0.41 ms |
| Custom CNN | FP16 | 77.51% | 1.26 MB | 0.35 ms |
| Custom CNN | INT8 | 77.62% | 0.65 MB | 0.12 ms |
| MobileNetV3-Small | FP32 | 89.85% | 6.42 MB | 0.95 ms |
| MobileNetV3-Small | FP16 | 89.86% | 3.37 MB | 1.74 ms |
| **MobileNetV3-Small** | **INT8** | **89.58%** | **1.81 MB** | **1.02 ms** |

![Accuracy, size and latency of each model](results/benchmark.png)

The app uses MobileNetV3-Small INT8 by default. It is 3.5 times smaller than its FP32 version and loses 0.27 percentage points of accuracy.

### Phone results

Measured by the app on a Samsung Galaxy A14 5G (SM-A146B, Exynos 1330, Android 15), using two CPU threads and the 500 bundled test images.

| Model | Accuracy (500 images) | Median latency | p90 latency |
|---|---:|---:|---:|
| **MobileNetV3-Small INT8** | **90.4%** | **3.07 ms** | **3.21 ms** |
| MobileNetV3-Small FP32 | 90.6% | 4.64 ms | 4.82 ms |
| Custom CNN INT8 | 78.4% | 0.62 ms | 0.70 ms |
| Custom CNN FP32 | 78.0% | 1.49 ms | 1.62 ms |

On the phone, INT8 makes MobileNetV3 1.5 times faster and the custom CNN 2.4 times faster. All four models got the same number of images right as in Python. The app used 82 MB of memory after the benchmark.

These times cover the model only, not loading or resizing the image. The accuracy differs from the first table because it uses 500 images instead of 10,000.

## How it works

```mermaid
flowchart LR
    subgraph Computer
        A[CIFAR-10] --> B[Train in PyTorch] --> C[Export to ONNX] --> D[Quantize to INT8]
    end
    subgraph Android phone
        E[Photo or camera] --> F[Crop and resize to 32 x 32] --> G[ONNX Runtime on CPU] --> H[Top 3 classes]
    end
    D --> G
```

Normalization is part of the exported model, so the app sends plain RGB values from 0 to 255 and can't get the mean or standard deviation wrong.

## Install the app

You need a 64-bit Android phone with Android 7 or later.

1. Copy `EdgeVisionAI.apk` to the phone and open it.
2. Allow installing from this source when Android asks.
3. Turn on airplane mode if you want to prove that it works offline.

The app does not have Android's internet permission, so it cannot send images anywhere.

To build it yourself, open the `android_app` folder in Android Studio and press Run. If Android says the app conflicts with an existing one, uninstall the first copy, because your computer signs it with a different key.

## Reproduce the results

Run these from the project folder with `edge_env` active. Keep the PyTorch you already have if it is version 2.6 or later.

```
pip install -r requirements.txt
python src/train_mobilenet.py --epochs 24
python src/export_models.py
python src/benchmark.py
python src/prepare_android_assets.py
```

If training stops, run it again with `--resume`. `src/train.py` and `src/evaluate.py` are the original custom CNN scripts from stages 2 and 3.

App tests, from `android_app`: `gradlew.bat testDebugUnitTest`. They run the app's own inference code on the 500 bundled images and compare it with Python.

## Limits

- The model knows only ten classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck. It gives one of these answers for any picture.
- It was trained on 32 x 32 images, so real camera photos will be harder than the test set. That gap has not been measured.
- Inference uses the phone's CPU. GPU and NPU are not used.

## Reports

- [Stage 3: data augmentation](results/stage3_cnn_improvement.md)
- [Stage 4: MobileNetV3-Small](results/stage4_mobilenet.md)
- [Stage 5: quantization and export](results/stage5_optimization.md)
- [Interview notes and resume bullets](docs/interview_notes.md)
