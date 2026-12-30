"""Stage 5: export to ONNX, then make FP16 and INT8 versions.

    python src/export_models.py

Normalization is baked into the exported graph. The Android app therefore
passes plain RGB values (0 to 255) and cannot get the mean or std wrong.

    input  "image"   float32 [N, 3, 32, 32], RGB, range 0..255
    output "logits"  float32 [N, 10]
"""

import argparse
import os
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from onnxruntime.transformers.float16 import convert_float_to_float16

from data_utils import MEAN, STD, load_splits
from mobilenet_model import build_mobilenet_v3_small
from model import EdgeVisionCNN

MODELS = {
    "cnn": (EdgeVisionCNN, "models/cifar10_cnn_augmented.pth"),
    "mobilenet": (build_mobilenet_v3_small, "models/mobilenet_v3_small.pth"),
}


class WithNormalization(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        # (x / 255 - mean) / std  ==  x * scale + offset
        mean = torch.tensor(MEAN).view(1, 3, 1, 1)
        std = torch.tensor(STD).view(1, 3, 1, 1)
        self.register_buffer("scale", 1.0 / (255.0 * std))
        self.register_buffer("offset", -mean / std)

    def forward(self, image):
        return self.model(image * self.scale + self.offset)


class Calibration(CalibrationDataReader):
    def __init__(self, images, batch=50):
        self.batches = iter([{"image": b.numpy().astype(np.float32)}
                             for b in images.split(batch)])

    def get_next(self):
        return next(self.batches, None)


def load(name):
    build, path = MODELS[name]
    net = build()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def export(name, calibration):
    wrapped = WithNormalization(load(name)).eval()
    fp32 = f"models/{name}_fp32.onnx"
    sample = torch.randint(0, 256, (2, 3, 32, 32)).float()
    torch.onnx.export(wrapped, (sample,), fp32, input_names=["image"],
                      output_names=["logits"], opset_version=18, dynamo=True,
                      dynamic_shapes=({0: torch.export.Dim("batch")},),
                      external_data=False, verbose=False)
    onnx.checker.check_model(fp32)

    with torch.inference_mode():
        expected = wrapped(sample).numpy()
    actual = ort.InferenceSession(fp32).run(None, {"image": sample.numpy()})[0]
    difference = float(np.abs(expected - actual).max())
    print(f"{name}: largest PyTorch/ONNX logit difference {difference:.2e}")
    assert difference < 1e-3, "ONNX export does not match PyTorch"

    onnx.save(convert_float_to_float16(onnx.load(fp32), keep_io_types=True),
              f"models/{name}_fp16.onnx")

    with tempfile.TemporaryDirectory() as tmp:
        prepared = os.path.join(tmp, "prepared.onnx")
        quant_pre_process(fp32, prepared)
        quantize_static(
            prepared, f"models/{name}_int8.onnx", Calibration(calibration),
            quant_format=QuantFormat.QDQ, per_channel=True,
            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax)

    for kind in ("fp32", "fp16", "int8"):
        path = f"models/{name}_{kind}.onnx"
        print(f"  {path}: {os.path.getsize(path) / 1e6:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    # Calibration uses training images only, never the test set.
    (train_images, _), _, _ = load_splits(args.data)
    for model_name in args.models:
        export(model_name, train_images[:1000])
