"""Run any predictor over a split and score it.

A predictor is a function from uint8 images (N, H, W, 3) to class-id masks (N, H, W). Torch
models, ONNX sessions and quantized models are all wrapped as predictors, so every row in the
results table is scored by the same code on the same pixels.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .metrics import ConfusionMatrix
from .preprocess import CLASS_NAMES, logits_to_mask, normalize

Predictor = Callable[[np.ndarray], np.ndarray]


def evaluate(predict: Predictor, arrays, batch_size: int = 32, num_classes: int = 3) -> dict:
    cm = ConfusionMatrix(num_classes)
    n = 0
    for images, masks in arrays.batches(batch_size):
        cm.update(predict(images), masks)
        n += len(images)
    out = cm.summary(CLASS_NAMES[:num_classes])
    out["images"] = n
    return out


def torch_predictor(model, device, half: bool = False) -> Predictor:
    """Wrap an UpsampledLogits module that is already on `device` (and in fp16 if half)."""
    import torch

    model.eval()

    def predict(images: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(normalize(images)).to(device)
        if half:
            x = x.half()
        with torch.inference_mode():
            return model(x).argmax(1).to(torch.uint8).cpu().numpy()

    return predict


def onnx_predictor(session) -> Predictor:
    name = session.get_inputs()[0].name

    def predict(images: np.ndarray) -> np.ndarray:
        return logits_to_mask(session.run(None, {name: normalize(images)})[0])

    return predict
