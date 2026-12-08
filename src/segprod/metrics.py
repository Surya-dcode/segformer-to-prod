"""Confusion-matrix based IoU for semantic segmentation.

IoU for class c is TP / (TP + FP + FN), where the counts are summed over every pixel of the
whole split (not averaged per image). mIoU is the mean over classes that appear in either the
labels or the predictions; a class with no pixels in either has an undefined IoU and is left
out instead of being counted as 0 or 1.
"""

from __future__ import annotations

import numpy as np


class ConfusionMatrix:
    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)  # rows = label, cols = pred

    def update(self, pred: np.ndarray, label: np.ndarray) -> None:
        pred = np.asarray(pred).reshape(-1).astype(np.int64)
        label = np.asarray(label).reshape(-1).astype(np.int64)
        if pred.shape != label.shape:
            raise ValueError(f"shape mismatch: pred {pred.shape} vs label {label.shape}")
        keep = label != self.ignore_index
        pred, label = pred[keep], label[keep]
        if pred.size and (pred.min() < 0 or pred.max() >= self.num_classes):
            raise ValueError("prediction outside [0, num_classes)")
        if label.size and (label.min() < 0 or label.max() >= self.num_classes):
            raise ValueError("label outside [0, num_classes) and not ignore_index")
        k = self.num_classes
        self.mat += np.bincount(label * k + pred, minlength=k * k).reshape(k, k)

    def iou(self) -> np.ndarray:
        """Per-class IoU, NaN for classes absent from both labels and predictions."""
        tp = np.diag(self.mat).astype(np.float64)
        fp = self.mat.sum(axis=0) - tp
        fn = self.mat.sum(axis=1) - tp
        denom = tp + fp + fn
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(denom > 0, tp / denom, np.nan)

    def miou(self) -> float:
        iou = self.iou()
        if np.all(np.isnan(iou)):
            return float("nan")
        return float(np.nanmean(iou))

    def pixel_accuracy(self) -> float:
        total = self.mat.sum()
        return float(np.trace(self.mat) / total) if total else float("nan")

    def summary(self, class_names: tuple[str, ...] | list[str]) -> dict:
        iou = self.iou()
        return {
            "miou": self.miou(),
            "pixel_acc": self.pixel_accuracy(),
            "iou": {
                name: (None if np.isnan(v) else float(v))
                for name, v in zip(class_names, iou, strict=True)
            },
        }
