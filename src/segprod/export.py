"""Export a trained checkpoint to ONNX and check it against PyTorch.

The parity check has two parts:

1. Raw outputs. The same val images go through the PyTorch model (CPU, fp32) and the ONNX
   model (onnxruntime CPU), at batch 1 and batch 8 to exercise the dynamic batch axis. We
   report the max and mean absolute difference of the logits and the share of pixels whose
   argmax class differs.
2. The metric. Both models are scored on the whole val split with the same code. The mIoU
   values must agree within MIOU_TOLERANCE.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

MIOU_TOLERANCE = 1e-3
LOGIT_TOLERANCE = 1e-3


def export_onnx(module, path: str | Path, image_size: int, opset: int = 18) -> Path:
    """Export an UpsampledLogits module with a dynamic batch axis and fixed spatial size."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    module = module.eval().cpu()
    example = torch.randn(2, 3, image_size, image_size)
    batch = torch.export.Dim("batch", min=1, max=256)
    torch.onnx.export(
        module,
        (example,),
        str(path),
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_shapes={"pixel_values": {0: batch}},
        opset_version=opset,
        dynamo=True,
        external_data=False,
        verbose=False,
    )
    return path


def ort_session(path: str | Path, threads: int = 4):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def compare_logits(module, session, images_nchw: np.ndarray) -> dict:
    """Max/mean abs logit difference and argmax disagreement between torch and onnxruntime."""
    import torch

    with torch.inference_mode():
        ref = module(torch.from_numpy(images_nchw)).numpy()
    got = session.run(None, {session.get_inputs()[0].name: images_nchw})[0]
    diff = np.abs(ref - got)
    return {
        "batch": int(images_nchw.shape[0]),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "argmax_mismatch_frac": float((ref.argmax(1) != got.argmax(1)).mean()),
    }


def export_and_check(checkpoint: str, out: str, data_root: str, size: int) -> dict:
    import torch
    from transformers import SegformerForSemanticSegmentation

    from .data import PetArrays
    from .evaluate import evaluate, onnx_predictor, torch_predictor
    from .model import UpsampledLogits
    from .preprocess import normalize

    torch.set_num_threads(4)
    module = UpsampledLogits(SegformerForSemanticSegmentation.from_pretrained(checkpoint)).eval()

    t0 = time.time()
    path = export_onnx(module, out, size)
    export_s = time.time() - t0
    session = ort_session(path)

    val = PetArrays(data_root, "val", size)
    images = normalize(np.asarray(val.images[:8]))
    logits = [compare_logits(module, session, images[:1]), compare_logits(module, session, images)]

    torch_val = evaluate(torch_predictor(module, torch.device("cpu")), val)
    onnx_val = evaluate(onnx_predictor(session), val)
    miou_diff = abs(torch_val["miou"] - onnx_val["miou"])

    report = {
        "onnx_path": str(path),
        "onnx_bytes": path.stat().st_size,
        "export_seconds": round(export_s, 1),
        "opset": 18,
        "inputs": [(i.name, i.shape) for i in session.get_inputs()],
        "outputs": [(o.name, o.shape) for o in session.get_outputs()],
        "logits": logits,
        "val_miou_torch_cpu": torch_val["miou"],
        "val_miou_onnx": onnx_val["miou"],
        "val_miou_abs_diff": miou_diff,
        "val_iou_torch_cpu": torch_val["iou"],
        "val_iou_onnx": onnx_val["iou"],
        "parity_ok": bool(
            miou_diff <= MIOU_TOLERANCE
            and max(r["max_abs_diff"] for r in logits) <= LOGIT_TOLERANCE
        ),
    }
    report_path = Path(out).with_suffix(".parity.json")
    report_path.write_text(json.dumps(report, indent=2))
    if not report["parity_ok"]:
        raise SystemExit(f"parity check failed, see {report_path}")
    return report
