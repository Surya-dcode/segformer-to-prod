"""INT8 quantization with ONNX Runtime.

dynamic: weights are stored as int8; activations are quantized at run time from their observed
         range, per tensor, on every call. No calibration data.
static:  weights and activations are int8 with fixed scales computed once from calibration
         images (QDQ format, per-channel weights). The calibration images come from the train
         split, so the val and test scores stay held out.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def quantize_dynamic_model(src: str | Path, dst: str | Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
    return Path(dst)


def quantize_static_model(
    src: str | Path, dst: str | Path, calib_images: np.ndarray, method: str = "minmax"
) -> Path:
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = Path(dst).with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=False)
    name = ort.InferenceSession(str(pre), providers=["CPUExecutionProvider"]).get_inputs()[0].name

    from .preprocess import normalize

    class Reader(CalibrationDataReader):
        def __init__(self, batch: int = 8):
            self.batches = iter(
                {name: normalize(np.asarray(calib_images[i : i + batch]))}
                for i in range(0, len(calib_images), batch)
            )

        def get_next(self):
            return next(self.batches, None)

    methods = {
        "minmax": CalibrationMethod.MinMax,
        "percentile": CalibrationMethod.Percentile,
        "entropy": CalibrationMethod.Entropy,
    }
    quantize_static(
        str(pre),
        str(dst),
        Reader(),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=methods[method],
    )
    pre.unlink(missing_ok=True)
    return Path(dst)


def quantize_all(model: str, out_dir: str, data_root: str, size: int, n_calib: int) -> dict:
    from .data import PetArrays

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {}

    t0 = time.time()
    dyn = quantize_dynamic_model(model, out / "segformer_b0_int8_dynamic.onnx")
    report["dynamic"] = {"path": str(dyn), "bytes": dyn.stat().st_size, "s": time.time() - t0}

    calib = np.asarray(PetArrays(data_root, "train", size).images[:n_calib])
    t0 = time.time()
    st = quantize_static_model(model, out / "segformer_b0_int8_static.onnx", calib)
    report["static"] = {
        "path": str(st),
        "bytes": st.stat().st_size,
        "s": time.time() - t0,
        "calibration_images": n_calib,
    }
    (out / "quantize.json").write_text(json.dumps(report, indent=2))
    return report
