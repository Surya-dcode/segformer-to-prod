"""Score and time every model variant with the same code.

For each variant: size on disk, val and test mIoU, and model latency at batch 1 and batch 8.
Latency is measured from a normalized float32 numpy batch in host memory to the logits back
in host memory, so the MPS rows include the copies to and from the GPU and a sync. It does not
include JPEG decode, resize or the HTTP layer; the load test covers those.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np


def _percentiles(samples_s: list[float]) -> dict:
    ms = np.array(samples_s) * 1000
    return {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95))}


def time_fn(fn, x: np.ndarray, warmup: int, iters: int) -> dict:
    for _ in range(warmup):
        fn(x)
    samples = []
    for _ in range(iters):
        t = time.perf_counter()
        fn(x)
        samples.append(time.perf_counter() - t)
    return _percentiles(samples)


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.glob("*.safetensors"))


def run_bench(a) -> dict:
    import onnxruntime as ort
    import torch
    from transformers import SegformerForSemanticSegmentation

    from .data import PetArrays
    from .device import sync
    from .evaluate import evaluate, onnx_predictor, torch_predictor
    from .export import ort_session
    from .model import UpsampledLogits
    from .preprocess import normalize

    torch.set_num_threads(a.threads)
    load_start = os.getloadavg()
    art = Path(a.artifacts)
    val = PetArrays(a.data_root, "val", a.size)
    test = PetArrays(a.data_root, "test", a.size)
    x8 = normalize(np.asarray(val.images[:8]))
    x1 = x8[:1]

    rows = []

    def add(name, runtime, device, size_bytes, predict, run_logits):
        t0 = time.time()
        v = evaluate(predict, val)
        t = evaluate(predict, test)
        row = {
            "variant": name,
            "runtime": runtime,
            "device": device,
            "size_mb": round(size_bytes / 1e6, 2),
            "val_miou": v["miou"],
            "test_miou": t["miou"],
            "val_iou": v["iou"],
            "test_iou": t["iou"],
            "b1": time_fn(run_logits, x1, a.warmup, a.iters),
            "b8": time_fn(run_logits, x8, a.warmup, max(20, a.iters // 2)),
            "seconds": round(time.time() - t0, 1),
            "load_avg_1m": round(os.getloadavg()[0], 1),
        }
        print(json.dumps({k: row[k] for k in ("variant", "device", "val_miou", "b1", "b8")}))
        rows.append(row)

    # PyTorch
    ckpt = Path(a.checkpoint)
    base = SegformerForSemanticSegmentation.from_pretrained(ckpt)
    for device_name, half in (("cpu", False), ("mps", False), ("mps", True)):
        if device_name == "mps" and not torch.backends.mps.is_available():
            continue
        device = torch.device(device_name)
        module = UpsampledLogits(base).to(device).eval()
        size = _dir_bytes(ckpt)
        if half:
            module = module.half()
            fp16_dir = art / "torch_fp16"
            module.model.save_pretrained(fp16_dir)
            size = _dir_bytes(fp16_dir)

        def run_logits(x, module=module, device=device, half=half):
            xt = torch.from_numpy(x).to(device)
            if half:
                xt = xt.half()
            with torch.inference_mode():
                out = module(xt).float().cpu().numpy()
            sync(device)
            return out

        add(
            f"PyTorch {'fp16' if half else 'fp32'}",
            f"torch {torch.__version__}",
            device_name.upper(),
            size,
            torch_predictor(module, device, half),
            run_logits,
        )
        module.to("cpu").float()

    # ONNX Runtime
    for name, file in (
        ("ONNX fp32", "segformer_b0_fp32.onnx"),
        ("ONNX int8 dynamic", "segformer_b0_int8_dynamic.onnx"),
        ("ONNX int8 static", "segformer_b0_int8_static.onnx"),
    ):
        path = art / file
        if not path.exists():
            print(f"skipping {name}: {path} not found")
            continue
        sess = ort_session(path, a.threads)
        inp = sess.get_inputs()[0].name
        add(
            name,
            f"onnxruntime {ort.__version__}",
            f"CPU ({a.threads} threads)",
            path.stat().st_size,
            onnx_predictor(sess),
            lambda x, sess=sess, inp=inp: sess.run(None, {inp: x})[0],
        )

    result = {
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "load_avg_start": [round(v, 1) for v in load_start],
            "load_avg_end": [round(v, 1) for v in os.getloadavg()],
        },
        "image_size": a.size,
        "threads": a.threads,
        "warmup": a.warmup,
        "iters_b1": a.iters,
        "iters_b8": max(20, a.iters // 2),
        "val_images": len(val),
        "test_images": len(test),
        "rows": rows,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    out.with_suffix(".md").write_text(markdown_table(rows))
    print(markdown_table(rows))
    return result


def markdown_table(rows: list[dict]) -> str:
    lines = [
        "| variant | device | size MB | val mIoU | test mIoU | b1 p50 ms | b1 p95 ms "
        "| b8 p50 ms | b8 p95 ms | b8 ms / image |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['device']} | {r['size_mb']:.1f} | {r['val_miou']:.4f} "
            f"| {r['test_miou']:.4f} | {r['b1']['p50_ms']:.1f} | {r['b1']['p95_ms']:.1f} "
            f"| {r['b8']['p50_ms']:.1f} | {r['b8']['p95_ms']:.1f} | {r['b8']['p50_ms'] / 8:.1f} |"
        )
    return "\n".join(lines) + "\n"
