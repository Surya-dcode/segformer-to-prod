"""The segprod command. Heavy imports (torch, transformers, onnx) happen inside each command,
so `segprod serve` works with only the base install."""

from __future__ import annotations

import argparse
import json
import sys


def _prepare(a) -> None:
    from .data import prepare

    print(json.dumps(prepare(a.data_root, a.size, a.val_fraction, a.seed, a.source), indent=2))


def _train(a) -> None:
    from .config import TrainConfig
    from .train import train

    overrides = {}
    for item in a.set or []:
        key, _, value = item.partition("=")
        import yaml

        overrides[key] = yaml.safe_load(value)
    cfg = TrainConfig.from_yaml(a.config, overrides)
    summary = train(cfg)
    print(json.dumps({k: v for k, v in summary.items() if k != "best_val"}, indent=2))


def _export(a) -> None:
    from .export import export_and_check

    print(json.dumps(export_and_check(a.checkpoint, a.out, a.data_root, a.size), indent=2))


def _quantize(a) -> None:
    from .quantize import quantize_all

    print(json.dumps(quantize_all(a.model, a.out_dir, a.data_root, a.size, a.calib), indent=2))


def _bench(a) -> None:
    from .bench import run_bench

    run_bench(a)


def _serve(a) -> None:
    import uvicorn

    from .serve.app import create_app
    from .serve.settings import Settings

    settings = Settings.from_env()
    if a.model:
        settings.model_path = a.model
    uvicorn.run(create_app(settings), host=a.host, port=a.port, log_level=a.log_level)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="segprod")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare-data", help="download Oxford-IIIT Pet and write resized arrays")
    s.add_argument("--data-root", default="data")
    s.add_argument("--size", type=int, default=256)
    s.add_argument("--val-fraction", type=float, default=0.1)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--source", choices=["hf", "official"], default="hf")
    s.set_defaults(func=_prepare)

    s = sub.add_parser("train", help="fine-tune SegFormer from a YAML config")
    s.add_argument("--config", required=True)
    s.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config key")
    s.set_defaults(func=_train)

    s = sub.add_parser("export", help="export a checkpoint to ONNX and check parity")
    s.add_argument("--checkpoint", default="runs/b0_pets_256/best")
    s.add_argument("--out", default="artifacts/segformer_b0_fp32.onnx")
    s.add_argument("--data-root", default="data")
    s.add_argument("--size", type=int, default=256)
    s.set_defaults(func=_export)

    s = sub.add_parser("quantize", help="INT8 dynamic and static quantization with ONNX Runtime")
    s.add_argument("--model", default="artifacts/segformer_b0_fp32.onnx")
    s.add_argument("--out-dir", default="artifacts")
    s.add_argument("--data-root", default="data")
    s.add_argument("--size", type=int, default=256)
    s.add_argument("--calib", type=int, default=128, help="train images used for calibration")
    s.set_defaults(func=_quantize)

    s = sub.add_parser("bench", help="mIoU, size and latency for every model variant")
    s.add_argument("--checkpoint", default="runs/b0_pets_256/best")
    s.add_argument("--artifacts", default="artifacts")
    s.add_argument("--data-root", default="data")
    s.add_argument("--size", type=int, default=256)
    s.add_argument("--split", default="val")
    s.add_argument("--threads", type=int, default=4, help="onnxruntime intra-op threads")
    s.add_argument("--warmup", type=int, default=10)
    s.add_argument("--iters", type=int, default=100)
    s.add_argument("--out", default="results/bench.json")
    s.set_defaults(func=_bench)

    s = sub.add_parser("serve", help="run the HTTP server (settings from SEGPROD_* env vars)")
    s.add_argument("--model", default=None, help="path to the .onnx file")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--log-level", default="info")
    s.set_defaults(func=_serve)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
