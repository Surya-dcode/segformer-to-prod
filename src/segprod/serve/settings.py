"""Server settings, read from SEGPROD_* environment variables."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass


@dataclass
class Settings:
    model_path: str = "artifacts/segformer_b0_fp32.onnx"
    image_size: int = 256
    # micro-batching
    max_batch: int = 1  # see the README: on CPU, batching was slower for this model
    max_wait_ms: float = 10.0
    # back-pressure
    max_queue: int = 64
    retry_after_s: int = 1
    request_timeout_s: float = 5.0
    # input limits
    max_body_bytes: int = 8 * 1024 * 1024
    max_pixels: int = 4096 * 4096
    # onnxruntime
    intra_op_threads: int = 4
    # Sleep this long inside the model load. Only for demonstrating probe behaviour during a
    # slow load (large weights, a cold network volume); leave at 0 in real deployments.
    load_delay_s: float = 0.0
    # How long shutdown waits for queued requests to finish.
    drain_timeout_s: float = 10.0

    @classmethod
    def from_env(cls, env: dict | None = None) -> Settings:
        env = os.environ if env is None else env
        values = {}
        for f in dataclasses.fields(cls):
            key = f"SEGPROD_{f.name.upper()}"
            if key in env:
                values[f.name] = type(f.default)(env[key])
        return cls(**values)
