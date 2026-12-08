"""The ONNX Runtime model wrapper the server uses. No torch."""

from __future__ import annotations

import time

import numpy as np


class OnnxSegmenter:
    def __init__(self, path: str, image_size: int, intra_op_threads: int = 4, load_delay_s=0.0):
        self.path = path
        self.image_size = image_size
        self.intra_op_threads = intra_op_threads
        self.load_delay_s = load_delay_s
        self.session = None
        self.input_name = ""

    def load(self) -> None:
        import onnxruntime as ort

        if self.load_delay_s:
            time.sleep(self.load_delay_s)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.intra_op_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            self.path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        fixed = isinstance(h, int) and isinstance(w, int)
        if fixed and (h, w) != (self.image_size, self.image_size):
            raise ValueError(f"model expects {h}x{w}, settings say {self.image_size}")

    def warmup(self, batch_sizes: tuple[int, ...] = (1,)) -> None:
        """Run the model once per batch size so the first real request does not pay for
        onnxruntime's first-run allocations."""
        for n in batch_sizes:
            x = np.zeros((n, 3, self.image_size, self.image_size), dtype=np.float32)
            self.infer(x)

    def infer(self, x: np.ndarray) -> np.ndarray:
        """float32 (N, 3, S, S) normalized -> uint8 class ids (N, S, S)."""
        logits = self.session.run(None, {self.input_name: x})[0]
        return logits.argmax(axis=1).astype(np.uint8)
