"""A minimal Prometheus text-format registry: counters, gauges and histograms with labels.

Written out instead of depending on prometheus_client to keep the server's dependencies to
what it actually uses. Everything runs on the event loop thread or under a lock.
"""

from __future__ import annotations

import bisect
import math
import threading
from collections.abc import Callable


def _labels(names: tuple[str, ...], values: tuple[str, ...], extra: str = "") -> str:
    parts = [f'{n}="{v}"' for n, v in zip(names, values, strict=True)]
    if extra:
        parts.append(extra)
    return "{" + ",".join(parts) + "}" if parts else ""


def _fmt(v: float) -> str:
    if math.isinf(v):
        return "+Inf" if v > 0 else "-Inf"
    return repr(float(v)) if not float(v).is_integer() else str(int(v))


class _Metric:
    kind = ""

    def __init__(self, name: str, help: str, labelnames: tuple[str, ...] = ()):
        self.name, self.help, self.labelnames = name, help, tuple(labelnames)
        self._lock = threading.Lock()

    def header(self) -> list[str]:
        return [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} {self.kind}"]


class Counter(_Metric):
    kind = "counter"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._values: dict[tuple[str, ...], float] = {}

    def inc(self, *labels: str, amount: float = 1.0) -> None:
        with self._lock:
            self._values[labels] = self._values.get(labels, 0.0) + amount

    def value(self, *labels: str) -> float:
        return self._values.get(labels, 0.0)

    def render(self) -> list[str]:
        lines = self.header()
        for labels, v in sorted(self._values.items()):
            lines.append(f"{self.name}_total{_labels(self.labelnames, labels)} {_fmt(v)}")
        return lines


class Gauge(_Metric):
    """A gauge whose value is read from a callback at scrape time, or set directly."""

    kind = "gauge"

    def __init__(self, name: str, help: str, fn: Callable[[], float] | None = None):
        super().__init__(name, help)
        self._fn = fn
        self._value = 0.0

    def set(self, v: float) -> None:
        self._value = float(v)

    def value(self) -> float:
        return float(self._fn()) if self._fn else self._value

    def render(self) -> list[str]:
        return [*self.header(), f"{self.name} {_fmt(self.value())}"]


class Histogram(_Metric):
    kind = "histogram"

    def __init__(self, name: str, help: str, buckets: tuple[float, ...]):
        super().__init__(name, help)
        self.buckets = tuple(sorted(buckets))
        self._counts = [0] * (len(self.buckets) + 1)  # last one is +Inf
        self._sum = 0.0
        self._count = 0

    def observe(self, v: float) -> None:
        with self._lock:
            self._counts[bisect.bisect_left(self.buckets, v)] += 1
            self._sum += v
            self._count += 1

    @property
    def count(self) -> int:
        return self._count

    def render(self) -> list[str]:
        lines = self.header()
        cum = 0
        for le, c in zip((*self.buckets, math.inf), self._counts, strict=True):
            cum += c
            lines.append(f'{self.name}_bucket{{le="{_fmt(le)}"}} {cum}')
        lines.append(f"{self.name}_sum {_fmt(self._sum)}")
        lines.append(f"{self.name}_count {self._count}")
        return lines


class Registry:
    def __init__(self):
        self._metrics: list[_Metric] = []

    def add(self, m: _Metric) -> _Metric:
        self._metrics.append(m)
        return m

    def render(self) -> str:
        lines: list[str] = []
        for m in self._metrics:
            lines.extend(m.render())
        return "\n".join(lines) + "\n"


LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
BATCH_BUCKETS = (1, 2, 4, 8, 16, 32)


class ServerMetrics:
    def __init__(self, queue_depth: Callable[[], float], admitted: Callable[[], float] = lambda: 0):
        r = self.registry = Registry()
        self.requests = r.add(
            Counter("segprod_requests", "segment requests by HTTP status code", ("code",))
        )
        self.rejected = r.add(
            Counter(
                "segprod_rejected",
                "requests refused before inference (queue_full, not_ready, timeout, draining)",
                ("reason",),
            )
        )
        self.request_seconds = r.add(
            Histogram("segprod_request_seconds", "end-to-end segment latency", LATENCY_BUCKETS)
        )
        self.queue_wait_seconds = r.add(
            Histogram(
                "segprod_queue_wait_seconds", "time from enqueue to batch start", LATENCY_BUCKETS
            )
        )
        self.inference_seconds = r.add(
            Histogram("segprod_inference_seconds", "model run time per batch", LATENCY_BUCKETS)
        )
        self.batch_size = r.add(
            Histogram("segprod_batch_size", "requests per model run", BATCH_BUCKETS)
        )
        self.queue_depth = r.add(
            Gauge("segprod_queue_depth", "requests waiting for a batch", queue_depth)
        )
        self.admitted = r.add(
            Gauge("segprod_admitted", "requests decoding, queued or in the running batch", admitted)
        )
        self.model_ready = r.add(Gauge("segprod_model_ready", "1 once loaded and warmed up"))
        self.model_load_seconds = r.add(
            Gauge("segprod_model_load_seconds", "model load plus warm-up time")
        )
