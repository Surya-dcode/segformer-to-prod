"""Bounded queue plus micro-batching in front of a synchronous model function.

Requests are queued on the event loop. One worker task takes the oldest request, waits until
either max_batch requests are queued or max_wait has passed since that oldest request
arrived, and runs the model on the batch in a single-thread executor so the event loop keeps
serving other requests (including health probes) while the model runs.

- The queue is bounded. When max_queue requests are already waiting, submit() raises QueueFull
  straight away, and the server answers 503 with Retry-After. Without the bound, a burst
  bigger than the model can handle keeps growing the queue (and the memory holding decoded
  images) until requests time out anyway or the process runs out of memory.
- Each request has a timeout covering its queue wait and its model run. A request that times
  out is removed from the queue; if its batch already started, its result is dropped.
- Results come back to each caller in the order of its own inputs: the model gets
  np.stack([inputs...]) and output row i goes to request i.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np


class QueueFull(Exception):
    pass


class RequestTimeout(Exception):
    pass


class Draining(Exception):
    pass


@dataclass
class BatchResult:
    output: np.ndarray
    batch_size: int
    queue_wait_s: float
    inference_s: float


@dataclass
class _Item:
    x: np.ndarray
    future: asyncio.Future
    enqueued: float = field(default_factory=time.perf_counter)


class MicroBatcher:
    def __init__(
        self,
        infer: Callable[[np.ndarray], np.ndarray],
        max_batch: int = 8,
        max_wait_s: float = 0.010,
        max_queue: int = 64,
        on_batch: Callable[[int, float, list[float]], None] | None = None,
    ):
        if max_batch < 1 or max_queue < 1:
            raise ValueError("max_batch and max_queue must be >= 1")
        self.infer = infer
        self.max_batch = max_batch
        self.max_wait_s = max_wait_s
        self.max_queue = max_queue
        self.on_batch = on_batch  # (batch_size, inference_s, queue_waits) for metrics
        self._items: deque[_Item] = deque()
        self._arrived: asyncio.Event | None = None
        self._worker: asyncio.Task | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")
        self._draining = False
        self.in_flight = 0
        self.batches_run = 0

    @property
    def depth(self) -> int:
        return len(self._items)

    def start(self) -> None:
        self._arrived = asyncio.Event()
        self._worker = asyncio.create_task(self._run(), name="micro-batcher")

    async def submit(self, x: np.ndarray, timeout_s: float | None = None) -> BatchResult:
        if self._draining:
            raise Draining()
        if len(self._items) >= self.max_queue:
            raise QueueFull()
        item = _Item(x, asyncio.get_running_loop().create_future())
        self._items.append(item)
        self._arrived.set()
        try:
            return await asyncio.wait_for(item.future, timeout_s)
        except TimeoutError:
            # wait_for cancelled the future; take the item out if it never left the queue.
            with contextlib.suppress(ValueError):
                self._items.remove(item)
            raise RequestTimeout() from None

    async def _next_batch(self) -> list[_Item]:
        while not self._items:
            self._arrived.clear()
            await self._arrived.wait()
        deadline = self._items[0].enqueued + self.max_wait_s
        while len(self._items) < self.max_batch:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            self._arrived.clear()
            try:
                await asyncio.wait_for(self._arrived.wait(), remaining)
            except TimeoutError:
                break
        n = min(self.max_batch, len(self._items))
        return [self._items.popleft() for _ in range(n)]

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = [it for it in await self._next_batch() if not it.future.done()]
            if not batch:
                continue
            start = time.perf_counter()
            waits = [start - it.enqueued for it in batch]
            self.in_flight = len(batch)
            try:
                x = np.stack([it.x for it in batch])
                out = await loop.run_in_executor(self._executor, self.infer, x)
                if len(out) != len(batch):
                    raise RuntimeError(f"model returned {len(out)} rows for {len(batch)} inputs")
            except Exception as exc:  # deliver the failure to every caller in the batch
                for it in batch:
                    if not it.future.done():
                        it.future.set_exception(exc)
                continue
            finally:
                self.in_flight = 0
            took = time.perf_counter() - start
            self.batches_run += 1
            if self.on_batch:
                self.on_batch(len(batch), took, waits)
            for it, row, wait in zip(batch, out, waits, strict=True):
                if not it.future.done():
                    it.future.set_result(BatchResult(row, len(batch), wait, took))

    async def stop(self, drain_timeout_s: float = 10.0) -> None:
        """Refuse new requests, let queued ones finish (up to the timeout), then stop."""
        self._draining = True
        deadline = time.perf_counter() + drain_timeout_s
        while (self._items or self.in_flight) and time.perf_counter() < deadline:
            await asyncio.sleep(0.01)
        if self._worker:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
        for it in self._items:
            if not it.future.done():
                it.future.set_exception(Draining())
        self._items.clear()
        self._executor.shutdown(wait=False, cancel_futures=True)
