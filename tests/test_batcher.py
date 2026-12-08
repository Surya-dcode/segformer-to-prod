import asyncio
import threading
import time

import numpy as np
import pytest

from segprod.serve.batcher import Draining, MicroBatcher, QueueFull, RequestTimeout


class Recorder:
    """A model that doubles its input and records every batch it was given."""

    def __init__(self, gate: threading.Event | None = None):
        self.batches: list[np.ndarray] = []
        self.gate = gate
        self.started = threading.Event()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        self.batches.append(x.copy())
        self.started.set()
        if self.gate is not None:
            assert self.gate.wait(5), "test gate never opened"
        return x * 2


async def wait_until(cond, timeout=2.0):
    deadline = time.perf_counter() + timeout
    while not cond():
        if time.perf_counter() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.002)


def run(coro):
    return asyncio.run(coro)


def test_each_caller_gets_its_own_row_back():
    async def main():
        model = Recorder()
        b = MicroBatcher(model, max_batch=4, max_wait_s=0.005, max_queue=100)
        b.start()
        results = await asyncio.gather(*(b.submit(np.array([float(i)])) for i in range(23)))
        await b.stop()
        return model, results

    model, results = run(main())
    assert [float(r.output[0]) for r in results] == [2.0 * i for i in range(23)]
    assert all(len(batch) <= 4 for batch in model.batches)
    # rows are sent to the model in arrival order
    flat = [float(v) for batch in model.batches for v in batch[:, 0]]
    assert flat == [float(i) for i in range(23)]


def test_batches_never_exceed_max_batch():
    async def main():
        model = Recorder()
        b = MicroBatcher(model, max_batch=8, max_wait_s=0.05, max_queue=100)
        b.start()
        res = await asyncio.gather(*(b.submit(np.zeros(1)) for _ in range(20)))
        await b.stop()
        return model, res

    model, res = run(main())
    assert [len(x) for x in model.batches] == [8, 8, 4]
    assert sorted(r.batch_size for r in res) == [4] * 4 + [8] * 16


def test_full_batch_does_not_wait_for_max_wait():
    async def main():
        b = MicroBatcher(Recorder(), max_batch=4, max_wait_s=5.0, max_queue=100)
        b.start()
        t = time.perf_counter()
        await asyncio.gather(*(b.submit(np.zeros(1)) for _ in range(4)))
        took = time.perf_counter() - t
        await b.stop()
        return took

    assert run(main()) < 1.0


def test_lone_request_waits_about_max_wait():
    async def main():
        b = MicroBatcher(Recorder(), max_batch=8, max_wait_s=0.05, max_queue=100)
        b.start()
        t = time.perf_counter()
        res = await b.submit(np.zeros(1))
        took = time.perf_counter() - t
        await b.stop()
        return took, res

    took, res = run(main())
    assert res.batch_size == 1
    assert 0.045 <= took < 0.5


def test_requests_arriving_within_max_wait_share_a_batch():
    async def main():
        model = Recorder()
        b = MicroBatcher(model, max_batch=8, max_wait_s=0.2, max_queue=100)
        b.start()

        async def late(i, delay):
            await asyncio.sleep(delay)
            return await b.submit(np.array([float(i)]))

        res = await asyncio.gather(late(0, 0), late(1, 0.02), late(2, 0.04))
        await b.stop()
        return model, res

    model, res = run(main())
    assert len(model.batches) == 1
    assert [r.batch_size for r in res] == [3, 3, 3]


def test_queue_full_raises_immediately():
    async def main():
        gate = threading.Event()
        model = Recorder(gate)
        b = MicroBatcher(model, max_batch=1, max_wait_s=0.0, max_queue=2)
        b.start()
        first = asyncio.create_task(b.submit(np.array([1.0])))
        await wait_until(model.started.is_set)  # first request is in the model
        queued = [asyncio.create_task(b.submit(np.array([float(i)]))) for i in (2, 3)]
        await wait_until(lambda: b.depth == 2)
        t = time.perf_counter()
        with pytest.raises(QueueFull):
            await b.submit(np.array([4.0]))
        rejected_in = time.perf_counter() - t
        gate.set()
        done = await asyncio.gather(first, *queued)
        await b.stop()
        return rejected_in, done

    rejected_in, done = run(main())
    assert rejected_in < 0.05
    assert [float(r.output[0]) for r in done] == [2.0, 4.0, 6.0]


def test_timeout_removes_the_request_from_the_queue_and_skips_it():
    async def main():
        gate = threading.Event()
        model = Recorder(gate)
        b = MicroBatcher(model, max_batch=1, max_wait_s=0.0, max_queue=10)
        b.start()
        first = asyncio.create_task(b.submit(np.array([1.0])))
        await wait_until(model.started.is_set)
        with pytest.raises(RequestTimeout):
            await b.submit(np.array([99.0]), timeout_s=0.05)
        assert b.depth == 0
        gate.set()
        await first
        after = await b.submit(np.array([3.0]))
        await b.stop()
        return model, after

    model, after = run(main())
    sent = [float(v) for batch in model.batches for v in batch[:, 0]]
    assert 99.0 not in sent
    assert float(after.output[0]) == 6.0


def test_timeout_while_running_drops_the_result():
    async def main():
        gate = threading.Event()
        b = MicroBatcher(Recorder(gate), max_batch=1, max_wait_s=0.0, max_queue=10)
        b.start()
        with pytest.raises(RequestTimeout):
            await b.submit(np.array([1.0]), timeout_s=0.05)
        gate.set()
        res = await b.submit(np.array([2.0]), timeout_s=2)
        await b.stop()
        return res

    assert float(run(main()).output[0]) == 4.0


def test_model_error_reaches_every_caller_in_the_batch_and_worker_survives():
    calls = {"n": 0}

    def flaky(x):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return x

    async def main():
        b = MicroBatcher(flaky, max_batch=4, max_wait_s=0.02, max_queue=10)
        b.start()
        res = await asyncio.gather(
            *(b.submit(np.zeros(1)) for _ in range(3)), return_exceptions=True
        )
        ok = await b.submit(np.ones(1))
        await b.stop()
        return res, ok

    res, ok = run(main())
    assert all(isinstance(r, RuntimeError) for r in res)
    assert float(ok.output[0]) == 1.0


def test_stop_finishes_queued_work_then_refuses_new_requests():
    async def main():
        b = MicroBatcher(Recorder(), max_batch=2, max_wait_s=0.01, max_queue=10)
        b.start()
        pending = [asyncio.create_task(b.submit(np.array([float(i)]))) for i in range(5)]
        await asyncio.sleep(0)
        await b.stop(drain_timeout_s=2)
        with pytest.raises(Draining):
            await b.submit(np.zeros(1))
        return await asyncio.gather(*pending)

    done = run(main())
    assert [float(r.output[0]) for r in done] == [0.0, 2.0, 4.0, 6.0, 8.0]


def test_metrics_callback_sees_batch_size_and_waits():
    seen = []

    async def main():
        b = MicroBatcher(
            Recorder(),
            max_batch=3,
            max_wait_s=0.01,
            max_queue=10,
            on_batch=lambda n, took, waits: seen.append((n, took, len(waits))),
        )
        b.start()
        await asyncio.gather(*(b.submit(np.zeros(1)) for _ in range(3)))
        await b.stop()

    run(main())
    assert seen and seen[0][0] == 3 and seen[0][2] == 3
