import asyncio
import base64
import io
import threading
import time

import httpx
import numpy as np
import pytest
from conftest import TINY_SIZE, jpeg_bytes
from PIL import Image

from segprod.serve.app import create_app
from segprod.serve.runtime import OnnxSegmenter
from segprod.serve.settings import Settings


class FakeRuntime:
    """Load, warm-up and inference can each be held open by the test."""

    def __init__(self, size=TINY_SIZE, fail_load=False):
        self.size = size
        self.fail_load = fail_load
        self.load_gate = threading.Event()
        self.warm_gate = threading.Event()
        self.infer_gate = threading.Event()
        self.load_gate.set()
        self.warm_gate.set()
        self.infer_gate.set()
        self.infer_started = threading.Event()
        self.infer_calls = 0
        self.warmup_sizes = None

    def load(self):
        assert self.load_gate.wait(5)
        if self.fail_load:
            raise OSError("weights not found")

    def warmup(self, batch_sizes):
        assert self.warm_gate.wait(5)
        self.warmup_sizes = batch_sizes

    def infer(self, x):
        self.infer_calls += 1
        self.infer_started.set()
        assert self.infer_gate.wait(5)
        return np.ones((len(x), self.size, self.size), dtype=np.uint8)


def settings(**kw):
    base = dict(image_size=TINY_SIZE, max_batch=4, max_wait_ms=2, max_queue=8)
    base.update(kw)
    return Settings(**base)


def serve(app, fn):
    """Run fn(client) inside the app's lifespan, against the ASGI app in process."""

    async def main():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                return await fn(c)

    return asyncio.run(main())


async def wait_until(cond, timeout=3.0):
    deadline = time.perf_counter() + timeout
    while not cond():
        if time.perf_counter() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.005)


def svc_of(app):
    return app.state.svc


def test_livez_answers_while_model_is_loading_and_others_do_not():
    rt = FakeRuntime()
    rt.load_gate.clear()
    app = create_app(settings(), rt)

    async def fn(c):
        out = {}
        out["livez"] = await c.get("/livez")
        out["startupz"] = await c.get("/startupz")
        out["readyz"] = await c.get("/readyz")
        out["segment"] = await c.post("/v1/segment", content=jpeg_bytes())
        rt.load_gate.set()
        await wait_until(lambda: svc_of(app).state == "ready")
        out["readyz_after"] = await c.get("/readyz")
        out["startupz_after"] = await c.get("/startupz")
        return out

    out = serve(app, fn)
    assert out["livez"].status_code == 200
    assert out["startupz"].status_code == 503
    assert out["startupz"].json()["status"] == "loading"
    assert out["readyz"].status_code == 503
    assert out["segment"].status_code == 503
    assert out["segment"].headers["retry-after"] == "1"
    assert out["segment"].json()["error"] == "not_ready"
    assert out["readyz_after"].status_code == 200
    assert out["startupz_after"].status_code == 200
    assert rt.warmup_sizes == (1, 4)


def test_not_ready_until_warmup_has_run():
    rt = FakeRuntime()
    rt.warm_gate.clear()
    app = create_app(settings(), rt)

    async def fn(c):
        await wait_until(lambda: svc_of(app).state == "warming")
        during = (await c.get("/readyz"), await c.get("/startupz"), await c.get("/livez"))
        rt.warm_gate.set()
        await wait_until(lambda: svc_of(app).state == "ready")
        return during, await c.get("/readyz")

    (ready, startup, live), after = serve(app, fn)
    assert ready.status_code == 503 and ready.json()["status"] == "warming"
    assert startup.status_code == 503
    assert live.status_code == 200
    assert after.status_code == 200


def test_livez_never_touches_the_model():
    rt = FakeRuntime()
    app = create_app(settings(), rt)

    async def fn(c):
        await wait_until(lambda: svc_of(app).state == "ready")
        before = rt.infer_calls
        for _ in range(5):
            assert (await c.get("/livez")).status_code == 200
        return before

    before = serve(app, fn)
    assert rt.infer_calls == before


def test_livez_stays_fast_while_inference_is_stuck():
    rt = FakeRuntime()
    app = create_app(settings(request_timeout_s=10), rt)

    async def fn(c):
        await wait_until(lambda: svc_of(app).state == "ready")
        rt.infer_gate.clear()
        stuck = asyncio.create_task(c.post("/v1/segment", content=jpeg_bytes()))
        await wait_until(rt.infer_started.is_set)
        t = time.perf_counter()
        live = await c.get("/livez")
        took = time.perf_counter() - t
        rt.infer_gate.set()
        await stuck
        return live, took

    live, took = serve(app, fn)
    assert live.status_code == 200
    assert took < 0.5


def test_failed_load_fails_startup_but_not_liveness():
    rt = FakeRuntime(fail_load=True)
    app = create_app(settings(), rt)

    async def fn(c):
        await wait_until(lambda: svc_of(app).state == "failed")
        return await c.get("/startupz"), await c.get("/readyz"), await c.get("/livez")

    startup, ready, live = serve(app, fn)
    assert startup.status_code == 500
    assert "weights not found" in startup.json()["error"]
    assert ready.status_code == 503
    assert live.status_code == 200


def test_queue_full_returns_503_with_retry_after():
    rt = FakeRuntime()
    app = create_app(settings(max_batch=1, max_queue=1, retry_after_s=2), rt)

    async def fn(c):
        await wait_until(lambda: svc_of(app).state == "ready")
        rt.infer_gate.clear()
        rt.infer_started.clear()
        first = asyncio.create_task(c.post("/v1/segment", content=jpeg_bytes()))
        await wait_until(rt.infer_started.is_set)
        second = asyncio.create_task(c.post("/v1/segment", content=jpeg_bytes()))
        await wait_until(lambda: svc_of(app).batcher.depth == 1)
        third = await c.post("/v1/segment", content=jpeg_bytes())
        rt.infer_gate.set()
        return third, await first, await second, await c.get("/metrics")

    third, first, second, metrics = serve(app, fn)
    assert third.status_code == 503
    assert third.headers["retry-after"] == "2"
    assert third.json()["error"] == "queue_full"
    assert first.status_code == 200 and second.status_code == 200
    assert 'segprod_rejected_total{reason="queue_full"} 1' in metrics.text
    assert 'segprod_requests_total{code="503"} 1' in metrics.text


def test_refused_requests_are_not_decoded():
    rt = FakeRuntime()
    app = create_app(settings(max_batch=1, max_queue=1), rt)
    svc = svc_of(app)
    decoded = []
    prepare = svc.prepare
    svc.prepare = lambda body: decoded.append(len(body)) or prepare(body)

    async def fn(c):
        await wait_until(lambda: svc.state == "ready")
        rt.infer_gate.clear()
        rt.infer_started.clear()
        running = asyncio.create_task(c.post("/v1/segment", content=jpeg_bytes()))
        await wait_until(rt.infer_started.is_set)
        queued = asyncio.create_task(c.post("/v1/segment", content=jpeg_bytes()))
        await wait_until(lambda: svc.batcher.depth == 1)
        refused = await asyncio.gather(
            *(c.post("/v1/segment", content=jpeg_bytes()) for _ in range(5))
        )
        rt.infer_gate.set()
        await running, await queued
        return refused

    refused = serve(app, fn)
    assert [r.status_code for r in refused] == [503] * 5
    assert len(decoded) == 2  # only the two admitted requests were decoded
    assert svc.admitted == 0


def test_request_timeout_returns_504():
    rt = FakeRuntime()
    app = create_app(settings(request_timeout_s=0.1), rt)

    async def fn(c):
        await wait_until(lambda: svc_of(app).state == "ready")
        rt.infer_gate.clear()
        r = await c.post("/v1/segment", content=jpeg_bytes())
        rt.infer_gate.set()
        return r

    r = serve(app, fn)
    assert r.status_code == 504
    assert r.json()["error"] == "timeout"


@pytest.mark.parametrize(
    ("body", "kw", "status", "code"),
    [
        (b"", {}, 400, "bad_image"),
        (b"definitely not a jpeg", {}, 400, "bad_image"),
        (jpeg_bytes()[:40], {}, 400, "bad_image"),
        (jpeg_bytes(), {"max_body_bytes": 100}, 413, "body_too_large"),
        (jpeg_bytes(100, 100), {"max_pixels": 9999}, 413, "image_too_large"),
    ],
)
def test_bad_inputs(body, kw, status, code):
    rt = FakeRuntime()
    app = create_app(settings(**kw), rt)

    async def fn(c):
        await wait_until(lambda: svc_of(app).state == "ready")
        return await c.post("/v1/segment", content=body)

    r = serve(app, fn)
    assert r.status_code == status
    assert r.json()["error"] == code
    assert rt.infer_calls == 0  # bad input never reaches the model


def test_bad_format_param():
    app = create_app(settings(), FakeRuntime())

    async def fn(c):
        await wait_until(lambda: svc_of(app).state == "ready")
        return await c.post("/v1/segment", params={"format": "xml"}, content=jpeg_bytes())

    assert serve(app, fn).status_code == 400


def test_end_to_end_with_a_real_onnx_model(tiny_onnx):
    s = settings(model_path=str(tiny_onnx), intra_op_threads=1)
    app = create_app(s, OnnxSegmenter(str(tiny_onnx), TINY_SIZE, 1))
    red = jpeg_bytes(40, 30, (250, 5, 5), fmt="PNG")
    blue = jpeg_bytes(20, 10, (5, 5, 250), fmt="PNG")

    async def fn(c):
        await wait_until(lambda: svc_of(app).state == "ready")
        r1, r2 = await asyncio.gather(
            c.post("/v1/segment", content=red), c.post("/v1/segment", content=blue)
        )
        png = await c.post("/v1/segment", params={"format": "png"}, content=red)
        return r1, r2, png, await c.get("/metrics")

    r1, r2, png, metrics = serve(app, fn)
    assert r1.status_code == 200, r1.text
    j1, j2 = r1.json(), r2.json()
    # identity 1x1 conv: the largest normalized channel wins, so red -> 0 and blue -> 2
    assert j1["fractions"] == {"background": 1.0, "pet": 0.0, "border": 0.0}
    assert j2["fractions"] == {"background": 0.0, "pet": 0.0, "border": 1.0}
    mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(j1["mask_png_base64"]))))
    assert mask.shape == (30, 40)
    assert (j1["width"], j1["height"]) == (40, 30)
    assert png.headers["content-type"] == "image/png"
    assert np.asarray(Image.open(io.BytesIO(png.content))).shape == (30, 40)
    assert int(png.headers["x-batch-size"]) >= 1
    text = metrics.text
    assert "segprod_batch_size_count" in text
    assert "segprod_queue_depth 0" in text
    assert "segprod_model_ready 1" in text


def test_shutdown_marks_not_ready():
    rt = FakeRuntime()
    app = create_app(settings(), rt)

    async def main():
        async with app.router.lifespan_context(app):
            await wait_until(lambda: svc_of(app).state == "ready")
        return svc_of(app).state

    assert asyncio.run(main()) == "draining"


def test_settings_from_env():
    s = Settings.from_env({"SEGPROD_MAX_BATCH": "16", "SEGPROD_MAX_WAIT_MS": "2.5"})
    assert s.max_batch == 16 and s.max_wait_ms == 2.5
    assert s.max_queue == Settings().max_queue
