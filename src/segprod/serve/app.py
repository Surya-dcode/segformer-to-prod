"""FastAPI app: background model load, three health probes, bounded micro-batched inference.

Probe semantics (see deploy/ for Kubernetes and Azure Container Apps configs):

    /livez     200 whenever the event loop can answer. Never touches the model, never waits
               on the queue. Failing it means "restart me", which only helps if the process
               is wedged; a slow model is not a reason to restart.
    /startupz  503 while the model loads and warms up, 200 once that has finished (and from
               then on), 500 if the load failed. The orchestrator holds off liveness and
               readiness checks until this passes, so a slow load is not mistaken for a hang.
    /readyz    200 only while the model is loaded, warmed up and the server is not shutting
               down. Failing it takes the replica out of the load balancer without
               restarting it.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from contextlib import asynccontextmanager
from typing import Protocol

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from ..preprocess import (
    CLASS_NAMES,
    ImageDecodeError,
    ImageTooLarge,
    decode_image,
    encode_mask_png,
    normalize,
    resize_image,
    resize_mask,
)
from .batcher import BatchResult, Draining, MicroBatcher, QueueFull, RequestTimeout
from .prom import ServerMetrics
from .runtime import OnnxSegmenter
from .settings import Settings

log = logging.getLogger("segprod")


class Runtime(Protocol):
    def load(self) -> None: ...
    def warmup(self, batch_sizes: tuple[int, ...]) -> None: ...
    def infer(self, x: np.ndarray) -> np.ndarray: ...


class BodyTooLarge(Exception):
    pass


class Service:
    def __init__(self, settings: Settings, runtime: Runtime | None = None):
        self.settings = settings
        self.runtime = runtime or OnnxSegmenter(
            settings.model_path,
            settings.image_size,
            settings.intra_op_threads,
            settings.load_delay_s,
        )
        self.state = "loading"  # loading -> warming -> ready -> draining, or failed
        self.started = False
        self.error: str | None = None
        self.batcher = MicroBatcher(
            lambda x: self.runtime.infer(x),
            max_batch=settings.max_batch,
            max_wait_s=settings.max_wait_ms / 1000.0,
            max_queue=settings.max_queue,
            on_batch=self._on_batch,
        )
        self.admitted = 0  # requests decoding, queued or in the running batch
        self.metrics = ServerMetrics(
            queue_depth=lambda: self.batcher.depth, admitted=lambda: self.admitted
        )

    def _on_batch(self, size: int, took: float, waits: list[float]) -> None:
        self.metrics.batch_size.observe(size)
        self.metrics.inference_seconds.observe(took)
        for w in waits:
            self.metrics.queue_wait_seconds.observe(w)

    async def load(self) -> None:
        t0 = time.perf_counter()
        try:
            await asyncio.to_thread(self.runtime.load)
            self.state = "warming"
            sizes = (1,) if self.settings.max_batch == 1 else (1, self.settings.max_batch)
            await asyncio.to_thread(self.runtime.warmup, sizes)
        except Exception as exc:
            self.state = "failed"
            self.error = f"{exc.__class__.__name__}: {exc}"
            log.exception("model load failed")
            return
        took = time.perf_counter() - t0
        self.metrics.model_load_seconds.set(took)
        self.metrics.model_ready.set(1)
        self.started = True
        if self.state == "warming":  # not draining
            self.state = "ready"
        log.info("model ready in %.2f s", took)

    def prepare(self, body: bytes) -> tuple[np.ndarray, int, int]:
        img = decode_image(body, self.settings.max_pixels)
        w, h = img.size
        return normalize(resize_image(img, self.settings.image_size)), w, h

    @staticmethod
    def finish(res: BatchResult, w: int, h: int) -> tuple[bytes, dict]:
        mask = resize_mask(res.output, w, h)
        counts = np.bincount(mask.reshape(-1), minlength=len(CLASS_NAMES))
        fractions = {
            n: round(float(c) / mask.size, 4) for n, c in zip(CLASS_NAMES, counts, strict=True)
        }
        return encode_mask_png(mask), fractions


def _error(status: int, code: str, detail: str, retry_after: int | None = None) -> JSONResponse:
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
    return JSONResponse({"error": code, "detail": detail}, status_code=status, headers=headers)


async def _read_body(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise BodyTooLarge()
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise BodyTooLarge()
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(settings: Settings | None = None, runtime: Runtime | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc: Service = app.state.svc
        svc.batcher.start()
        # Load in the background: startup returns at once, so /livez answers during the load.
        load_task = asyncio.create_task(svc.load(), name="model-load")
        yield
        svc.state = "draining"
        await svc.batcher.stop(settings.drain_timeout_s)
        load_task.cancel()

    app = FastAPI(title="segformer-to-prod", lifespan=lifespan)
    app.state.svc = Service(settings, runtime)

    @app.get("/livez")
    async def livez():
        return {"status": "alive"}

    @app.get("/startupz")
    async def startupz():
        svc: Service = app.state.svc
        if svc.started:
            return {"status": "started"}
        if svc.state == "failed":
            return JSONResponse({"status": "failed", "error": svc.error}, status_code=500)
        return JSONResponse({"status": svc.state}, status_code=503)

    @app.get("/readyz")
    async def readyz():
        svc: Service = app.state.svc
        if svc.state == "ready":
            return {"status": "ready", "queue_depth": svc.batcher.depth}
        return JSONResponse({"status": svc.state}, status_code=503)

    @app.get("/metrics")
    async def metrics():
        return PlainTextResponse(app.state.svc.metrics.registry.render())

    @app.post("/v1/segment")
    async def segment(request: Request, format: str = "json"):
        svc: Service = app.state.svc
        t0 = time.perf_counter()
        resp = await _segment(svc, request, format)
        svc.metrics.requests.inc(str(resp.status_code))
        svc.metrics.request_seconds.observe(time.perf_counter() - t0)
        return resp

    return app


async def _segment(svc: Service, request: Request, fmt: str) -> Response:
    s = svc.settings
    m = svc.metrics
    if fmt not in ("json", "png"):
        return _error(400, "bad_format", "format must be json or png")
    if svc.state != "ready":
        m.rejected.inc("not_ready" if svc.state != "draining" else "draining")
        return _error(503, "not_ready", f"model state is {svc.state}", s.retry_after_s)
    try:
        body = await _read_body(request, s.max_body_bytes)
    except BodyTooLarge:
        return _error(413, "body_too_large", f"limit is {s.max_body_bytes} bytes")
    # Admission control. A request takes a slot before it is decoded and gives it back when
    # its batch has run, so at most max_queue requests are decoding or waiting plus one batch
    # in the model. Checking only the batcher's queue here is not enough: under overload many
    # requests pass that check together, are decoded, and are then refused, which spends the
    # CPU the model needs on work that is thrown away.
    if svc.admitted >= s.max_queue + s.max_batch:
        m.rejected.inc("queue_full")
        return _error(503, "queue_full", "request queue is full", s.retry_after_s)
    svc.admitted += 1
    try:
        res, w, h = await _decode_and_run(svc, body)
    except _Refused as r:
        return r.response
    finally:
        svc.admitted -= 1
    png, fractions = await asyncio.to_thread(svc.finish, res, w, h)
    headers = {
        "X-Batch-Size": str(res.batch_size),
        "X-Queue-Wait-Ms": f"{res.queue_wait_s * 1000:.1f}",
        "X-Inference-Ms": f"{res.inference_s * 1000:.1f}",
    }
    if fmt == "png":
        return Response(png, media_type="image/png", headers=headers)
    return JSONResponse(
        {
            "width": w,
            "height": h,
            "classes": list(CLASS_NAMES),
            "fractions": fractions,
            "mask_png_base64": base64.b64encode(png).decode(),
            "batch_size": res.batch_size,
        },
        headers=headers,
    )


class _Refused(Exception):
    def __init__(self, response: Response):
        self.response = response


async def _decode_and_run(svc: Service, body: bytes) -> tuple[BatchResult, int, int]:
    s, m = svc.settings, svc.metrics
    try:
        x, w, h = await asyncio.to_thread(svc.prepare, body)
    except ImageTooLarge as exc:
        raise _Refused(_error(413, "image_too_large", str(exc))) from None
    except ImageDecodeError as exc:
        raise _Refused(_error(400, "bad_image", str(exc))) from None
    try:
        return await svc.batcher.submit(x, s.request_timeout_s), w, h
    except QueueFull:
        m.rejected.inc("queue_full")
        err = _error(503, "queue_full", "request queue is full", s.retry_after_s)
    except Draining:
        m.rejected.inc("draining")
        err = _error(503, "not_ready", "server is shutting down", s.retry_after_s)
    except RequestTimeout:
        m.rejected.inc("timeout")
        err = _error(504, "timeout", f"no result within {s.request_timeout_s} s")
    except Exception as exc:
        log.exception("inference failed")
        err = _error(500, "inference_failed", exc.__class__.__name__)
    raise _Refused(err)
