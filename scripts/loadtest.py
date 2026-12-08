"""Closed-loop load test for the segment endpoint (asyncio + httpx).

Each of C workers sends a request, waits for the answer, and sends the next one, for a fixed
duration. A worker that gets 503 waits for the Retry-After the server sent before trying
again. While that runs, a separate task calls /livez every 100 ms and records how long it
took.

The workers are spread over several client processes (--procs). One Python process running
128 httpx clients can become the bottleneck itself: in a test run its event loop fell 90 to
200 ms behind, which showed up as request latency the server never saw.

    python scripts/loadtest.py --url http://127.0.0.1:8000 --concurrency 1,8,32 --duration 20
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
import numpy as np


def load_images(folder: str, ids_file: str | None, n: int) -> list[bytes]:
    folder = Path(folder)
    if ids_file:
        names = [f"{i}.jpg" for i in Path(ids_file).read_text().split()][:n]
        paths = [folder / name for name in names]
    else:
        paths = sorted(folder.glob("*.jpg"))[:n]
    return [p.read_bytes() for p in paths]


def pct(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


async def run_clients(
    url: str, images: list[bytes], concurrency: int, duration: float, probe: bool = True
) -> dict:
    """Run the workers in this process and return the raw samples (seconds)."""
    raw = {"ok": [], "rejected": [], "codes": Counter(), "batch": Counter(), "livez": []}
    stop_at = time.perf_counter() + duration
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)

    async with httpx.AsyncClient(base_url=url, timeout=30.0, limits=limits) as client:

        async def worker(k: int) -> None:
            i = k
            while time.perf_counter() < stop_at:
                body = images[i % len(images)]
                i += concurrency
                t = time.perf_counter()
                try:
                    r = await client.post(
                        "/v1/segment",
                        content=body,
                        params={"format": "png"},
                        headers={"content-type": "image/jpeg"},
                    )
                    code = r.status_code
                except httpx.HTTPError as exc:
                    code = exc.__class__.__name__
                took = time.perf_counter() - t
                raw["codes"][str(code)] += 1
                if code == 200:
                    raw["ok"].append(took)
                    raw["batch"][r.headers.get("x-batch-size", "0")] += 1
                else:
                    raw["rejected"].append(took)
                    if code == 503:
                        await asyncio.sleep(float(r.headers.get("retry-after", 1)))

        async def livez() -> None:
            while time.perf_counter() < stop_at:
                t = time.perf_counter()
                r = await client.get("/livez")
                if r.status_code == 200:
                    raw["livez"].append(time.perf_counter() - t)
                await asyncio.sleep(0.1)

        t0 = time.perf_counter()
        tasks = [worker(k) for k in range(concurrency)] + ([livez()] if probe else [])
        await asyncio.gather(*tasks)
        raw["seconds"] = time.perf_counter() - t0
    return raw


def summarize(raws: list[dict], concurrency: int, procs: int) -> dict:
    ok = [v * 1000 for r in raws for v in r["ok"]]
    rejected = [v * 1000 for r in raws for v in r["rejected"]]
    livez = [v * 1000 for r in raws for v in r["livez"]]
    codes, batch = Counter(), Counter()
    for r in raws:
        codes.update(r["codes"])
        batch.update({int(k): v for k, v in r["batch"].items()})
    seconds = max(r["seconds"] for r in raws)
    n_batched = sum(batch.values())
    return {
        "concurrency": concurrency,
        "client_procs": procs,
        "seconds": round(seconds, 1),
        "ok": len(ok),
        "codes": dict(sorted(codes.items())),
        "throughput_rps": round(len(ok) / seconds, 1),
        "p50_ms": pct(ok, 50),
        "p95_ms": pct(ok, 95),
        "p99_ms": pct(ok, 99),
        "rejected_p50_ms": pct(rejected, 50),
        "mean_batch_size": (
            round(sum(k * v for k, v in batch.items()) / n_batched, 2) if n_batched else None
        ),
        "livez_p50_ms": pct(livez, 50),
        "livez_max_ms": max(livez) if livez else None,
        "livez_checks": len(livez),
        "load_avg_1m": round(os.getloadavg()[0], 1),
    }


def run_level(
    url: str,
    concurrency: int,
    duration: float,
    images: str = "data/raw/oxford-iiit-pet/images",
    ids: str | None = "data/pets_256/val_ids.txt",
    procs: int = 4,
) -> dict:
    """Run `concurrency` workers split over up to `procs` client processes."""
    procs = max(1, min(procs, concurrency))
    shares = [concurrency // procs + (1 if i < concurrency % procs else 0) for i in range(procs)]
    children = []
    for i, share in enumerate(shares):
        cmd = [sys.executable, __file__, "--child", "--url", url, "--images", images]
        cmd += ["--concurrency", str(share), "--duration", str(duration)]
        if ids:
            cmd += ["--ids", ids]
        if i > 0:
            cmd.append("--no-probe")
        children.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True))
    raws = []
    for child in children:
        out, _ = child.communicate()
        if child.returncode != 0:
            raise RuntimeError(f"client process {child.pid} failed")
        raws.append(json.loads(out))
    return summarize(raws, concurrency, procs)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--images", default="data/raw/oxford-iiit-pet/images")
    p.add_argument("--ids", default="data/pets_256/val_ids.txt")
    p.add_argument("--concurrency", default="1,8,32")
    p.add_argument("--duration", type=float, default=20.0)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--out", default=None)
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--no-probe", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()

    if a.child:
        images = load_images(a.images, a.ids, 64)
        raw = asyncio.run(
            run_clients(a.url, images, int(a.concurrency), a.duration, not a.no_probe)
        )
        print(json.dumps(raw))
        return

    results = []
    for c in [int(x) for x in a.concurrency.split(",")]:
        res = run_level(a.url, c, a.duration, a.images, a.ids, a.procs)
        print(json.dumps(res), flush=True)
        results.append(res)
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
