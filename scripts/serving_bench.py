"""Start the server as a subprocess with different settings and measure it.

    python scripts/serving_bench.py probes     # probe answers during a slow (simulated) load
    python scripts/serving_bench.py batching   # batching on vs off at several concurrencies
    python scripts/serving_bench.py overload   # small vs huge queue with more clients than capacity

Each server is started with its PID recorded and is terminated by that PID when the scenario
ends. Results go to results/*.json and a markdown table is printed.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from loadtest import load_images, run_level  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PORT = 8765
URL = f"http://127.0.0.1:{PORT}"


@contextmanager
def server(env: dict, wait_ready: bool = True):
    full_env = {**os.environ, **{k: str(v) for k, v in env.items()}}
    cmd = [
        sys.executable,
        "-m",
        "segprod.cli",
        "serve",
        "--port",
        str(PORT),
        "--log-level",
        "warning",
    ]
    proc = subprocess.Popen(cmd, cwd=ROOT, env=full_env)
    print(f"server pid {proc.pid} env {env}", flush=True)
    try:
        if wait_ready:
            deadline = time.time() + 120
            while time.time() < deadline:
                try:
                    if httpx.get(f"{URL}/readyz", timeout=1).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("server did not become ready")
        yield proc
    finally:
        os.kill(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait()
        print(f"server pid {proc.pid} stopped", flush=True)


def probes(a) -> dict:
    """Simulate a model load that takes load_delay seconds and poll all three probes."""
    rows = []
    t_start = time.time()
    with server({"SEGPROD_LOAD_DELAY_S": a.load_delay, "SEGPROD_MODEL_PATH": a.model}, False):
        while time.time() - t_start < a.load_delay + 6:
            row = {"t": round(time.time() - t_start, 1)}
            for name in ("livez", "startupz", "readyz"):
                t = time.perf_counter()
                try:
                    r = httpx.get(f"{URL}/{name}", timeout=1)
                    row[name] = r.status_code
                except httpx.HTTPError:
                    row[name] = "no answer"
                row[f"{name}_ms"] = round((time.perf_counter() - t) * 1000, 1)
            try:
                body = load_images(a.images, a.ids, 1)[0]
                r = httpx.post(f"{URL}/v1/segment", content=body, timeout=5)
                row["segment"] = r.status_code
            except httpx.HTTPError:
                row["segment"] = "no answer"
            rows.append(row)
            print(json.dumps(row), flush=True)
            time.sleep(1.0)
    return {"load_delay_s": a.load_delay, "rows": rows}


def batching(a) -> dict:
    out = {}
    levels = [int(c) for c in a.concurrency.split(",")]
    for label, max_batch in (("batching on", 8), ("batching off", 1)):
        env = {
            "SEGPROD_MODEL_PATH": a.model,
            "SEGPROD_MAX_BATCH": max_batch,
            "SEGPROD_MAX_WAIT_MS": a.max_wait_ms,
            "SEGPROD_MAX_QUEUE": 256,
            "SEGPROD_INTRA_OP_THREADS": a.threads,
        }
        with server(env):
            res = []
            for c in levels:
                r = run_level(URL, c, a.duration, a.images, a.ids, a.procs)
                print(label, json.dumps(r), flush=True)
                res.append(r)
            out[label] = {"env": env, "levels": res}
    return out


def overload(a) -> dict:
    out = {}
    for label, max_queue in (("max_queue=16", 16), ("max_queue=1024", 1024)):
        env = {
            "SEGPROD_MODEL_PATH": a.model,
            "SEGPROD_MAX_BATCH": 8,
            "SEGPROD_MAX_WAIT_MS": a.max_wait_ms,
            "SEGPROD_MAX_QUEUE": max_queue,
            "SEGPROD_REQUEST_TIMEOUT_S": a.timeout,
            "SEGPROD_INTRA_OP_THREADS": a.threads,
        }
        with server(env):
            r = run_level(URL, a.clients, a.duration, a.images, a.ids, a.procs)
            print(label, json.dumps(r), flush=True)
            out[label] = {"env": env, "result": r}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("scenario", choices=["probes", "batching", "overload"])
    p.add_argument("--model", default="artifacts/segformer_b0_fp32.onnx")
    p.add_argument("--images", default="data/raw/oxford-iiit-pet/images")
    p.add_argument("--ids", default="data/pets_256/val_ids.txt")
    p.add_argument("--concurrency", default="1,4,16,64")
    p.add_argument("--duration", type=float, default=15.0)
    p.add_argument("--max-wait-ms", type=float, default=10.0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--clients", type=int, default=128)
    p.add_argument("--timeout", type=float, default=5.0)
    p.add_argument("--load-delay", type=float, default=15.0)
    p.add_argument("--procs", type=int, default=4, help="client processes")
    a = p.parse_args()
    result = {"probes": probes, "batching": batching, "overload": overload}[a.scenario](a)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/serving_{a.scenario}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
