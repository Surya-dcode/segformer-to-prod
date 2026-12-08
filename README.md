# segformer-to-prod

This repo takes a semantic segmentation model from fine-tuning to a service that stays up
under load. Export, quantization and serving can each change a model's accuracy or a
service's behaviour without anyone noticing, so the repo records the numbers at each step.

It fine-tunes SegFormer-b0 on the Oxford-IIIT Pet trimaps (background, pet, and the border
band around the pet), exports it to ONNX and checks the export against PyTorch, quantizes it
to INT8, and serves it from a FastAPI app. The app has separate startup, liveness and
readiness probes, a bounded queue and micro-batching.

Every number in this README was measured with the scripts in this repo on one machine: an
Apple M4 (4 performance and 6 efficiency cores) with 16 GiB of RAM, macOS 26, Python 3.11,
torch 2.15 and onnxruntime 1.32. Training and the rows marked MPS ran on the M4 GPU through
PyTorch's MPS backend. Everything else, including the server and the load test clients, ran
on the CPU. The machine was shared with other jobs (see [Limits](#limits)), and each latency
is from a single run.

## The problem

A model that scores well after training still has three steps to go before it is useful. It
has to be exported to something that runs without the training stack, made small and fast
enough for the hardware it will run on, and served by a process that an orchestrator such as
Kubernetes or Azure Container Apps can keep alive. Each step can change the model's accuracy
or the service's behaviour without anyone noticing, so each one needs a number.

The serving step has a failure that is easy to build by accident. A first version of a model
server often has one `/health` endpoint, and to make it "real" the health check runs a small
inference. The same endpoint is then used as the liveness probe. Two things go wrong:

1. **During startup.** Loading the model and running the first inference takes, say, 60
   seconds. The liveness probe starts after a fixed delay, gets no answer within its timeout
   a few times in a row, and the orchestrator kills the container before the model has
   finished loading. The new container starts the same 60 second load and is killed the same
   way.
2. **Under load.** When traffic is high, the probe's inference waits in the same queue as
   user requests, or competes with them for the same CPU, and takes longer than the probe's
   1 or 2 second timeout. After three misses the orchestrator restarts a container that was
   working, just busy. Its traffic moves to the other replicas, which get busier, and their
   probes start timing out too. Each restart pays for the model load again. The service ends
   up restarting several times an hour, at the busiest times.

A related failure is an unbounded request queue. When requests arrive faster than the model
can process them, each waiting request holds its decoded image in memory. The queue grows
until clients time out (so the work done for them is wasted) or the container runs out of
memory and is killed.

## The design

### 1. Train

`segprod train --config configs/b0_pets_256.yaml` fine-tunes `nvidia/mit-b0` (the
ImageNet-pretrained SegFormer-b0 encoder; 3.7M parameters with the head) with a new 3-class
decode head.

- **Data.** `segprod prepare-data` downloads the two official archives, checks them against
  the official md5 sums, resizes every image to 256 x 256 with the same Pillow call the server
  uses, and writes each split as memory-mapped `.npy` arrays. The 3,680 `trainval` images are
  split 90/10 with a fixed seed into train (3,312) and val (368). The official `test` split
  (3,669) is only scored by `segprod bench` after training and is never used for a decision.
- **Config.** Settings live in one YAML file, and unknown keys are an error. `--set key=value`
  overrides a key.
- **Device.** CUDA, then MPS, then CPU. fp16 autocast with a gradient scaler is available on
  CUDA and MPS (`amp: true`). On the M4 it did not help: in two-epoch runs on 640 images the
  second epoch ran at 34.7 img/s with fp16 and 33.8 img/s with fp32, the fp16 first epoch was
  slower (20.6 against 34.9 img/s), and MPS memory was 3.46 GB against 2.91 GB. The config
  leaves it off.
- **Training.** AdamW, learning rate 2e-4 for the encoder and 10x that for the head, 100
  warm-up steps then linear decay, batch 16, random flip and random scale crop, 20 epochs.
- **Checkpointing.** After each epoch the model is scored on val and saved to
  `runs/<name>/best` when val mIoU improves. Every 50 steps and every epoch is appended to
  `runs/<name>/log.jsonl` (copied to [results/train/log.jsonl](results/train/log.jsonl)).
- **Metric.** IoU per class is TP / (TP + FP + FN), with the counts summed over every pixel of
  the split. mIoU is the mean over the three classes. The same `evaluate()` scores PyTorch,
  ONNX and quantized models on the same pixels.

### 2. Export and check parity

`segprod export` wraps the model so the graph includes the upsample from SegFormer's 1/4
resolution logits back to the input size, then exports it with `torch.onnx.export` (the
dynamo exporter, opset 18) with a dynamic batch axis. It then checks:

- the max and mean absolute difference of the logits between PyTorch (CPU, fp32) and
  onnxruntime at batch 1 and batch 8, and the share of pixels whose predicted class differs;
- val mIoU from both runtimes, which must agree within 0.001.

The command fails if either check fails.

### 3. Quantize

`segprod quantize` writes two INT8 models with onnxruntime's quantization tools:

- **dynamic**: int8 weights, with activation scales computed on every call, so it needs no
  calibration data.
- **static**: int8 weights (per channel) and activations, QDQ format, with activation scales
  fixed from 128 calibration images taken from the train split.

`segprod bench` then scores every variant on val and test and times it at batch 1 and 8.

### 4. Serve

`segprod serve` runs a FastAPI app on onnxruntime. The serving install does not include
torch: `pip install .` pulls numpy, Pillow, onnxruntime, FastAPI and uvicorn, which come to
179 MB as a virtualenv.

**Background load and three probes.** The app starts listening at once, loads the model in a
background task, and then runs a warm-up inference at batch 1 (and at the max batch size if
batching is on).

| probe | answers | used for |
|---|---|---|
| `GET /livez` | 200 whenever the event loop runs. Never touches the model or the queue. | liveness: restart only a process that cannot answer at all |
| `GET /startupz` | 503 while loading or warming up, 200 once both have finished (and from then on), 500 if the load failed | startup: hold off the other probes until the model is ready |
| `GET /readyz` | 200 only when loaded, warmed up and not shutting down, 503 otherwise | readiness: send traffic here or not |

With this split, a slow load fails only the startup probe, which has its own long budget, and
a busy server fails no probe: `/livez` is answered by the event loop while inference runs in
a separate thread. A failed load returns 500 from `/startupz`, so the orchestrator restarts the
container once the startup budget is used up.

**Bounded queue and admission.** A request takes a slot before its image is decoded and gives
it back when its batch has run. At most `max_queue` requests can be decoding or waiting, plus
one batch in the model. When there is no slot the server answers `503` with `Retry-After`
without decoding anything, so its memory stays bounded however many clients connect.

**Micro-batching.** One worker takes the oldest waiting request and waits until either
`max_batch` requests are queued or `max_wait_ms` has passed since that request arrived, then
runs them as one batch on a single inference thread. A lone request waits at most
`max_wait_ms`. Each caller gets back the output row that matches its input. Batching is off by
default (`max_batch=1`), because on this CPU it lowered throughput for this model; see the
results.

**Timeouts.** Each request has a deadline (`request_timeout_s`) covering the queue wait and the
model run. A request past its deadline gets `504`, is taken out of the queue, and is skipped if
its batch has not started.

**Input validation.** The body size is checked from `Content-Length` and again while reading
(`413`). The pixel count is read from the image header before decoding, so a small file that
claims to be 50,000 x 50,000 is rejected without allocating it (`413`). Bytes that are not an
image, truncated images and empty bodies get `400`. None of these reach the model.

**Metrics.** `GET /metrics` returns Prometheus text format: histograms of request latency,
queue wait, per-batch inference time and batch size; gauges for queue depth, admitted requests
and model readiness; counters of requests by status code and of rejections by reason.

| method and path | what it does |
|---|---|
| `POST /v1/segment` | body = image bytes (JPEG, PNG, anything Pillow reads). `?format=json` (default) returns size, class fractions and the mask as a base64 PNG; `?format=png` returns the mask PNG (pixel value = class id). Headers `X-Batch-Size`, `X-Queue-Wait-Ms`, `X-Inference-Ms`. |
| `GET /livez`, `/startupz`, `/readyz` | probes, as above |
| `GET /metrics` | Prometheus text format |

| status | `error` | when |
|---|---|---|
| 400 | `bad_image`, `bad_format` | not an image, truncated, empty, or an unknown `format` |
| 413 | `body_too_large`, `image_too_large` | over `max_body_bytes`, or over `max_pixels` |
| 503 | `queue_full` | no admission slot; has `Retry-After` |
| 503 | `not_ready` | loading, warming up, failed or shutting down; has `Retry-After` |
| 504 | `timeout` | no result within `request_timeout_s` |
| 500 | `inference_failed` | the model raised |

Settings come from `SEGPROD_*` environment variables, for example `SEGPROD_MAX_QUEUE=64`. See
[src/segprod/serve/settings.py](src/segprod/serve/settings.py) for the full list and defaults.

### 5. Container and probe config

The [Dockerfile](Dockerfile) builds a `python:3.11-slim` image with the serving install only,
running as a non-root user. The model is mounted at run time or downloaded at build time from
a URL passed as `MODEL_URL`. [deploy/kubernetes.yaml](deploy/kubernetes.yaml) and
[deploy/containerapp-probes.yaml](deploy/containerapp-probes.yaml) hold the probe settings:

```yaml
startupProbe:            # 24 x 5 s = up to 120 s for load + warm-up
  httpGet: {path: /startupz, port: 8000}
  periodSeconds: 5
  failureThreshold: 24
  timeoutSeconds: 2
livenessProbe:           # only checked after startup succeeds
  httpGet: {path: /livez, port: 8000}
  periodSeconds: 10
  failureThreshold: 3
  timeoutSeconds: 2
readinessProbe:
  httpGet: {path: /readyz, port: 8000}
  periodSeconds: 5
  failureThreshold: 2
  timeoutSeconds: 2
```

Readiness does not turn off when the queue is full. If it did, every replica in a burst would
leave the load balancer at about the same time and the rest would get all the traffic.
Per-request 503s shed the excess traffic without that side effect.

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[train,export,dev,loadtest]"

segprod prepare-data                             # 811 MB download; took 76 s here
segprod train --config configs/b0_pets_256.yaml  # 38 min on the M4 GPU
segprod export                                   # artifacts/segformer_b0_fp32.onnx + parity report
segprod quantize                                 # int8 dynamic and static
segprod bench                                    # results/bench.json and results/bench.md

segprod serve --model artifacts/segformer_b0_fp32.onnx
```

In another shell:

```bash
curl -s localhost:8000/readyz
curl -s --data-binary @data/raw/oxford-iiit-pet/images/Abyssinian_1.jpg localhost:8000/v1/segment
# {"width":600,"height":400,"classes":["background","pet","border"],
#  "fractions":{"background":0.8249,"pet":0.0931,"border":0.0821},"mask_png_base64":"iVBORw0...","batch_size":1}
curl -s --data-binary @some.jpg "localhost:8000/v1/segment?format=png" -o mask.png
curl -s localhost:8000/metrics
```

The dataset, checkpoints and exported models are not in the repo. `prepare-data` fetches the
images, by default from a byte-identical copy on the Hugging Face Hub because the official
server was sending under 100 kB/s while this was built. `--source official` uses the original
URLs. Either way the archives are checked against the official md5 sums. `train` fetches the
`nvidia/mit-b0` weights from the Hugging Face Hub. Neither needs a login.

The serving benchmarks start their own servers on port 8765 and stop them when done:

```bash
python scripts/serving_bench.py probes     # probe answers during a slow (simulated) load
python scripts/serving_bench.py batching   # batching on vs off at 1, 4, 16 and 64 clients
python scripts/serving_bench.py overload   # 128 clients against a small and a huge queue
python scripts/loadtest.py --url http://127.0.0.1:8000 --concurrency 1,8,32   # any server
```

## Results

The raw output of every run is in [results/](results/).

### Training

20 epochs took 38.0 minutes of training plus 2 minutes of val scoring on the M4 GPU, in fp32.
Throughput was 27 to 48 img/s in most epochs, depending on what else the machine was doing.
Epoch 4 took 482 s instead of about 100 because other jobs had the load average above 50. The
best val mIoU came at epoch 19. Full table: [results/train/train.md](results/train/train.md).

| epoch | train loss | val mIoU | background | pet | border |
|---|---|---|---|---|---|
| 1 | 0.3405 | 0.7576 | 0.9223 | 0.8529 | 0.4977 |
| 2 | 0.2352 | 0.7752 | 0.9310 | 0.8713 | 0.5233 |
| 5 | 0.1955 | 0.7854 | 0.9344 | 0.8747 | 0.5469 |
| 10 | 0.1704 | 0.7925 | 0.9376 | 0.8808 | 0.5590 |
| 15 | 0.1501 | 0.8015 | 0.9425 | 0.8901 | 0.5720 |
| **19 (best)** | 0.1450 | **0.8034** | 0.9430 | 0.8918 | 0.5754 |
| 20 | 0.1438 | 0.8025 | 0.9432 | 0.8906 | 0.5736 |

The border class is the hard one. It is a band a few pixels wide along the pet's outline, so
most of its pixels sit next to a pixel of another class.

### Export parity

From [results/segformer_b0_fp32.parity.json](results/segformer_b0_fp32.parity.json), PyTorch
CPU fp32 against onnxruntime CPU on val images:

| check | batch 1 | batch 8 |
|---|---|---|
| max abs logit difference | 1.34e-5 | 1.53e-5 |
| mean abs logit difference | 1.30e-6 | 1.41e-6 |
| pixels with a different class | 0 | 0 |

Val mIoU was 0.803364 from both (difference 1.5e-8).

### Size, accuracy and latency

These numbers come from `segprod bench` ([results/bench.md](results/bench.md)). Latency is
the model alone: a
normalized 256 x 256 float32 batch in host memory to logits back in host memory, so the MPS
rows include the copies to and from the GPU. onnxruntime and torch CPU used 4 threads. Batch 1
is 100 runs and batch 8 is 50, after 10 warm-up runs. The 1-minute load average was 4.7 to 5.9
during these runs.

| variant | device | size MB | val mIoU | test mIoU | b1 p50 ms | b1 p95 ms | b8 p50 ms | b8 p95 ms | b8 ms / image |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch fp32 | CPU | 14.9 | 0.8034 | 0.8144 | 83.2 | 95.5 | 520.3 | 531.4 | 65.0 |
| PyTorch fp32 | MPS | 14.9 | 0.8034 | 0.8144 | 6.8 | 10.1 | 38.2 | 40.0 | 4.8 |
| PyTorch fp16 | MPS | 7.5 | 0.8033 | 0.8143 | 6.2 | 9.4 | 34.7 | 36.3 | 4.3 |
| ONNX fp32 | CPU | 16.4 | 0.8034 | 0.8144 | 11.6 | 14.2 | 127.1 | 135.7 | 15.9 |
| ONNX int8 dynamic | CPU | 5.1 | 0.8031 | 0.8141 | 16.3 | 17.7 | 134.6 | 148.3 | 16.8 |
| ONNX int8 static | CPU | 4.2 | 0.7995 | 0.8093 | 12.2 | 13.5 | 94.1 | 99.2 | 11.8 |

What the table shows:

- On the CPU, onnxruntime ran the same fp32 model 7 times faster than PyTorch at batch 1
  (11.6 against 83.2 ms), with identical mIoU.
- Dynamic INT8 cut the file to a third and lost 0.0003 mIoU, but it was slower than fp32 at
  both batch sizes on this CPU.
- Static INT8 was the smallest (a quarter of fp32) and the fastest at batch 8 (11.8 ms per
  image against 15.9), at a cost of 0.004 val mIoU and 0.005 test mIoU. Most of the loss is in
  the border class (test IoU 0.6101 down to 0.6001).
- For the fp32 ONNX model, a batch of 8 cost more per image than 8 single runs (15.9 against
  11.6 ms). That explains the batching result below.
- fp16 on MPS was about 9% faster than fp32 and matched its mIoU to the third decimal.

Test mIoU is higher than val mIoU for every variant (0.8144 against 0.8034). The difference is
all in the border class (0.61 against 0.58).

### Startup probes

`serving_bench.py probes` starts the server with `SEGPROD_LOAD_DELAY_S=15`, which sleeps 15 s
inside the model load to stand in for a slow load, and polls each endpoint about once a second.
Each call opens a new connection from a Python client, which accounts for most of the
measured time.

| t (s) | `/livez` | `/livez` ms | `/startupz` | `/readyz` | `POST /v1/segment` |
|---|---|---|---|---|---|
| 0.0 | no answer (process starting) | | no answer | no answer | no answer |
| 1.0 to 14.6 (15 polls) | 200 | 6.5 to 18.5 | 503 | 503 | 503 `not_ready` |
| 15.6 to 21.0 (6 polls) | 200 | 7.0 to 12.2 | 200 | 200 | 200 |

Liveness passed for the whole load, so a liveness probe would not have restarted the
container, while the startup and readiness probes kept traffic away until the model was warm.
The real load plus warm-up of the fp32 ONNX file took 0.22 s (`segprod_model_load_seconds`).

### Batching on vs off

Setup for `serving_bench.py batching`: fp32 ONNX, 4 onnxruntime threads, closed-loop clients each with
one request in flight, 15 s per level, real JPEGs from the val split (most are around
500 x 375). Latency is end to end: upload, decode, resize, inference, mask resize and PNG
encode. "On" is `max_batch=8, max_wait_ms=10`.

| clients | on: req/s | on: p50 / p95 / p99 ms | mean batch | off: req/s | off: p50 / p95 / p99 ms |
|---|---|---|---|---|---|
| 1 | 36.4 | 27.4 / 29.2 / 30.7 | 1.0 | 64.3 | 15.4 / 17.7 / 20.9 |
| 4 | 53.3 | 74.3 / 79.3 / 85.7 | 4.0 | 86.6 | 45.7 / 49.2 / 53.2 |
| 16 | 66.9 | 235.8 / 248.1 / 307.6 | 8.0 | 85.9 | 183.8 / 197.3 / 214.0 |
| 64 | 65.8 | 973.6 / 993.5 / 1002.4 | 8.0 | 86.4 | 736.3 / 750.3 / 752.7 |

Batching lost at every level here. With one client, every request paid the full 10 ms wait for
a batch that never filled. With more clients the batches filled, but a batch of 8 costs more
per image than 8 single runs on this CPU (see the latency table), so throughput topped out at
67 req/s against 86. That is why `max_batch` defaults to 1. Where a batch costs much less per
image than single runs, as is common on GPUs, the result could go the other way. That was not
measured here, so measure it before turning batching on. `/livez` stayed at 1.2 to 1.7 ms p50 (53 ms
at worst) through all of these runs.

### Overload: a small queue vs a huge one

Setup for `serving_bench.py overload`: 128 clients against a server that does about 67 req/s
(`max_batch=8`), 15 s, request timeout 5 s. Clients that get 503 wait for `Retry-After` (1 s).

| | max_queue=16 | max_queue=1024 |
|---|---|---|
| 200 responses | 1,024 | 1,128 |
| 503 responses | 1,560 | 0 |
| throughput (req/s) | 66.6 | 67.0 |
| accepted p50 / p95 / p99 ms | 354 / 389 / 441 | 1,897 / 1,959 / 1,977 |
| 503 answered in (p50 ms) | 4.2 | |
| `/livez` p50 / max ms | 2.4 / 69 | 1.8 / 102 |

Throughput is the same, because the model is the bottleneck either way. With the small queue
an accepted request waited about 0.4 s, and every other request got a 503 in 4 ms that it
could retry (against another replica, in a real deployment). With the large queue every request
waited about 1.9 s. That wait grows with the number of clients: at 67 req/s, about 340 clients
would push it past the 5 s timeout, and each waiting request holds a decoded image in memory.

A first version of the load test ran all 128 clients in one Python process. Its event loop
fell 90 to 200 ms behind, and it reported a 7 s p99 while the server's own latency histogram
had every request under 0.5 s and an outside `curl` to `/livez` answered in under 1 ms. The
load test now spreads the clients over 4 processes.

### Memory

| step | peak |
|---|---|
| training (MPS, batch 16) | 872 MB RSS; 3.7 GB peak footprint including GPU memory (`/usr/bin/time -l`) |
| export and parity check (CPU) | 2.4 GB RSS |
| static quantization (128 calibration images) | 3.1 GB RSS |
| `segprod bench` | 4.1 GB RSS (includes the memory-mapped test split) |
| server, batching off | 178 MB after warm-up, 339 MB after 64 clients for 8 s |
| server, batching on (8) | 496 MB after warm-up, 999 MB after 64 clients for 8 s |

## Running tests

```bash
pip install -e ".[dev,train,export]"
ruff check .
ruff format --check .
pytest
```

There are 53 tests, and they take 6 s on the M4 when the machine is otherwise quiet. No test
trains, downloads anything or opens a network socket. They cover:

- preprocessing: normalization layout and values, argmax, grayscale, RGBA and palette input,
  empty, garbage and truncated bytes, the pixel limit checked from the header,
  nearest-neighbour mask resize, PNG round trip, trimap mapping
- mIoU against hand-computed cases, ignored pixels, absent classes, and counts summed over a
  split rather than averaged per image
- ONNX export of a tiny randomly initialised SegFormer: dynamic batch axis, logits within 1e-4
  of PyTorch at batch 1 and 5, the same mIoU through both runtimes, and a dynamic INT8 model
  that runs and is smaller
- the batcher: each caller gets its own row, arrival order, batches never over `max_batch`, a
  full batch does not wait, a lone request waits about `max_wait`, late arrivals within the
  wait share a batch, queue full, a timed-out request is removed and never reaches the model,
  a model error reaches every caller and the worker survives, drain on shutdown
- the server, with a fake runtime whose load, warm-up and inference the test can hold open:
  `/livez` answers during the load while `/startupz` and `/readyz` do not, not ready until
  warm-up has run, `/livez` never calls the model and stays fast while inference is stuck, a
  failed load fails startup but not liveness, queue full returns 503 with `Retry-After`,
  refused requests are never decoded, timeout returns 504, bad inputs return 400 or 413 and
  never reach the model, shutdown marks the server not ready
- end to end through a real onnxruntime session on a hand-built 1x1 conv ONNX model whose
  output can be worked out by hand, plus the `/metrics` output

## Limits

- **Shared, noisy machine.** Other jobs ran on the same Mac the whole time. During training the
  load average went above 50 for a while, and epoch 4 took 4 to 5 times longer than the
  others. The benchmarks ran when the load average was between 2.7 and 5.9, and each
  results file records it. The latencies are for an M4's CPU and GPU; an x86 server, and its INT8 speed in
  particular, will differ.
- **One training run, one seed.** The seed fixes the split, the data order, the augmentation
  and the new head's initial weights, but there is no estimate of run-to-run variance, and MPS
  kernels are not guaranteed to be deterministic.
- **Images are squashed to 256 x 256.** Aspect ratio is not kept, in training or in serving.
  The mask is resized back to the original size with nearest neighbour.
- **The Docker image was not built here.** The Docker daemon was not running on this machine,
  so the Dockerfile is untested. The serving install on its own (no torch) was installed and
  imported in a clean virtualenv.
- **One process per container.** The queue, batcher and metrics are per process. Run one
  uvicorn worker per container and scale with replicas.
- **No auth, TLS or per-client rate limits.** Put the service behind something that does those.
- **CPU serving only.** The server uses onnxruntime's CPU provider. Batching on a GPU was not
  measured.

## Layout

```
configs/b0_pets_256.yaml   training config used for the results
src/segprod/
  data.py                  download (md5 checked), resize, memory-mapped splits
  preprocess.py            decode, resize, normalize, argmax, mask PNG (numpy and Pillow only)
  metrics.py               confusion matrix, IoU, mIoU
  model.py                 SegFormer construction, upsampled-logits wrapper for export
  train.py                 training loop, checkpoint on val mIoU, JSON-lines log
  export.py                ONNX export and parity check
  quantize.py              dynamic and static INT8
  evaluate.py              one scoring function for every runtime
  bench.py                 size, mIoU and latency table
  serve/
    app.py                 FastAPI app, probes, admission, validation
    batcher.py             bounded queue and micro-batching
    runtime.py             onnxruntime session
    prom.py                Prometheus text format
    settings.py            SEGPROD_* settings
  cli.py                   the segprod command
scripts/
  loadtest.py              asyncio + httpx closed-loop load test
  serving_bench.py         probes, batching and overload scenarios
  train_table.py           per-epoch markdown table from log.jsonl
deploy/                    Kubernetes and Container Apps probe config
results/                   raw output of the runs quoted above
tests/
```

## Data and weights

- **Oxford-IIIT Pet** (Parkhi, Vedaldi, Zisserman and Jawahar, CVPR 2012), from the Visual
  Geometry Group, University of Oxford, under CC BY-SA 4.0. `prepare-data` downloads it; it is
  not redistributed here.
- **`nvidia/mit-b0`** on the Hugging Face Hub. Its model card points to the
  [NVIDIA Source Code License for SegFormer](https://github.com/NVlabs/SegFormer/blob/master/LICENSE),
  which allows non-commercial use only, and a model fine-tuned from it carries that
  restriction. Read the license before using a model trained here for anything else.

## License

MIT for the code in this repo. See [LICENSE](LICENSE).
