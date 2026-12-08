# Serving image: onnxruntime + FastAPI only. No torch, no training code paths are imported.
#
# The model is not baked in by default. Either mount it:
#   docker run -p 8000:8000 -v $PWD/artifacts:/models:ro \
#     -e SEGPROD_MODEL_PATH=/models/segformer_b0_fp32.onnx segformer-to-prod
# or download it at build time from a URL you control:
#   docker build --build-arg MODEL_URL=https://.../segformer_b0_fp32.onnx -t segformer-to-prod .
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install . && rm -rf /root/.cache

ARG MODEL_URL=""
RUN mkdir -p /models && if [ -n "$MODEL_URL" ]; then \
      python -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], '/models/model.onnx')" "$MODEL_URL"; \
    fi

RUN useradd --system --uid 10001 --home /nonexistent --shell /usr/sbin/nologin app
USER 10001

ENV SEGPROD_MODEL_PATH=/models/model.onnx \
    SEGPROD_INTRA_OP_THREADS=2
EXPOSE 8000

# One worker per container: the model, the queue and the batcher are per process, and the
# orchestrator scales by adding replicas.
CMD ["segprod", "serve", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
