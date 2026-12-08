"""ONNX export and quantization on a tiny randomly initialised SegFormer (no download)."""

import numpy as np
import pytest
from conftest import FakeArrays

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("onnxscript")

from segprod.evaluate import evaluate, onnx_predictor, torch_predictor  # noqa: E402
from segprod.export import compare_logits, export_onnx, ort_session  # noqa: E402
from segprod.model import UpsampledLogits, build_model  # noqa: E402
from segprod.preprocess import normalize  # noqa: E402
from segprod.quantize import quantize_dynamic_model  # noqa: E402

SIZE = 64


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    module = UpsampledLogits(build_model(None)).eval()
    path = export_onnx(module, tmp_path_factory.mktemp("onnx") / "tiny_segformer.onnx", SIZE)
    return module, path


def test_output_is_full_resolution_logits(exported):
    module, _ = exported
    with torch.inference_mode():
        out = module(torch.randn(2, 3, SIZE, SIZE))
    assert out.shape == (2, 3, SIZE, SIZE)


def test_batch_axis_is_dynamic(exported):
    _, path = exported
    sess = ort_session(path, threads=1)
    assert sess.get_inputs()[0].shape[0] == "batch"
    assert list(sess.get_inputs()[0].shape[1:]) == [3, SIZE, SIZE]
    for n in (1, 3, 8):
        x = np.random.default_rng(n).standard_normal((n, 3, SIZE, SIZE)).astype(np.float32)
        assert sess.run(None, {"pixel_values": x})[0].shape == (n, 3, SIZE, SIZE)


@pytest.mark.parametrize("batch", [1, 5])
def test_logits_match_pytorch(exported, batch):
    module, path = exported
    x = np.random.default_rng(batch).standard_normal((batch, 3, SIZE, SIZE)).astype(np.float32)
    r = compare_logits(module, ort_session(path, threads=1), x)
    assert r["max_abs_diff"] < 1e-4
    assert r["argmax_mismatch_frac"] < 1e-3


def test_miou_is_the_same_through_both_runtimes(exported):
    module, path = exported
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(12, SIZE, SIZE, 3), dtype=np.uint8)
    # labels from the torch model itself plus noise, so the mIoU is somewhere in the middle
    with torch.inference_mode():
        ref = module(torch.from_numpy(normalize(images))).argmax(1).numpy().astype(np.uint8)
    noise = rng.random(ref.shape) < 0.3
    labels = np.where(noise, rng.integers(0, 3, ref.shape), ref).astype(np.uint8)
    arrays = FakeArrays(images, labels)
    a = evaluate(torch_predictor(module, torch.device("cpu")), arrays, batch_size=5)
    b = evaluate(onnx_predictor(ort_session(path, threads=1)), arrays, batch_size=5)
    assert 0.2 < a["miou"] < 1.0
    assert abs(a["miou"] - b["miou"]) < 1e-3


def test_dynamic_int8_model_runs_and_is_smaller(exported, tmp_path):
    _, path = exported
    q = quantize_dynamic_model(path, tmp_path / "tiny_int8.onnx")
    sess = ort_session(q, threads=1)
    x = np.zeros((2, 3, SIZE, SIZE), dtype=np.float32)
    assert sess.run(None, {"pixel_values": x})[0].shape == (2, 3, SIZE, SIZE)
    assert q.stat().st_size < path.stat().st_size
