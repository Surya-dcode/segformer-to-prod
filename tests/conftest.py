import io

import numpy as np
import pytest
from PIL import Image

TINY_SIZE = 32


def make_tiny_onnx(path, size: int = TINY_SIZE) -> None:
    """A 1x1 conv from 3 input channels to 3 class logits, with a dynamic batch axis.

    The weights are the identity, so the predicted class of a pixel is whichever normalized
    RGB channel is largest. That makes the server's output checkable by hand.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w = numpy_helper.from_array(np.eye(3, dtype=np.float32).reshape(3, 3, 1, 1), "w")
    b = numpy_helper.from_array(np.zeros(3, dtype=np.float32), "b")
    node = helper.make_node("Conv", ["pixel_values", "w", "b"], ["logits"])
    graph = helper.make_graph(
        [node],
        "tiny",
        [
            helper.make_tensor_value_info(
                "pixel_values", TensorProto.FLOAT, ["batch", 3, size, size]
            )
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 3, size, size])],
        initializer=[w, b],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


@pytest.fixture
def tiny_onnx(tmp_path):
    path = tmp_path / "tiny.onnx"
    make_tiny_onnx(path)
    return path


def jpeg_bytes(w: int = 40, h: int = 30, color=(200, 30, 30), fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format=fmt)
    return buf.getvalue()


class FakeArrays:
    """Stands in for PetArrays in evaluate()."""

    def __init__(self, images, masks):
        self.images, self.masks = images, masks

    def __len__(self):
        return len(self.images)

    def batches(self, batch_size):
        for i in range(0, len(self.images), batch_size):
            yield self.images[i : i + batch_size], self.masks[i : i + batch_size]
