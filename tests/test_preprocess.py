import io

import numpy as np
import pytest
from conftest import jpeg_bytes
from PIL import Image

from segprod.data import trimap_to_classes
from segprod.preprocess import (
    MEAN,
    STD,
    ImageDecodeError,
    ImageTooLarge,
    decode_image,
    encode_mask_png,
    logits_to_mask,
    normalize,
    resize_image,
    resize_mask,
)


def test_normalize_single_and_batch_layouts():
    img = np.zeros((4, 5, 3), dtype=np.uint8)
    img[..., 0] = 255
    x = normalize(img)
    assert x.shape == (3, 4, 5) and x.dtype == np.float32
    assert x[0, 0, 0] == pytest.approx((1.0 - MEAN[0]) / STD[0])
    assert x[1, 0, 0] == pytest.approx((0.0 - MEAN[1]) / STD[1])
    batch = normalize(np.stack([img, img]))
    assert batch.shape == (2, 3, 4, 5)
    np.testing.assert_array_equal(batch[1], x)


def test_logits_to_mask_takes_argmax_over_classes():
    logits = np.zeros((2, 3, 2, 2), dtype=np.float32)
    logits[0, 2] = 1.0
    logits[1, 1, 0, 0] = 5.0
    mask = logits_to_mask(logits)
    assert mask.dtype == np.uint8
    np.testing.assert_array_equal(mask[0], [[2, 2], [2, 2]])
    np.testing.assert_array_equal(mask[1], [[1, 0], [0, 0]])
    np.testing.assert_array_equal(logits_to_mask(logits[0]), mask[0])


def test_decode_converts_grayscale_and_rgba_to_rgb():
    for mode in ("L", "RGBA", "P"):
        buf = io.BytesIO()
        Image.new(mode, (7, 5)).save(buf, format="PNG")
        img = decode_image(buf.getvalue(), max_pixels=1000)
        assert img.mode == "RGB" and img.size == (7, 5)


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20])
def test_decode_rejects_bad_bytes(data):
    with pytest.raises(ImageDecodeError):
        decode_image(data, max_pixels=1000)


def test_decode_rejects_truncated_jpeg():
    data = jpeg_bytes(64, 64)
    with pytest.raises(ImageDecodeError):
        decode_image(data[: len(data) // 2], max_pixels=10_000)


def test_pixel_limit_is_checked_from_the_header():
    data = jpeg_bytes(100, 50)
    assert decode_image(data, max_pixels=5000).size == (100, 50)
    with pytest.raises(ImageTooLarge):
        decode_image(data, max_pixels=4999)


def test_resize_image_and_mask():
    img = Image.new("RGB", (50, 20), (10, 20, 30))
    arr = resize_image(img, 16)
    assert arr.shape == (16, 16, 3) and arr.dtype == np.uint8
    mask = np.array([[0, 1], [2, 1]], dtype=np.uint8)
    big = resize_mask(mask, 4, 6)
    assert big.shape == (6, 4)
    assert set(np.unique(big)) == {0, 1, 2}  # nearest neighbour never invents classes
    assert resize_mask(mask, 2, 2) is mask


def test_mask_png_round_trip():
    mask = np.random.default_rng(0).integers(0, 3, size=(9, 11), dtype=np.uint8)
    back = np.asarray(Image.open(io.BytesIO(encode_mask_png(mask))))
    np.testing.assert_array_equal(back, mask)


def test_trimap_mapping():
    trimap = np.array([[1, 2], [3, 2]], dtype=np.uint8)
    np.testing.assert_array_equal(trimap_to_classes(trimap), [[1, 0], [2, 0]])
    with pytest.raises(ValueError):
        trimap_to_classes(np.array([0, 1], dtype=np.uint8))
