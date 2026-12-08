"""Image preprocessing and mask postprocessing shared by training, evaluation and the server.

Everything here uses numpy and Pillow only, so the server can import it without torch. The
dataset preparation step resizes with the same function the server uses, which keeps the
pixels the model was evaluated on identical to what it sees in production.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

# ImageNet statistics, the ones the mit-b0 encoder was pretrained with.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CLASS_NAMES = ("background", "pet", "border")


class ImageDecodeError(ValueError):
    """The bytes are not an image Pillow can read."""


class ImageTooLarge(ValueError):
    """The image has more pixels than the configured limit."""


def decode_image(data: bytes, max_pixels: int) -> Image.Image:
    """Decode image bytes to an RGB Pillow image.

    The pixel limit is checked from the header before the pixels are decoded, so a small file
    that claims to be 50000 x 50000 is rejected without allocating the full image.
    """
    if not data:
        raise ImageDecodeError("empty body")
    try:
        img = Image.open(io.BytesIO(data))
    except Exception as exc:  # Pillow raises several unrelated types here
        raise ImageDecodeError(f"cannot identify image: {exc.__class__.__name__}") from exc
    w, h = img.size
    if w < 1 or h < 1:
        raise ImageDecodeError("image has no pixels")
    if w * h > max_pixels:
        raise ImageTooLarge(f"image is {w}x{h} = {w * h} pixels, limit is {max_pixels}")
    try:
        img.load()
    except Exception as exc:
        raise ImageDecodeError(f"cannot decode image: {exc.__class__.__name__}") from exc
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def resize_image(img: Image.Image, size: int) -> np.ndarray:
    """Resize to size x size (aspect ratio is not kept) and return uint8 HWC."""
    return np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Nearest-neighbour resize of an integer class mask."""
    if mask.shape == (height, width):
        return mask
    return np.asarray(Image.fromarray(mask.astype(np.uint8)).resize((width, height), Image.NEAREST))


def normalize(batch_hwc: np.ndarray) -> np.ndarray:
    """uint8 (N, H, W, 3) or (H, W, 3) to float32 (N, 3, H, W) or (3, H, W), ImageNet normalized."""
    x = batch_hwc.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    if x.ndim == 3:
        return np.ascontiguousarray(x.transpose(2, 0, 1))
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def logits_to_mask(logits: np.ndarray) -> np.ndarray:
    """(N, C, H, W) or (C, H, W) logits to uint8 class ids by argmax over C."""
    axis = 0 if logits.ndim == 3 else 1
    return logits.argmax(axis=axis).astype(np.uint8)


def encode_mask_png(mask: np.ndarray) -> bytes:
    """Encode a class-id mask as an 8-bit grayscale PNG (pixel value = class id)."""
    buf = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8)).save(buf, format="PNG", optimize=False)
    return buf.getvalue()
