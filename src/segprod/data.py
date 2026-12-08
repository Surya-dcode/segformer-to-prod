"""Oxford-IIIT Pet trimaps: download, resize once, store as memory-mapped arrays.

The trimap has three values: 1 = pet, 2 = background, 3 = the band of pixels along the pet's
outline that the annotators left unclassified. They become classes 0 = background, 1 = pet,
2 = border.

`prepare` downloads the two official archives (md5 checked), resizes every image to
size x size with the same function the server uses, and writes two .npy files and an id list
per split. Training and evaluation then read them with np.load(...,
mmap_mode="r"), so a split never has to fit in RAM and no DataLoader workers are needed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from .preprocess import resize_image

TRIMAP_TO_CLASS = np.array([255, 1, 0, 2], dtype=np.uint8)  # index = trimap value


def trimap_to_classes(trimap: np.ndarray) -> np.ndarray:
    if trimap.min() < 1 or trimap.max() > 3:
        raise ValueError(f"unexpected trimap values {np.unique(trimap)}")
    return TRIMAP_TO_CLASS[trimap]


def _write_split(name: str, items: list[tuple[Path, Path]], out: Path, size: int) -> None:
    n = len(items)
    images = np.lib.format.open_memmap(
        out / f"{name}_images.npy", mode="w+", dtype=np.uint8, shape=(n, size, size, 3)
    )
    masks = np.lib.format.open_memmap(
        out / f"{name}_masks.npy", mode="w+", dtype=np.uint8, shape=(n, size, size)
    )
    for i, (img_path, mask_path) in enumerate(items):
        with Image.open(img_path) as im:
            images[i] = resize_image(im.convert("RGB"), size)
        with Image.open(mask_path) as m:
            trimap = np.asarray(m.resize((size, size), Image.NEAREST), dtype=np.uint8)
        masks[i] = trimap_to_classes(trimap)
        if (i + 1) % 500 == 0:
            print(f"  {name}: {i + 1}/{n}", flush=True)
    images.flush()
    masks.flush()
    del images, masks


ARCHIVES = {
    # name: (md5 of the official archive, size in bytes)
    "images.tar.gz": ("5c4f3ee8e5d25df40f4fd59a7f44e54c", 791918971),
    "annotations.tar.gz": ("95a8c909bbe2e81eed6a22bccdf3f68f", 19173078),
}
SOURCES = {
    "official": "https://www.robots.ox.ac.uk/~vgg/data/pets/data/{name}",
    # A byte-identical copy on the Hugging Face Hub. The md5 check below is against the
    # official archives, so either source produces the same files.
    "hf": "https://huggingface.co/datasets/xingslong/oxford-iiit-pet/resolve/main/{name}",
}


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(raw: Path, source: str = "hf") -> Path:
    """Download and extract both archives into raw/, verifying the official md5 sums."""
    raw.mkdir(parents=True, exist_ok=True)
    base = raw / "oxford-iiit-pet"
    if (base / "images").is_dir() and (base / "annotations" / "trimaps").is_dir():
        return base
    for name, (md5, size) in ARCHIVES.items():
        archive = raw / name
        if not archive.exists() or archive.stat().st_size != size:
            url = SOURCES[source].format(name=name)
            print(f"downloading {url} ({size / 1e6:.0f} MB)", flush=True)
            tmp = archive.with_suffix(".part")
            with urllib.request.urlopen(url) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f, length=1 << 20)
            tmp.rename(archive)
        got = _md5(archive)
        if got != md5:
            raise RuntimeError(f"{name}: md5 {got} does not match the official {md5}")
        with tarfile.open(archive) as tar:
            tar.extractall(base, filter="data")
    return base


def _read_split(base: Path, split: str) -> list[str]:
    ids = []
    for line in (base / "annotations" / f"{split}.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            ids.append(line.split()[0])
    return ids


def prepare(
    root: str | Path,
    size: int = 256,
    val_fraction: float = 0.1,
    seed: int = 0,
    source: str = "hf",
) -> dict:
    """Download the dataset and write train/val/test arrays under root/pets_{size}."""
    root = Path(root)
    out = root / f"pets_{size}"
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    base = download(root / "raw", source)

    def items(ids: list[str]) -> list[tuple[Path, Path]]:
        return [
            (base / "images" / f"{i}.jpg", base / "annotations" / "trimaps" / f"{i}.png")
            for i in ids
        ]

    tv = _read_split(base, "trainval")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tv))
    n_val = int(round(len(tv) * val_fraction))
    val_ids = [tv[i] for i in sorted(order[:n_val])]
    train_ids = [tv[i] for i in sorted(order[n_val:])]
    test_ids = _read_split(base, "test")

    splits = {"train": train_ids, "val": val_ids, "test": test_ids}
    for name, ids in splits.items():
        print(f"writing {name}: {len(ids)} images at {size}x{size}", flush=True)
        _write_split(name, items(ids), out, size)
        (out / f"{name}_ids.txt").write_text("\n".join(ids) + "\n")

    meta = {
        "dataset": "Oxford-IIIT Pet (trimaps)",
        "license": "CC BY-SA 4.0",
        "size": size,
        "seed": seed,
        "val_fraction": val_fraction,
        "counts": {k: len(v) for k, v in splits.items()},
        "classes": ["background", "pet", "border"],
        "seconds": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


class PetArrays:
    """One split as two memory-mapped arrays: images (N, S, S, 3) and masks (N, S, S)."""

    def __init__(self, root: str | Path, split: str, size: int = 256, limit: int | None = None):
        d = Path(root) / f"pets_{size}"
        self.images = np.load(d / f"{split}_images.npy", mmap_mode="r")
        self.masks = np.load(d / f"{split}_masks.npy", mmap_mode="r")
        if limit is not None:
            self.images = self.images[:limit]
            self.masks = self.masks[:limit]

    def __len__(self) -> int:
        return len(self.images)

    def batches(self, batch_size: int, indices: np.ndarray | None = None):
        """Yield (images uint8 NHWC, masks uint8 NHW) in order, copied out of the memmap."""
        idx = np.arange(len(self)) if indices is None else indices
        for start in range(0, len(idx), batch_size):
            sel = np.sort(idx[start : start + batch_size])
            yield np.asarray(self.images[sel]), np.asarray(self.masks[sel])
