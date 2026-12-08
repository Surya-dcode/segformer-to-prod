"""Training config: a dataclass filled from a YAML file. Unknown keys are an error."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainConfig:
    seed: int = 0
    data_root: str = "data"
    image_size: int = 256
    pretrained: str | None = "nvidia/mit-b0"
    num_classes: int = 3
    epochs: int = 10
    batch_size: int = 16
    eval_batch_size: int = 32
    lr: float = 2e-4
    head_lr_mult: float = 10.0
    weight_decay: float = 0.01
    warmup_steps: int = 100
    amp: bool = True
    device: str = "auto"
    scale_min: float = 0.5
    log_every: int = 50
    time_limit_minutes: float | None = None
    train_limit: int | None = None
    val_limit: int | None = None
    out_dir: str = "runs/b0_pets_256"
    notes: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict | None = None) -> TrainConfig:
        import yaml

        raw = yaml.safe_load(Path(path).read_text()) or {}
        raw.update(overrides or {})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {unknown}")
        return cls(**raw)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)
