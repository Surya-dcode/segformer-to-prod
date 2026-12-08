"""Fine-tune SegFormer on the prepared Pet arrays.

One epoch = one pass over the train split in a seeded random order. After every epoch the
model is scored on the val split and saved to out_dir/best when its val mIoU is the best so
far. Every log line goes to out_dir/log.jsonl. The test split is not read here; `segprod
bench` scores the best checkpoint on it once, after training.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .config import TrainConfig
from .data import PetArrays
from .device import amp_dtype, peak_memory_mb, select_device, sync
from .evaluate import evaluate, torch_predictor
from .model import UpsampledLogits, build_model
from .preprocess import MEAN, STD


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def augment(x: torch.Tensor, y: torch.Tensor, scale_min: float, gen: torch.Generator):
    """Random horizontal flip and random scale crop, per sample. x float NCHW, y long NHW."""
    n, _, h, w = x.shape
    xs, ys = [], []
    r = torch.rand(n, 4, generator=gen).tolist()
    for i in range(n):
        xi, yi = x[i : i + 1], y[i : i + 1, None].float()
        if r[i][0] < 0.5:
            xi, yi = xi.flip(-1), yi.flip(-1)
        side = math.sqrt(scale_min + (1.0 - scale_min) * r[i][1])
        ch, cw = max(8, int(h * side)), max(8, int(w * side))
        top, left = int((h - ch) * r[i][2]), int((w - cw) * r[i][3])
        xi = xi[..., top : top + ch, left : left + cw]
        yi = yi[..., top : top + ch, left : left + cw]
        if (ch, cw) != (h, w):
            xi = F.interpolate(xi, size=(h, w), mode="bilinear", align_corners=False)
            yi = F.interpolate(yi, size=(h, w), mode="nearest")
        xs.append(xi)
        ys.append(yi)
    return torch.cat(xs), torch.cat(ys)[:, 0].long()


def lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, 1.0 - (step - warmup) / max(1, total - warmup))

    return f


class RunLog:
    def __init__(self, path: Path):
        self.path = path
        self.path.write_text("")

    def write(self, **record) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")


def train(cfg: TrainConfig) -> dict:
    seed_everything(cfg.seed)
    device = select_device(cfg.device)
    dtype = amp_dtype(device) if cfg.amp else None
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    log = RunLog(out / "log.jsonl")

    train_set = PetArrays(cfg.data_root, "train", cfg.image_size, cfg.train_limit)
    val_set = PetArrays(cfg.data_root, "val", cfg.image_size, cfg.val_limit)

    model = UpsampledLogits(build_model(cfg.pretrained, cfg.num_classes)).to(device)
    head = [p for n, p in model.named_parameters() if ".decode_head." in f".{n}"]
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [
            {"params": body, "lr": cfg.lr},
            {"params": head, "lr": cfg.lr * cfg.head_lr_mult},
        ],
        weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_set) / cfg.batch_size)
    total_steps = steps_per_epoch * cfg.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg.warmup_steps, total_steps))
    use_scaler = dtype == torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    gen = torch.Generator().manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    log.write(
        event="start",
        device=str(device),
        amp_dtype=str(dtype),
        train_images=len(train_set),
        val_images=len(val_set),
        steps_per_epoch=steps_per_epoch,
        params=sum(p.numel() for p in model.parameters()),
    )
    print(f"device={device} amp={dtype} train={len(train_set)} val={len(val_set)}", flush=True)

    best = {"val_miou": -1.0}
    step = 0
    t_start = time.time()
    train_seconds = 0.0
    stopped_early = False
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t_epoch = time.time()
        losses = []
        for images, masks in train_set.batches(cfg.batch_size, rng.permutation(len(train_set))):
            x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float().div_(255)
            y = torch.from_numpy(masks).to(device).long()
            x, y = augment(x, y, cfg.scale_min, gen)
            x = (x - mean) / std
            with torch.autocast(
                device.type, dtype=dtype or torch.float32, enabled=dtype is not None
            ):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y, ignore_index=255)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            losses.append(loss.item())
            if step % cfg.log_every == 0:
                log.write(
                    event="train",
                    epoch=epoch,
                    step=step,
                    loss=round(float(np.mean(losses[-cfg.log_every :])), 4),
                    lr=sched.get_last_lr()[0],
                    elapsed_s=round(time.time() - t_start, 1),
                )
        sync(device)
        epoch_train_s = time.time() - t_epoch
        train_seconds += epoch_train_s

        t_eval = time.time()
        val = evaluate(torch_predictor(model, device), val_set, cfg.eval_batch_size)
        eval_s = time.time() - t_eval
        record = dict(
            event="epoch",
            epoch=epoch,
            step=step,
            train_loss=round(float(np.mean(losses)), 4),
            val_miou=round(val["miou"], 4),
            val_iou={k: round(v, 4) for k, v in val["iou"].items()},
            val_pixel_acc=round(val["pixel_acc"], 4),
            train_s=round(epoch_train_s, 1),
            eval_s=round(eval_s, 1),
            images_per_s=round(len(train_set) / epoch_train_s, 1),
            **peak_memory_mb(device),
        )
        is_best = val["miou"] > best["val_miou"]
        record["best"] = is_best
        log.write(**record)
        print(json.dumps(record), flush=True)
        if is_best:
            best = {"epoch": epoch, "val_miou": val["miou"], "val": val}
            model.model.save_pretrained(out / "best")
        elapsed_min = (time.time() - t_start) / 60
        if cfg.time_limit_minutes and elapsed_min > cfg.time_limit_minutes and epoch < cfg.epochs:
            stopped_early = True
            log.write(event="time_limit", epoch=epoch, elapsed_min=round(elapsed_min, 1))
            break

    summary = {
        "best_epoch": best["epoch"],
        "best_val_miou": best["val_miou"],
        "best_val": best["val"],
        "epochs_run": epoch,
        "stopped_early": stopped_early,
        "train_minutes": round(train_seconds / 60, 1),
        "wall_minutes": round((time.time() - t_start) / 60, 1),
        "device": str(device),
        "amp_dtype": str(dtype),
        **peak_memory_mb(device),
    }
    log.write(event="end", **{k: v for k, v in summary.items() if k != "best_val"})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
