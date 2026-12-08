"""Print the per-epoch table from a run's log.jsonl as markdown.

python scripts/train_table.py runs/b0_pets_256/log.jsonl > results/train.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(path: str) -> None:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    epochs = [r for r in rows if r["event"] == "epoch"]
    print("| epoch | train loss | val mIoU | background | pet | border | train s | img/s | best |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in epochs:
        iou = r["val_iou"]
        print(
            f"| {r['epoch']} | {r['train_loss']:.4f} | {r['val_miou']:.4f} "
            f"| {iou['background']:.4f} | {iou['pet']:.4f} | {iou['border']:.4f} "
            f"| {r['train_s']:.0f} | {r['images_per_s']:.1f} | {'yes' if r['best'] else ''} |"
        )
    end = [r for r in rows if r["event"] == "end"]
    if end:
        print()
        print("```")
        print(json.dumps(end[-1], indent=2))
        print("```")


if __name__ == "__main__":
    main(sys.argv[1])
