"""SegFormer construction and the module that gets exported.

SegFormer's decode head outputs logits at 1/4 of the input resolution. `UpsampledLogits` adds
the bilinear upsample back to the input size inside the model, so the exported ONNX graph
returns (N, num_classes, H, W) and the server only has to take an argmax.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .preprocess import CLASS_NAMES


def build_model(pretrained: str | None, num_classes: int = len(CLASS_NAMES)) -> nn.Module:
    """SegFormer with a fresh decode head.

    pretrained: a Hugging Face Hub id such as "nvidia/mit-b0" (ImageNet encoder weights), or
    None for a tiny randomly initialised model that is only used by the tests.
    """
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    id2label = dict(enumerate(CLASS_NAMES[:num_classes]))
    label2id = {v: k for k, v in id2label.items()}
    if pretrained is None:
        cfg = SegformerConfig(
            num_channels=3,
            num_encoder_blocks=4,
            depths=[1, 1, 1, 1],
            sr_ratios=[8, 4, 2, 1],
            hidden_sizes=[8, 16, 24, 32],
            num_attention_heads=[1, 1, 2, 2],
            decoder_hidden_size=16,
            num_labels=num_classes,
            id2label=id2label,
            label2id=label2id,
        )
        return SegformerForSemanticSegmentation(cfg)
    return SegformerForSemanticSegmentation.from_pretrained(
        pretrained,
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )


class UpsampledLogits(nn.Module):
    """pixel_values (N, 3, H, W) -> logits (N, C, H, W)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        logits = self.model(pixel_values=pixel_values).logits
        return F.interpolate(
            logits, size=pixel_values.shape[-2:], mode="bilinear", align_corners=False
        )
