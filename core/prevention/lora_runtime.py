"""Functional LoRA apply + base-weight checksum (never mutate W in place)."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from typing import Iterator, Optional

import torch
import torch.nn as nn

from core.prevention.codebook import LoRACodebook


def module_checksum(module: nn.Module) -> str:
    h = hashlib.sha256()
    for p in module.parameters():
        h.update(p.detach().float().cpu().numpy().tobytes())
        break  # first param fingerprint is enough for leak detection at G0; full scan optional
    # Also fold numel of all params so swaps of equal first-param still trip often.
    total = sum(p.numel() for p in module.parameters())
    h.update(str(total).encode())
    return h.hexdigest()[:24]


def full_param_checksum(module: nn.Module) -> str:
    h = hashlib.sha256()
    with torch.no_grad():
        for p in module.parameters():
            h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:32]


@contextmanager
def functional_lora_hook(
    target: nn.Module,
    codebook: LoRACodebook,
    z: int,
    *,
    alpha: float = 1.0,
) -> Iterator[None]:
    """Add codebook[z] residual on Linear forward without mutating weight bytes."""

    def hook(_module, inputs, output):
        x = inputs[0] if isinstance(inputs, tuple) else inputs
        delta = codebook.delta(x, z, alpha=alpha)
        if isinstance(output, tuple):
            return (output[0] + delta,) + output[1:]
        return output + delta

    handle = target.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
