"""Quantile levels and masked pinball loss (torch). Missing targets (NaN) are ignored."""
from __future__ import annotations

QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


def masked_pinball(pred, target, quantiles=QUANTILES):
    """pred (..., Q), target (...) with NaN = missing. Mean pinball over observed targets and quantiles."""
    import torch

    q = torch.as_tensor(quantiles, dtype=pred.dtype, device=pred.device)
    mask = ~torch.isnan(target)
    y = torch.where(mask, target, torch.zeros_like(target)).unsqueeze(-1)
    diff = y - pred
    loss = torch.maximum(q * diff, (q - 1) * diff)            # (..., Q)
    loss = loss * mask.unsqueeze(-1)
    return loss.sum() / (mask.sum() * len(quantiles)).clamp_min(1)
