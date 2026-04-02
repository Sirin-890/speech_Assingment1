from __future__ import annotations

import torch
import torch.nn.functional as F


def triplet_environment_loss(x: torch.Tensor, margin: float) -> torch.Tensor:
    anchor = x[:, 0, :]
    positive = x[:, 1, :]
    negative = x[:, 2, :]
    pos = F.pairwise_distance(anchor, positive)
    neg = F.pairwise_distance(anchor, negative)
    return torch.relu(pos.pow(2) - neg.pow(2) + margin).mean()


def mapc_loss(speaker_code: torch.Tensor, environment_code: torch.Tensor) -> torch.Tensor:
    s = speaker_code.reshape(-1, speaker_code.size(-1))
    e = environment_code.reshape(-1, environment_code.size(-1))
    s = s - s.mean(dim=0, keepdim=True)
    e = e - e.mean(dim=0, keepdim=True)
    cov = (s * e).mean(dim=0)
    denom = s.std(dim=0).clamp_min(1e-6) * e.std(dim=0).clamp_min(1e-6)
    corr = cov / denom
    return corr.abs().mean()


def speaker_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    batch_size, triplet_size, num_classes = logits.shape
    tiled = labels.unsqueeze(1).expand(batch_size, triplet_size).reshape(-1)
    return F.cross_entropy(logits.reshape(-1, num_classes), tiled)


def environment_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    batch_size, triplet_size, num_classes = logits.shape
    return F.cross_entropy(logits.reshape(batch_size * triplet_size, num_classes), labels.reshape(-1))
