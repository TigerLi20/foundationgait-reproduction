"""Frozen-feature fusion heads; quality normalization must use fitting identities only."""
import torch
from torch import nn


def masked_weights(scores, valid):
    if scores.shape != valid.shape or valid.dtype != torch.bool:
        raise ValueError('Scores and boolean availability must have matching shapes.')
    if not valid.any(dim=-1).all():
        raise ValueError('Every probe needs at least one available camera.')
    if not torch.isfinite(scores[valid]).all():
        raise ValueError('Non-finite scores on available views.')
    return scores.masked_fill(~valid, -torch.inf).softmax(dim=-1)


def weighted_embeddings(features, weights, valid):
    """features: [batch, cameras, channels, parts]; no added L2 normalization."""
    clean = features.masked_fill(~valid[..., None, None], 0)
    if not torch.isfinite(clean).all():
        raise ValueError('Non-finite embedding on an available camera.')
    return (clean * weights[..., None, None]).sum(dim=1)


class FixedCameraFusion(nn.Module):
    def __init__(self, cameras):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(cameras))

    def forward(self, features, views, valid, quality=None):
        scores = self.logits[views].expand(features.shape[:2])
        weights = masked_weights(scores, valid)
        return weighted_embeddings(features, weights, valid), weights


class QualityAdaptiveFusion(nn.Module):
    """Learn a per-sequence reliability score plus the fixed camera-angle prior.

    The descriptor is a body-part mean of frozen embeddings, with six optional
    silhouette statistics. No gallery embedding or identity label enters scoring.
    """
    def __init__(self, cameras, channels, quality_dimensions=6, hidden=32):
        super().__init__()
        self.camera_logits = nn.Parameter(torch.zeros(cameras))
        self.register_buffer('quality_mean', torch.zeros(quality_dimensions))
        self.register_buffer('quality_scale', torch.ones(quality_dimensions))
        self.register_buffer('quality_fitted', torch.tensor(False))
        self.scorer = nn.Sequential(nn.Linear(channels + quality_dimensions, hidden),
                                    nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    @torch.no_grad()
    def fit_quality_normalization(self, fitting_quality, fitting_valid):
        values = fitting_quality[fitting_valid]
        if len(values) < 2 or not torch.isfinite(values).all():
            raise ValueError('Need at least two finite fitting-sequence quality vectors.')
        self.quality_mean.copy_(values.mean(0))
        self.quality_scale.copy_(values.std(0, unbiased=False).clamp_min(1e-4))
        self.quality_fitted.fill_(True)

    def forward(self, features, views, valid, quality):
        if not self.quality_fitted:
            raise ValueError('Fit quality normalization on fitting identities first.')
        if features.shape[:2] != valid.shape or quality.shape[:2] != valid.shape:
            raise ValueError('Features, quality and camera availability do not align.')
        x = features.masked_fill(~valid[..., None, None], 0)
        q = quality.masked_fill(~valid[..., None], 0)
        if not torch.isfinite(x).all() or not torch.isfinite(q).all():
            raise ValueError('Non-finite available features or quality.')
        q = ((q - self.quality_mean) / self.quality_scale).clamp(-10, 10)
        descriptor = torch.cat((x.mean(-1), q), dim=-1)
        scores = self.scorer(descriptor).squeeze(-1) + self.camera_logits[views]
        weights = masked_weights(scores, valid)
        return weighted_embeddings(x, weights, valid), weights


def silhouette_quality(sequence):
    """Six statistics from uncropped silhouettes, without identity annotations.

    Returns log frame count, mean foreground fraction, empty-frame fraction,
    foreground border fraction, adjacent-mask IoU, foreground-area variation.
    The complete sequence is summarized; extraction limits must be recorded.
    """
    x = torch.as_tensor(sequence)
    if x.ndim != 3 or len(x) == 0 or not torch.isfinite(x).all():
        raise ValueError('Expected finite, nonempty [time, height, width] silhouettes.')
    mask = x > 0
    area = mask.float().mean((-1, -2))
    border = torch.zeros_like(mask)
    border[:, 0, :] = border[:, -1, :] = True
    border[:, :, 0] = border[:, :, -1] = True
    border_fraction = (mask & border).sum((-1, -2)).float() / mask.sum((-1, -2)).clamp_min(1)
    if len(mask) > 1:
        union = (mask[1:] | mask[:-1]).sum((-1, -2))
        iou = ((mask[1:] & mask[:-1]).sum((-1, -2)).float() / union.clamp_min(1)).mean()
    else:
        iou = torch.tensor(0., device=x.device)
    return torch.stack((torch.log1p(torch.tensor(float(len(x)), device=x.device)),
                        area.mean(), (area == 0).float().mean(), border_fraction.mean(),
                        iou, area.std(unbiased=False) / area.mean().clamp_min(1e-6)))
