"""Two successive masked transformers with an explicit instrument correction."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .examples import LEVEL_FEATURES, META_FEATURES, SCALES


def _encoder(width, layers):
    layer = nn.TransformerEncoderLayer(
        width,
        4,
        dim_feedforward=4 * width,
        activation="gelu",
        dropout=0.1,
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(
        layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
    )


def _mean(values, mask):
    return values.masked_fill(~mask[..., None], 0).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


def _interpolate_embeddings(h, pressure, mask, grid):
    """Interpolate only between real measurements, ignoring padded pressure slots."""
    p = pressure.masked_fill(~mask, torch.inf)
    right = torch.searchsorted(p, grid).clamp_min(1).minimum(mask.sum(1, keepdim=True) - 1)
    left = right - 1
    low = p.gather(1, left)
    fraction = (grid - low) / (p.gather(1, right) - low).clamp_min(1e-6)
    start = h.gather(1, left[..., None].expand(-1, -1, h.size(-1)))
    end = h.gather(1, right[..., None].expand(-1, -1, h.size(-1)))
    return torch.lerp(start, end, fraction.clamp(0, 1)[..., None])


def correction(params, pressure, age):
    """T/S errors to subtract. Shapes [B,6], [B,P,L], [B,P] -> [B,P,L,2]."""
    x = params[:, None, None, :]
    return (
        x[..., [0, 2]]
        + pressure[..., None] / 1000 * x[..., [1, 3]]
        + age[..., None, None] * x[..., 4:]
    )


class TemporalNet(nn.Module):
    def __init__(self, width=64, layers=2):
        super().__init__()
        self.level_input = nn.Linear(len(LEVEL_FEATURES), width)
        self.profile_encoder = _encoder(width, layers)
        self.point_qc = nn.Linear(width, 3)
        self.profile_qc = nn.Linear(width, 1)
        self.sequence_input = nn.Linear(width + len(META_FEATURES), width)
        self.instrument_encoder = _encoder(width, layers)
        self.calibration = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 12))
        self.decoder = nn.Sequential(
            nn.Linear(width * 2 + 3, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 4),
        )
        self.register_buffer("scales", torch.tensor(SCALES))
        self.register_buffer("ts_scale", torch.tensor([0.25, 0.05]))
        self.register_buffer("center", torch.tensor([5.0, 35.0]))

    def forward(self, batch):
        valid = batch["profile_mask"]
        level_mask = batch["level_mask"][valid]
        features = batch["features"][valid]
        # Never pass an entirely padded row to attention. Limit peak inference memory
        # on long deployments with many dense Argo profiles.
        point, pooled, encoded_grid = [], [], []
        chunk = 16
        for x, mask, p, grid in zip(
            features.split(chunk),
            level_mask.split(chunk),
            batch["pressure"][valid].split(chunk),
            batch["grid"][valid].split(chunk),
            strict=True,
        ):
            h = self.profile_encoder(self.level_input(x), src_key_padding_mask=~mask)
            point.append(self.point_qc(h))
            pooled.append(_mean(h, mask))
            encoded_grid.append(_interpolate_embeddings(h, p, mask, grid))
        local = features.new_zeros((*valid.shape, self.level_input.out_features))
        local[valid] = torch.cat(pooled)
        logits = features.new_zeros((*batch["level_mask"].shape, 3))
        logits[valid] = torch.cat(point)
        meta = batch["meta"]
        seq = self.sequence_input(torch.cat((local, meta), -1))
        contextual = self.instrument_encoder(seq, src_key_padding_mask=~valid)
        mean, log_std = self.calibration(_mean(contextual, valid)).chunk(2, dim=-1)
        params = mean * self.scales
        std = log_std.clamp(-5, 3).exp() * self.scales
        age = meta[..., 0]
        delta = correction(params, batch["pressure"], age)
        grid = batch["grid"]
        base = batch["baseline"] - correction(params, grid, age)
        grid_features = features.new_zeros((*grid.shape, self.level_input.out_features))
        grid_features[valid] = torch.cat(encoded_grid)
        context = contextual.unsqueeze(2).expand_as(grid_features)
        decoded = self.decoder(
            torch.cat(
                (
                    grid_features,
                    context,
                    grid[..., None] / 1000,
                    (base - self.center) / self.ts_scale / 40,
                ),
                -1,
            )
        )
        return {
            "point_logits": logits,
            "profile_logits": self.profile_qc(local).squeeze(-1),
            "params": params,
            "std": std,
            "delta": delta,
            "corrected": batch["observed"] - delta,
            "reconstruction": base + self.ts_scale * decoded[..., :2],
            "reconstruction_std": self.ts_scale * decoded[..., 2:].clamp(-5, 5).exp(),
        }


def _nll(error, std, scale):
    return 0.5 * (error / std).square() + (std / scale).log()


def _average(values, mask):
    """Mean within each instrument, returning zero for unavailable tasks."""
    total = values.masked_fill(~mask, 0).flatten(1).sum(1)
    return total / mask.flatten(1).sum(1).clamp_min(1)


def sequence_losses(out, batch):
    valid, levels = batch["profile_mask"], batch["level_mask"]
    y = batch["point_target"]
    point = _average(
        F.binary_cross_entropy_with_logits(
            out["point_logits"],
            y.clamp_min(0),
            pos_weight=y.new_tensor([6.0, 6.0, 2.0]),
            reduction="none",
        ),
        levels[..., None] & (y >= 0),
    )
    y = batch["profile_target"]
    profile = _average(
        F.binary_cross_entropy_with_logits(
            out["profile_logits"], y.clamp_min(0), pos_weight=y.new_tensor(5.0), reduction="none"
        ),
        valid & (y >= 0),
    )

    # Only the simulator supplies ground truth for offsets, slopes and drift.
    known = torch.isfinite(batch["target"]).all(1)
    error = out["params"] - batch["target"].nan_to_num()
    nll = _nll(error, out["std"], error.new_tensor(SCALES))
    bias = nll[:, :4].mean(1) * known
    drift = nll[:, 4:].mean(1) * (known & (valid.sum(1) > 1))
    # For real pairs supervise the actual correction on measured LR0 levels.
    scale = error.new_tensor([0.25, 0.05])
    native = F.smooth_l1_loss(
        out["corrected"] / scale, batch["native_truth"] / scale, reduction="none"
    ).mean(-1)
    paired = _average(native, batch["native_mask"] & levels) * ~known
    recon = out["reconstruction"]
    reconstruction = _average(
        _nll(recon - batch["truth"], out["reconstruction_std"], scale).mean(-1),
        batch["grid_mask"] & valid[..., None],
    )
    physics = batch["physics"]
    density = physics[..., 0] + ((recon - batch["baseline"]) * physics[..., 1:]).sum(-1)
    stability = _average(F.relu(-density.diff(dim=2) - 0.001).mean(-1), valid)
    total = point + profile + bias + drift + paired + reconstruction + stability
    return dict(
        total=total,
        point=point,
        profile=profile,
        bias=bias,
        drift=drift,
        paired=paired,
        reconstruction=reconstruction,
        stability=stability,
    )


def losses(out, batch):
    return {key: values.mean() for key, values in sequence_losses(out, batch).items()}
