"""Generate one synthetic instrument per trajectory, using only observations as inputs."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import gsw
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from ..density import inversion_metrics
from ..training.subsampling import select_training_pressure_levels
from .sources import Cast, paired_casts, read_instrument

PARAMETERS = ("offset_t", "slope_t", "offset_s", "slope_s", "drift_t", "drift_s")
# Model output scales and synthetic standard deviations in the same physical units.
SCALES = (0.06, 0.04, 0.08, 0.04, 0.03, 0.04)
LEVEL_FEATURES = (
    "p_kdbar",
    "relative_p",
    "t",
    "s",
    "gap_above",
    "gap_below",
    "dt_dp",
    "ds_dp",
    "d2t_dp2",
    "d2s_dp2",
    "sigma0",
    "inversion",
)
META_FEATURES = (
    "age",
    "index",
    "days",
    "gap_days",
    "has_time",
    "distance",
    "has_distance",
    "max_p",
    "span",
    "n_levels",
    "meop",
    "speed",
    "has_speed",
)


@dataclass
class Example:
    rows: list[dict[str, np.ndarray]]
    parameters: np.ndarray | None


def _distance(a, b):
    if a is None or any(x is None for x in (a.lat, a.lon, b.lat, b.lon)):
        return 0.0, False
    y, x, yy, xx = np.radians([a.lat, a.lon, b.lat, b.lon])
    h = np.sin((yy - y) / 2) ** 2 + np.cos(y) * np.cos(yy) * np.sin((xx - x) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(np.clip(h, 0, 1))), True


def _sample(cast, rng, max_levels, sparse):
    p = cast.pressure
    if sparse and len(p) > 20:
        sel = select_training_pressure_levels(p, *cast.ts.T, rng=rng, subsampling_alpha=1.0)
        p = sel.pressure_levels
    # Keep endpoints so that reconstruction never requires extrapolation.
    n = min(max_levels, len(p))
    if n > 5 and rng.random() < 0.5:
        n = int(rng.integers(max(5, n // 2), n + 1))
    if n < len(p):
        keep = np.sort(rng.choice(len(p) - 2, n - 2, replace=False) + 1)
        p = p[np.r_[0, keep, len(p) - 1]]
    return p.copy()


def _interp(grid, p, ts):
    return np.column_stack([np.interp(grid, p, x) for x in ts.T])


def _degrade(cast, rng, theta, age, max_levels, sparse):
    p = _sample(cast, rng, max_levels, sparse)
    ts = _interp(p, cast.pressure, cast.ts)
    flags = np.zeros_like(ts)
    if rng.random() < 0.3:
        # Simple ascent lag proxy. Deeper samples precede shallower samples.
        lag = rng.uniform(0.03, 0.25) * np.diff(ts[:, 0]) * np.exp(-np.diff(p) / 30)
        ts[:-1] += lag[:, None] * [1.0, -0.08]
    ts += theta[[0, 2]] + p[:, None] / 1000 * theta[[1, 3]] + age * theta[4:]
    ts += rng.normal(size=ts.shape) * [0.005, 0.003]
    spikes = rng.random(ts.shape) < 0.01
    ts += spikes * rng.normal(size=ts.shape) * [1.0, 0.25]
    flags[spikes] = 1
    if rng.random() < 0.08:
        j = rng.integers(1, len(p) - 1)
        p[j] += rng.uniform(-0.9, 0.9) * min(p[j] - p[j - 1], p[j + 1] - p[j], 40)
        flags[j] = 1
    bad = rng.random() < 0.05
    if bad:
        channel = rng.integers(2)
        ts[:, channel] += rng.normal(0, (1.5, 0.2)[channel], len(p))
        flags[:, channel] = 1
    return p, ts, flags, bad


def _level_features(p, ts, lon, lat):
    inv = inversion_metrics(p, *ts.T, lon=lon, lat=lat)
    mag = inv["level_inversion_magnitude"]
    grad = np.gradient(ts, p, axis=0)
    curve = np.gradient(grad, p, axis=0)
    gaps = np.log1p(np.diff(p)) / 5
    features = np.column_stack(
        (
            p / 1000,
            (p - p[0]) / (p[-1] - p[0]),
            (ts - [5, 35]) / [10, 2],
            np.r_[0, gaps],
            np.r_[gaps, 0],
            np.arcsinh(grad * [10, 100]),
            np.arcsinh(curve * [50, 500]),
            (inv["density_sigma0"] - 26) / 5,
            np.arcsinh(50 * mag),
        )
    )
    return np.nan_to_num(features, posinf=20, neginf=-20).clip(-20, 20), mag > 0.02


def _density_linearization(grid, baseline, lon, lat):
    # Local TEOS-10 derivative for a differentiable stability penalty on reconstruction.
    sa = gsw.SA_from_SP(baseline[:, 1], grid, lon, lat)
    ct = gsw.CT_from_t(sa, baseline[:, 0], grid)
    rho, alpha, beta = gsw.rho_alpha_beta(sa, ct, 0)
    return np.nan_to_num(np.column_stack((rho - 1000, -rho * alpha, rho * beta)))


def make_example(
    casts: list[Cast],
    kind: str,
    *,
    grid_size=80,
    rng=None,
    max_levels=128,
    sparse_probability=0.5,
    references: list[Cast] | None = None,
    fr1_path=None,
) -> Example:
    """Only Argo receives synthetic errors. MEOP targets never enter the inputs."""
    if references is not None and (kind != "meop" or len(references) != len(casts)):
        raise ValueError("Provide one reference for each MEOP dive")
    n = len(casts)
    if not n or grid_size < 2 or max_levels < 5 or not 0 <= sparse_probability <= 1:
        raise ValueError("Invalid trajectory size or sampling settings")
    order = np.linspace(0, 1, n)
    timed = all(c.day is not None for c in casts)
    days = np.array([c.day for c in casts]) if timed else np.zeros(n)
    days = days - days[0]
    if np.any(np.diff(days) < 0):
        raise ValueError("Sort casts chronologically first")
    age = days / days[-1] if days[-1] > 0 else order
    theta = None
    if kind == "argo" and rng is not None:
        theta = rng.normal(size=6) * SCALES
        if n == 1 or rng.random() < 0.35:
            theta[4:] = 0
        if rng.random() < 0.15:  # no systematic instrument error
            theta[:] = 0
        sparse = rng.random() < sparse_probability

    rows = []
    for i, cast in enumerate(casts):
        if theta is None:
            p, ts = cast.pressure, cast.ts
        else:
            p, ts, flags, bad = _degrade(cast, rng, theta, age[i], max_levels, sparse)
        lon, lat = cast.lon or 0.0, cast.lat or 0.0
        features, inversion = _level_features(p, ts, lon, lat)
        distance, located = _distance(casts[i - 1] if i else None, cast)
        meta = np.array(
            [
                age[i],
                order[i],
                np.log1p(days[i]) / 8,
                np.log1p(days[i] - days[i - 1]) / 5 if i else 0,
                timed,
                np.log1p(distance) / 8,
                located,
                p[-1] / 1000,
                np.ptp(p) / 1000,
                np.log(len(p)) / 6,
                kind == "meop",
                cast.ascent_speed or 0,
                cast.ascent_speed is not None,
            ]
        )
        grid = np.linspace(p[0], p[-1], grid_size)
        baseline = _interp(grid, p, ts)
        row = dict(
            features=features, meta=meta, pressure=p, observed=ts, grid=grid, baseline=baseline
        )
        if theta is not None or references is not None:
            ref = references[i] if references is not None else cast
            if references is not None:
                # Missing QC labels must not train the network to mark LR0 as good.
                flags, bad = np.full_like(ts, -1.0), -1.0
            lo, hi = ref.pressure[[0, -1]]
            grid_mask = (grid >= lo) & (grid <= hi)
            native_mask = (p >= lo) & (p <= hi)
            row.update(
                point_target=np.column_stack((flags, inversion)),
                profile_target=np.array(float(bad)),
                truth=_interp(grid, ref.pressure, ref.ts),
                native_truth=_interp(p, ref.pressure, ref.ts),
                grid_mask=grid_mask,
                native_mask=native_mask,
                lonlat=np.array([lon, lat]),
                product=np.array(0 if references is None else 1 if ref.path == fr1_path else 2),
                physics=_density_linearization(grid, baseline, lon, lat),
            )
        rows.append(row)
    return Example(rows, theta)


def collate(examples: list[Example]) -> dict[str, torch.Tensor]:
    """Pad profiles and levels independently, retaining a mask for each axis."""
    batch_size = len(examples)
    count = max(len(ex.rows) for ex in examples)
    levels = max(len(r["pressure"]) for ex in examples for r in ex.rows)
    rows = examples[0].rows[0]
    variable = {"features", "pressure", "observed", "point_target", "native_truth", "native_mask"}
    batch = {}
    for key, a in rows.items():
        shape = (levels, *a.shape[1:]) if key in variable else a.shape
        batch[key] = torch.zeros((batch_size, count, *shape), dtype=torch.float32)
    mask = torch.zeros((batch_size, count, levels), dtype=torch.bool)
    for b, ex in enumerate(examples):
        for i, row in enumerate(ex.rows):
            if row.keys() != rows.keys():
                raise ValueError("Do not mix labelled and unlabelled examples")
            length = len(row["pressure"])
            mask[b, i, :length] = True
            for key, value in row.items():
                dest = batch[key][b, i]
                if key in variable:
                    dest = dest[:length]
                dest.copy_(torch.as_tensor(value))
    batch.update(level_mask=mask, profile_mask=mask.any(dim=-1))
    if "truth" in rows:
        batch["grid_mask"] = batch["grid_mask"].bool()
        batch["native_mask"] = batch["native_mask"].bool()
        batch["target"] = torch.tensor(
            np.stack(
                [e.parameters if e.parameters is not None else np.full(6, np.nan) for e in examples]
            ),
            dtype=torch.float32,
        )
    return batch


class Trajectories(IterableDataset):
    """Stream one instrument at a time. Seeds are independent of worker assignment."""

    def __init__(self, sources, args, epoch):
        self.sources, self.args, self.epoch = sources, args, epoch

    def __iter__(self):
        args = self.args
        order = np.random.default_rng([args.seed, self.epoch]).permutation(len(self.sources))
        worker = get_worker_info()
        if worker:
            order = order[worker.id :: worker.num_workers]
        for index in order:
            source = self.sources[index]
            rng = np.random.default_rng([args.seed, self.epoch, int(index)])
            try:
                casts = read_instrument(source, adjusted=args.profile_type == "adjusted")
            except ValueError as exc:
                warnings.warn(str(exc), stacklevel=2)
                continue
            refs = None
            if source.kind == "meop":
                casts, refs = paired_casts(source, casts)
            if len(casts) < 2:
                warnings.warn(f"Skipping singleton training instrument {source.key}", stacklevel=2)
                continue
            for _ in range(args.examples_per_instrument):
                size = min(args.max_profiles or len(casts), len(casts))
                start = int(rng.integers(len(casts) - size + 1))
                window = slice(start, start + size)
                yield make_example(
                    casts[window],
                    source.kind,
                    references=refs[window] if refs is not None else None,
                    fr1_path=source.fr1,
                    rng=rng if refs is None else None,
                    grid_size=args.grid_size,
                    max_levels=args.max_levels,
                    sparse_probability=args.sparse_probability,
                )
