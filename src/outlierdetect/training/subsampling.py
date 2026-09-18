"""Pressure subsampling helpers for synthetic training examples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray

from outlierdetect.argo import sample_pressure_indices

FloatArray = NDArray[np.float64]

MIN_RANDOM_LEVELS = 10
DEFAULT_CUTOFF_MIN_PRESSURE = 25.0
DEEP_TEMPERATURE_MIN_PRESSURE = 100.0

_FIXED_POINT_ROWS: tuple[tuple[float, ...], ...] = (
    (10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0),
    (10.0, 14.0, 20.0, 26.0, 30.0, 36.0, 40.0, 50.0),
    (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 75.0),
    (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 75.0, 100.0),
    (10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 125.0, 150.0),
    (10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0, 200.0),
    (10.0, 20.0, 30.0, 50.0, 100.0, 150.0, 200.0, 300.0),
    (10.0, 20.0, 50.0, 100.0, 150.0, 200.0, 300.0, 400.0),
    (10.0, 20.0, 50.0, 100.0, 200.0, 300.0, 400.0, 500.0),
    (10.0, 20.0, 50.0, 100.0, 200.0, 300.0, 500.0, 700.0),
    (20.0, 50.0, 100.0, 200.0, 300.0, 500.0, 700.0, 1000.0),
    (50.0, 100.0, 200.0, 300.0, 500.0, 700.0, 1000.0, 1500.0),
)
_FIXED_POINT_MAXIMA = np.asarray([row[-1] for row in _FIXED_POINT_ROWS], dtype=float)


@dataclass(slots=True)
class PressureSelection:
    """Chosen sparse pressure axis for one synthetic example."""

    mode: str
    cutoff_pressure: float
    pressure_levels: FloatArray


def select_training_pressure_levels(
    pressure: ArrayLike,
    temperature: ArrayLike,
    salinity: ArrayLike,
    *,
    rng: Generator | None = None,
    subsampling_alpha: float = 0.75,
    upper_ocean_bias: float = 1.7,
    cutoff_min_pressure: float = DEFAULT_CUTOFF_MIN_PRESSURE,
    min_random_levels: int = MIN_RANDOM_LEVELS,
) -> PressureSelection:
    """Choose sparse pressure levels for one training example.

    The source profile is first truncated to a random maximum pressure. Then
    one of two sampling schemes is chosen:

    * ``subsampling_alpha`` probability: broken-stick sampling with fixed
      depth anchors and greedy residual selection.
    * otherwise: the existing upper-ocean-biased random subsampling on the
      truncated profile.

    If broken-stick sampling cannot produce a valid sparse axis for the
    truncated profile, the function falls back to the upper-ocean sampler.
    """

    rng = np.random.default_rng() if rng is None else rng
    alpha = float(subsampling_alpha)
    if not np.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError("subsampling_alpha must be a finite value between 0 and 1.")

    p, t, s = _prepare_profile_arrays(pressure, temperature, salinity)
    p_cut = _draw_cutoff_pressure(p, rng=rng, cutoff_min_pressure=float(cutoff_min_pressure))
    p_trunc, t_trunc, s_trunc = _truncate_profile_to_cutoff(p, t, s, p_cut)
    if p_trunc.size < 2:
        raise ValueError("Truncated profile is too short for synthetic subsampling.")

    if rng.random() < alpha:
        mode = "broken-stick"
        try:
            pressure_levels = _sample_broken_stick_pressure_levels(
                p_trunc,
                t_trunc,
                fixed_pressures=_fixed_pressure_template(p_cut),
            )
        except ValueError:
            mode = "upper-ocean"
            pressure_levels = _sample_upper_ocean_pressure_levels(
                p_trunc,
                original_size=p.size,
                available_size=p_trunc.size,
                rng=rng,
                upper_ocean_bias=upper_ocean_bias,
                min_random_levels=min_random_levels,
            )
        return PressureSelection(
            mode=mode,
            cutoff_pressure=p_cut,
            pressure_levels=pressure_levels,
        )

    return PressureSelection(
        mode="upper-ocean",
        cutoff_pressure=p_cut,
        pressure_levels=_sample_upper_ocean_pressure_levels(
            p_trunc,
            original_size=p.size,
            available_size=p_trunc.size,
            rng=rng,
            upper_ocean_bias=upper_ocean_bias,
            min_random_levels=min_random_levels,
        ),
    )


def _prepare_profile_arrays(
    pressure: ArrayLike,
    temperature: ArrayLike,
    salinity: ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    p = np.asarray(pressure, dtype=float)
    t = np.asarray(temperature, dtype=float)
    s = np.asarray(salinity, dtype=float)

    valid = np.isfinite(p) & np.isfinite(t) & np.isfinite(s) & (p >= 0.0)
    p = p[valid]
    t = t[valid]
    s = s[valid]
    if p.size < 2:
        raise ValueError("Profile must contain at least two finite non-negative levels.")

    order = np.argsort(p)
    p = p[order]
    t = t[order]
    s = s[order]
    p, unique_indices = np.unique(p, return_index=True)
    t = t[unique_indices]
    s = s[unique_indices]
    if p.size < 2:
        raise ValueError("Profile must contain at least two unique pressure levels.")
    return p.astype(float), t.astype(float), s.astype(float)


def _draw_cutoff_pressure(
    pressure: FloatArray,
    *,
    rng: Generator,
    cutoff_min_pressure: float,
) -> float:
    low = max(float(cutoff_min_pressure), float(pressure[0]))
    high = float(pressure[-1])
    if low >= high:
        return high
    return float(rng.uniform(low, high))


def _truncate_profile_to_cutoff(
    pressure: FloatArray,
    temperature: FloatArray,
    salinity: FloatArray,
    cutoff_pressure: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    mask = pressure <= cutoff_pressure
    p_trunc = pressure[mask]
    t_trunc = temperature[mask]
    s_trunc = salinity[mask]

    if p_trunc.size == 0:
        p_trunc = np.asarray([pressure[0]], dtype=float)
        t_trunc = np.asarray([temperature[0]], dtype=float)
        s_trunc = np.asarray([salinity[0]], dtype=float)

    if not np.isclose(p_trunc[-1], cutoff_pressure, atol=1e-9, rtol=0.0):
        t_cut = float(np.interp(cutoff_pressure, pressure, temperature))
        s_cut = float(np.interp(cutoff_pressure, pressure, salinity))
        p_trunc = np.concatenate([p_trunc, np.asarray([cutoff_pressure], dtype=float)])
        t_trunc = np.concatenate([t_trunc, np.asarray([t_cut], dtype=float)])
        s_trunc = np.concatenate([s_trunc, np.asarray([s_cut], dtype=float)])
    return p_trunc, t_trunc, s_trunc


def _fixed_pressure_template(cutoff_pressure: float) -> FloatArray:
    index = int(np.searchsorted(_FIXED_POINT_MAXIMA, cutoff_pressure, side="right") - 1)
    index = min(max(index, 0), len(_FIXED_POINT_ROWS) - 1)
    return np.asarray(_FIXED_POINT_ROWS[index], dtype=float)


def _draw_random_level_count(
    *,
    original_size: int,
    available_size: int,
    rng: Generator,
    min_random_levels: int,
) -> int:
    if available_size < 2:
        raise ValueError("Profile must contain at least two levels after truncation.")
    lower = max(2, int(min_random_levels))
    if original_size <= lower:
        target = original_size
    else:
        target = int(rng.integers(lower, original_size + 1))
    return max(2, min(target, available_size))


def _sample_upper_ocean_pressure_levels(
    pressure: FloatArray,
    *,
    original_size: int,
    available_size: int,
    rng: Generator,
    upper_ocean_bias: float,
    min_random_levels: int,
) -> FloatArray:
    target_levels = _draw_random_level_count(
        original_size=original_size,
        available_size=available_size,
        rng=rng,
        min_random_levels=min_random_levels,
    )
    indices = sample_pressure_indices(
        pressure,
        n_levels=target_levels,
        rng=rng,
        upper_ocean_bias=upper_ocean_bias,
    )
    return pressure[indices]


def _sample_broken_stick_pressure_levels(
    pressure: FloatArray,
    temperature: FloatArray,
    *,
    fixed_pressures: FloatArray,
    n_broken_points: int = 6,
) -> FloatArray:
    if pressure.size < 2:
        raise ValueError("Broken-stick sampling requires at least two levels.")

    n = pressure.size
    fixed_mask = np.zeros(n, dtype=bool)
    for point in fixed_pressures:
        fixed_mask |= np.isclose(pressure, float(point), atol=1e-9, rtol=0.0)

    interior_mask = np.ones(n, dtype=bool)
    interior_mask[0] = False
    interior_mask[-1] = False
    preferred_mask = interior_mask & ~fixed_mask
    if preferred_mask.sum() < 2:
        preferred_mask = interior_mask.copy()

    selected: list[int] = []

    temp_min_index = _select_extreme_index(
        temperature,
        mask=preferred_mask,
        kind="min",
    )
    if temp_min_index is None:
        raise ValueError("Could not select a temperature minimum for broken-stick sampling.")
    selected.append(temp_min_index)

    deep_mask = preferred_mask & (pressure >= DEEP_TEMPERATURE_MIN_PRESSURE)
    deep_mask[temp_min_index] = False
    if not np.any(deep_mask):
        deep_mask = preferred_mask.copy()
        deep_mask[temp_min_index] = False
    deep_max_index = _select_extreme_index(
        temperature,
        mask=deep_mask,
        kind="max",
    )
    if deep_max_index is None or deep_max_index == temp_min_index:
        fallback_mask = interior_mask.copy()
        fallback_mask[temp_min_index] = False
        deep_max_index = _select_extreme_index(
            temperature,
            mask=fallback_mask,
            kind="max",
        )
    if deep_max_index is not None and deep_max_index not in selected:
        selected.append(deep_max_index)

    while len(selected) < n_broken_points:
        control = np.array(sorted({0, n - 1, *selected}), dtype=np.int64)
        fit = np.interp(pressure, pressure[control], temperature[control])
        residual = np.abs(temperature - fit)

        remaining = interior_mask.copy()
        remaining[control] = False
        remaining[selected] = False
        remaining &= ~fixed_mask
        if not np.any(remaining):
            remaining = interior_mask.copy()
            remaining[control] = False
            remaining[selected] = False
        if not np.any(remaining):
            break

        next_index = _select_max_residual_index(residual, remaining)
        if next_index is None:
            break
        selected.append(next_index)

    points = np.concatenate(
        [
            np.asarray([pressure[0], pressure[-1]], dtype=float),
            np.asarray(fixed_pressures, dtype=float),
            pressure[np.asarray(selected, dtype=np.int64)],
        ]
    )
    return np.unique(np.sort(points))


def _select_extreme_index(
    values: FloatArray,
    *,
    mask: NDArray[np.bool_],
    kind: str,
) -> int | None:
    candidates = np.flatnonzero(mask)
    if candidates.size == 0:
        return None
    candidate_values = values[candidates]
    if kind == "min":
        extreme = float(np.nanmin(candidate_values))
        tied = candidates[np.isclose(candidate_values, extreme, atol=1e-12, rtol=0.0)]
        if tied.size == 0:
            return int(candidates[int(np.argmin(candidate_values))])
        return int(tied[0])
    if kind == "max":
        extreme = float(np.nanmax(candidate_values))
        tied = candidates[np.isclose(candidate_values, extreme, atol=1e-12, rtol=0.0)]
        if tied.size == 0:
            return int(candidates[int(np.argmax(candidate_values))])
        return int(tied[-1])
    raise ValueError(f"Unknown extreme kind: {kind!r}")


def _select_max_residual_index(
    residual: FloatArray,
    mask: NDArray[np.bool_],
) -> int | None:
    candidates = np.flatnonzero(mask)
    if candidates.size == 0:
        return None
    candidate_residuals = residual[candidates]
    if candidate_residuals.size == 0:
        return None
    return int(candidates[int(np.argmax(candidate_residuals))])
