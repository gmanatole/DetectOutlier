"""Group before splitting. A float directory or a tag file is one sampling unit."""

from __future__ import annotations

import re
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from ..netcdf_backend import _get_qc


@dataclass(frozen=True)
class Instrument:
    kind: str
    key: str
    files: tuple[Path, ...]
    fr1: Path | None = None
    hr1: Path | None = None


@dataclass
class Cast:
    path: Path
    row: int
    pressure: np.ndarray
    ts: np.ndarray  # [level, (in-situ temperature, practical salinity)]
    day: float | None = None
    cycle: int | None = None
    lat: float | None = None
    lon: float | None = None
    ascent_speed: float | None = None


def _natural(path: Path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", str(path))]


_PRODUCT = re.compile(r"(.*?)(lr0|lr1|hr0|hr1|hr2|fr0|fr1)(?:[_.-]?prof(?:iles?)?)?$", re.I)


def _meop_sources(root: Path, paired: bool):
    """Only LR0 can start a trajectory. Resolve companion products before splitting."""
    products = defaultdict(dict)
    paths = root.parent.glob("*.nc") if root.is_file() else root.rglob("*.nc")
    for path in sorted(paths, key=_natural):
        match = _PRODUCT.fullmatch(path.stem)
        if not match:
            continue
        tag, product = match.groups()
        product = product.lower()
        if product not in ("lr0", "fr1", "hr1"):
            continue
        key = (path.parent, tag.lower().rstrip("_.-"))
        if product in products[key]:
            raise ValueError(f"Ambiguous {product} for {key}: {path}")
        products[key][product] = path

    for group in products.values():
        lr0 = group.get("lr0")
        if lr0 is None or (root.is_file() and root != lr0):
            continue
        if paired and len(group) == 1:
            warnings.warn(f"Skipping {lr0}: no FR1 or HR1 target", stacklevel=2)
            continue
        yield Instrument("meop", f"meop:{lr0}", (lr0,), group.get("fr1"), group.get("hr1"))


def discover(
    argo_root: Path | None = None, meop_root: Path | None = None, *, paired: bool = False
) -> list[Instrument]:
    result = []
    if argo_root is not None:
        root = Path(argo_root).resolve()
        files = [root] if root.is_file() else sorted(root.rglob("*.nc"), key=_natural)
        if not files:
            raise ValueError(f"No NetCDF files under {root}")
        groups = defaultdict(list)
        for file in files:
            # A mixed directory must never route MEOP products into Argo degradation.
            if _PRODUCT.fullmatch(file.stem):
                continue
            if (file.parent / "profiles").is_dir():
                continue
            folder = file.parent
            identity = folder.parent if folder.name == "profiles" else folder
            key = identity.name if re.fullmatch(r"\d{5}|\d{7}", identity.name) else str(folder)
            groups[key].append(file)
        result.extend(Instrument("argo", f"argo:{key}", tuple(v)) for key, v in groups.items())
    if meop_root is not None:
        sources = list(_meop_sources(Path(meop_root).resolve(), paired))
        if not sources:
            requirement = " with FR1 or HR1 targets" if paired else ""
            raise ValueError(f"No MEOP LR0 files{requirement} under {meop_root}")
        result.extend(sources)
    if not result:
        raise ValueError("Supply --argo-root and/or --meop-root with profile files")
    return result


def split_instruments(sources: list[Instrument], fraction: float, seed: int):
    if not 0 <= fraction < 1:
        raise ValueError("Validation fraction must be in [0, 1)")
    if fraction == 0 or len(sources) == 1:
        return sources, []
    # Keep both platforms in training, even if there is just one tag or one float.
    by_kind = defaultdict(list)
    for source in sources:
        by_kind[source.kind].append(source)
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for group in by_kind.values():
        count = min(len(group) - 1, max(1, round(fraction * len(group))))
        order = rng.permutation(len(group))
        train.extend(group[i] for i in order[count:])
        validation.extend(group[i] for i in order[:count])
    return train, validation


def _values(var):
    return np.ma.asarray(var[:], dtype=float).filled(np.nan)


def _rows(var, values):
    # Some files store levels first. Accept single-profile 1-D arrays as well.
    if var.dimensions and var.dimensions[0].upper() == "N_LEVELS" and values.ndim == 2:
        values = values.T
    return np.atleast_2d(values)


def _read_file(path: Path, adjusted: bool, qc: bool, min_levels: int, *, meop=False) -> list[Cast]:
    with Dataset(path) as ds:
        fields = []
        for base in ("PRES", "TEMP", "PSAL"):
            name = base + "_ADJUSTED" if adjusted else base
            if base == "PRES" and name not in ds.variables:
                name = base
            names = [name]
            if meop:
                # MEOP exports can populate only one of the two T/S field families.
                names = [base + "_ADJUSTED", base] if adjusted else [base, base + "_ADJUSTED"]
            for name in names:
                if name in ds.variables:
                    var = ds[name]
                    values = _rows(var, _values(var))
                    if not meop or np.isfinite(values).any():
                        break
            else:
                raise KeyError(f"Missing or empty {base}")
            if qc:
                for flag in (name + "_QC", base + "_QC"):
                    flags = _get_qc(ds, flag)
                    if flags is not None:
                        flags = _rows(ds[flag], flags)
                        values[~np.isin(flags, (1, 2))] = np.nan
                        break
            fields.append(values)
        data = np.stack(np.broadcast_arrays(*fields), axis=-1)
        meta = {
            k: _values(ds[k]).reshape(-1)
            for k in ("JULD", "CYCLE_NUMBER", "LATITUDE", "LONGITUDE", "ASCENT_SPEED")
            if k in ds.variables
        }

    def number(key, i):
        values = meta.get(key)
        if values is not None and i < len(values) and np.isfinite(values[i]):
            return float(values[i])
        return None

    casts = []
    for i, block in enumerate(data):
        valid = block[np.isfinite(block).all(axis=1) & (block[:, 0] >= 0)]
        p, index = np.unique(valid[:, 0], return_index=True)
        if len(p) < min_levels:
            continue
        cycle = number("CYCLE_NUMBER", i)
        lat, lon = number("LATITUDE", i), number("LONGITUDE", i)
        if lat is None or lon is None or abs(lat) > 90 or not -180 <= lon <= 360:
            lat = lon = None
        casts.append(
            Cast(
                path,
                i,
                p,
                valid[index, 1:],
                number("JULD", i),
                int(cycle) if cycle is not None else None,
                lat,
                lon,
                number("ASCENT_SPEED", i),
            )
        )
    return casts


def read_instrument(source: Instrument, *, adjusted=True, qc=True, min_levels=5) -> list[Cast]:
    casts = []
    for path in source.files:
        try:
            if source.kind == "meop":
                casts.extend(_read_file(path, False, False, min_levels, meop=True))
            else:
                casts.extend(_read_file(path, adjusted, qc, min_levels))
        except (OSError, KeyError) as exc:
            warnings.warn(f"Skipping {path}: {exc}", stacklevel=2)
    if not casts:
        raise ValueError(f"No usable {'adjusted' if adjusted else 'raw'} casts in {source.key}")
    # Stable ties preserve natural file order and the original row index.
    if all(c.cycle is not None for c in casts):
        casts.sort(key=lambda c: c.cycle)
    if all(c.day is not None for c in casts):
        casts.sort(key=lambda c: c.day)
    return casts


def _match_profiles(inputs, targets):
    """Unique one-to-one dive matches. Never assume that the row orders agree."""
    by_cycle, by_time = defaultdict(list), []
    for ref in targets:
        if ref.cycle is not None:
            by_cycle[ref.cycle].append(ref)
        if ref.day is not None:
            by_time.append(ref)
    by_time.sort(key=lambda c: c.day)
    days = np.array([c.day for c in by_time])
    tolerance = 60 / 86400  # JULD in days
    proposals = defaultdict(list)
    for i, cast in enumerate(inputs):
        candidates = by_cycle[cast.cycle]
        if cast.day is not None and by_time:
            left, right = np.searchsorted(days, [cast.day - tolerance, cast.day + tolerance])
            options = by_time[left:right]
            same = [c for c in options if cast.cycle is not None and c.cycle == cast.cycle]
            candidates = same or options or [c for c in candidates if c.day is None]
        if len(candidates) == 1:
            ref = candidates[0]
            if min(ref.pressure[-1], cast.pressure[-1]) > max(ref.pressure[0], cast.pressure[0]):
                proposals[ref.row].append((i, ref))
    return dict(items[0] for items in proposals.values() if len(items) == 1)


def paired_casts(source: Instrument, casts: list[Cast]):
    """Prefer a recovered, corrected dive. Fill unmatched dives from HR1 if available."""
    matches = {}
    for path in (source.fr1, source.hr1):
        if path is None or len(matches) == len(casts):
            continue
        try:
            targets = _read_file(path, True, False, 2, meop=True)
        except (OSError, KeyError, ValueError) as exc:
            warnings.warn(f"Skipping target {path}: {exc}", stacklevel=2)
            continue
        for i, ref in _match_profiles(casts, targets).items():
            matches.setdefault(i, ref)
    if len(matches) != len(casts):
        warnings.warn(
            f"{source.key}: {len(casts) - len(matches)} LR0 dives without a unique "
            "overlapping FR1/HR1 match",
            stacklevel=2,
        )
    indices = sorted(matches)
    return [casts[i] for i in indices], [matches[i] for i in indices]
