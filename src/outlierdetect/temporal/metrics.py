"""Streaming diagnostics. Masks distinguish unavailable labels from negative examples."""

from __future__ import annotations

from collections import Counter, defaultdict

import gsw
import numpy as np
import torch

from .examples import PARAMETERS

CHANNELS = ("t", "s")
QC_TASKS = ("temperature", "salinity", "density", "profile")
SCORE_BINS = 4096
DEPTH_STEP = 50
DENSITY_THRESHOLD = 0.02


def _ratio(a, b):
    return float(a / b) if b else None


def _qc(hist):
    """Trapezoidal precision-recall area using bounded-memory score bins."""
    neg, pos = hist
    tp, fp = int(pos[SCORE_BINS // 2 :].sum()), int(neg[SCORE_BINS // 2 :].sum())
    n, m = int(pos.sum()), int(neg.sum())
    area = None
    if n and m:
        good, bad = pos[::-1].cumsum(), neg[::-1].cumsum()
        occupied = (pos + neg)[::-1] > 0
        precision = np.r_[1.0, good[occupied] / (good + bad)[occupied]]
        recall = np.r_[0.0, good[occupied] / n]
        area = float(np.sum(np.diff(recall) * (precision[:-1] + precision[1:]) / 2))
    return dict(
        n=n + m,
        positives=n,
        precision=_ratio(tp, tp + fp),
        recall=_ratio(tp, n),
        f1=_ratio(2 * tp, n + tp + fp),
        false_positive_rate=_ratio(fp, m),
        pr_auc=area,
    )


def calibration_scores(params):
    """Columns are [true, predicted, predicted std] per sequence and parameter."""
    result = {}
    if not len(params):
        return result
    for name, array in zip(PARAMETERS, np.array(params).transpose(2, 1, 0), strict=True):
        truth, pred, std = array
        err = pred - truth
        absolute = np.abs(err)
        variance = ((truth - truth.mean()) ** 2).sum()
        result[name] = dict(
            n=len(err),
            mae=float(absolute.mean()),
            rmse=float(np.sqrt((err**2).mean())),
            median_abs=float(np.median(absolute)),
            p90_abs=float(np.percentile(absolute, 90)),
            bias=float(err.mean()),
            r2=float(1 - (err**2).sum() / variance) if variance > 0 else None,
            coverage95=float((absolute <= 1.96 * std).mean()),
        )
    return result


def _inversions(ts, p, mask, coords):
    lon, lat = coords.T
    sal = np.where(mask, ts[..., 1], 35.0)
    temp = np.where(mask, ts[..., 0], 0.0)
    sa = gsw.SA_from_SP(sal, p, lon[:, None], lat[:, None])
    density = gsw.sigma0(sa, gsw.CT_from_t(sa, temp, p))
    pairs = mask[:, 1:] & mask[:, :-1]
    drop = np.where(pairs, -np.diff(density, axis=1), 0)
    usable = pairs.any(1) & np.isfinite(drop).all(1)
    return np.column_stack((usable, (drop > DENSITY_THRESHOLD).sum(1), np.maximum(drop.max(1), 0)))


def _class_counts(y, scores):
    labelled = y >= 0
    idx = np.minimum((scores[labelled] * SCORE_BINS).astype(int), SCORE_BINS - 1)
    return np.bincount(
        idx + y[labelled].astype(int) * SCORE_BINS, minlength=2 * SCORE_BINS
    ).reshape(2, SCORE_BINS)


class Summary:
    def __init__(self):
        self.n = 0
        self.n_profiles = 0
        self.loss = Counter()
        self.params = []
        self.qc = {k: np.zeros((2, SCORE_BINS), dtype=np.int64) for k in QC_TASKS}
        self.squares = defaultdict(lambda: np.zeros(3))
        self.by_depth = defaultdict(lambda: defaultdict(lambda: np.zeros(3)))
        self.inversions = defaultdict(lambda: np.zeros(4))
        self.controls = 0
        self.covered = np.zeros(2)

    def errors(self, name, err, pressure, mask, depth=True):
        values = err[mask].astype(float) ** 2
        if not len(values):
            return
        self.squares[name] += np.r_[len(values), values.sum(0)]
        if depth:
            bins = (pressure[mask] / DEPTH_STEP).astype(int)
            unique, ids = np.unique(bins, return_inverse=True)
            rows = np.column_stack(
                (
                    np.bincount(ids),
                    np.bincount(ids, weights=values[:, 0]),
                    np.bincount(ids, weights=values[:, 1]),
                )
            )
            for index, row in zip(unique, rows, strict=True):
                self.by_depth[int(index) * DEPTH_STEP][name] += row

    def accumulate(self, rows, b, inversions):
        self.n_profiles += int(rows.sum())
        levels = b["level_mask"][rows]
        native = b["native_mask"][rows] & levels
        grid = b["grid_mask"][rows]
        for name in ("observed", "corrected"):
            self.errors(name, b[name][rows] - b["native_truth"][rows], b["pressure"][rows], native)
        for name in ("baseline", "reconstruction"):
            self.errors(name, b[name][rows] - b["truth"][rows], b["grid"][rows], grid)
        self.covered += (
            np.abs(b["reconstruction"][rows] - b["truth"][rows])[grid]
            <= 1.96 * b["reconstruction_std"][rows][grid]
        ).sum(0)
        points = b["point_target"][rows][levels]
        prob = b["point_scores"][rows][levels]
        for i, k in enumerate(QC_TASKS[:3]):
            self.qc[k] += _class_counts(points[:, i], prob[:, i])
        self.qc["profile"] += _class_counts(b["profile_target"][rows], b["profile_scores"][rows])
        for name, data in inversions.items():
            selected = data[rows]
            possible = selected[selected[:, 0] > 0]
            if len(possible):
                v = self.inversions[name]
                v[:3] += [len(possible), possible[:, 1].sum(), (possible[:, 1] == 0).sum()]
                v[3] = max(v[3], possible[:, 2].max())

    def report(self):
        def rmse(stats):
            return {
                k: dict(n=int(v[0]), t=float(np.sqrt(v[1] / v[0])), s=float(np.sqrt(v[2] / v[0])))
                for k, v in stats.items()
                if v[0]
            }

        errors = rmse(self.squares)
        skill = {}
        for after, before in (("corrected", "observed"), ("reconstruction", "baseline")):
            if after in errors:
                skill[after] = {
                    k: 1 - errors[after][k] / errors[before][k] if errors[before][k] else None
                    for k in CHANNELS
                }
        return {
            "sequences": self.n,
            "profiles": self.n_profiles,
            "loss": {k: v / self.n for k, v in self.loss.items()},
            "calibration": calibration_scores(self.params),
            "zero_bias_sequences": self.controls,
            "rmse": errors,
            "skill": skill,
            "rmse_by_dbar": {str(k): rmse(v) for k, v in sorted(self.by_depth.items())},
            "qc": {k: _qc(hist) for k, hist in self.qc.items() if hist.sum()},
            "reconstruction_coverage95": {
                k: _ratio(n, errors.get("reconstruction", {}).get("n", 0))
                for k, n in zip(CHANNELS, self.covered, strict=True)
            },
            "stability": {
                k: dict(
                    profiles=int(n),
                    inversions=int(inv),
                    max_drop=float(maximum),
                    stable_fraction=_ratio(stable, n),
                )
                for k, (n, inv, stable, maximum) in self.inversions.items()
            },
        }


class EpochMetrics:
    def __init__(self):
        self.groups = defaultdict(Summary)

    @torch.no_grad()
    def update(self, batch, out, terms):
        valid = batch["profile_mask"]
        keys = (
            "grid",
            "pressure",
            "native_truth",
            "native_mask",
            "truth",
            "grid_mask",
            "product",
            "observed",
            "baseline",
            "level_mask",
            "lonlat",
            "profile_target",
            "point_target",
        )
        b = {k: batch[k][valid].cpu().numpy() for k in keys}
        for k in ("corrected", "reconstruction", "reconstruction_std"):
            b[k] = out[k][valid].cpu().numpy()
        b["point_scores"] = out["point_logits"][valid].sigmoid().cpu().numpy()
        b["profile_scores"] = out["profile_logits"][valid].sigmoid().cpu().numpy()
        inv = {
            k: _inversions(b[k], b["pressure"], b["level_mask"], b["lonlat"])
            for k in ("observed", "corrected")
        }
        for k in ("baseline", "reconstruction"):
            inv[k] = _inversions(b[k], b["grid"], np.ones_like(b["grid_mask"]), b["lonlat"])
        ids = np.nonzero(valid.cpu().numpy())[0]
        truth = batch["target"].cpu().numpy()
        params = torch.stack((batch["target"], out["params"], out["std"]), 1).cpu().numpy()
        controls = (truth == 0).all(1)
        products = b["product"]
        for name, rows in (
            ("overall", ids >= 0),
            ("argo", products == 0),
            ("meop", products > 0),
            ("fr1", products == 1),
            ("hr1", products == 2),
        ):
            if not rows.any():
                continue
            group = self.groups[name]
            indices = np.unique(ids[rows])
            group.n += len(indices)
            if name not in ("fr1", "hr1"):
                group.loss.update(
                    {k: float(v.detach().cpu().numpy()[indices].sum()) for k, v in terms.items()}
                )
            known = indices[np.isfinite(truth[indices]).all(1)]
            group.params.extend(params[known].astype(float))
            group.controls += int(controls[indices].sum())
            zero = rows & controls[ids]
            if zero.any():
                group.errors(
                    "spurious_correction",
                    b["observed"][zero] - b["corrected"][zero],
                    b["pressure"][zero],
                    b["level_mask"][zero],
                    depth=False,
                )
            group.accumulate(rows, b, inv)

    def report(self):
        return {key: summary.report() for key, summary in self.groups.items()}
