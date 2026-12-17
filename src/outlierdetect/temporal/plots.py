"""Headless epoch figures. Keep just one full trajectory per platform for plotting."""

from __future__ import annotations

from copy import copy
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from .examples import PARAMETERS, Trajectories, collate

BLUE = "#126291"
ORANGE = "#bb511e"
TEAL = "#007d70"
UNITS = ("°C", "°C / 1000 dbar", "PSU", "PSU / 1000 dbar", "°C", "PSU")
SPLITS = {"train": BLUE, "validation": ORANGE}


def _figure(rows, cols, title, size):
    fig = Figure(figsize=size, layout="constrained")
    fig.suptitle(title, fontsize=15, fontweight="bold", color="#163047")
    axes = fig.subplots(rows, cols, squeeze=False)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    return fig, axes


def _losses(directory, history):
    fig, axes = _figure(2, 4, "Optimization by epoch", (14, 6))
    for ax, name in zip(
        axes.flat,
        ("total", "bias", "drift", "paired", "point", "profile", "reconstruction", "stability"),
        strict=True,
    ):
        ax.set_title(name.title(), loc="left", fontsize=11)
        for part, color in SPLITS.items():
            if part in history[-1]:
                ax.plot(
                    [row["epoch"] for row in history],
                    [row[part][name] for row in history],
                    color=color,
                    marker=".",
                    label=part,
                )
    axes[0, 0].legend(frameon=False)
    fig.savefig(directory / "losses.png", dpi=120)


def _calibration(directory, stats):
    data = {
        part: np.array(s.groups["overall"].params)
        for part, s in stats.items()
        if s.groups["overall"].params
    }
    if not data:
        return
    fig, axes = _figure(3, 6, "Argo   /   Known synthetic errors and recovery", (18, 11))
    for i, (name, unit) in enumerate(zip(PARAMETERS, UNITS, strict=True)):
        scatter, hist, uncertainty = axes[:, i]
        scatter.set_title(f"{name.replace('_', ' ').title()}   ({unit})", fontsize=10)
        for part, values in data.items():
            truth, pred, std = values[:, :, i].T
            color = SPLITS[part]
            scatter.scatter(truth, pred, color=color, alpha=0.5, s=10, label=part)
            hist.hist(
                pred - truth,
                bins=min(30, max(2, len(pred))),
                histtype="step",
                linewidth=1.6,
                color=color,
                weights=np.ones(len(pred)) / len(pred),
            )
            groups = np.array_split(np.argsort(std), min(10, len(std)))

            def rms(v, idx):
                return np.sqrt(np.mean(v[idx] ** 2))

            uncertainty.plot(
                [rms(std, g) for g in groups],
                [rms(pred - truth, g) for g in groups],
                color=color,
                marker=".",
                linewidth=1,
            )
        for ax in (scatter, uncertainty):
            x, y = ax.get_xlim(), ax.get_ylim()
            limits = min(x[0], y[0]), max(x[1], y[1])
            ax.plot(limits, limits, ls="--", color="#78828b", lw=1)
            ax.set(xlim=limits, ylim=limits)
        scatter.set_xlabel("Injected")
        hist.set_xlabel("Prediction − truth")
        uncertainty.set_xlabel("Predicted RMS σ")
    axes[0, 0].set_ylabel("Predicted")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].set_ylabel("Fraction")
    axes[2, 0].set_ylabel("Empirical RMSE")
    fig.savefig(directory / "calibration.png", dpi=120)


def _depth(directory, record):
    for part in SPLITS:
        if part not in record:
            continue
        scores = record[part]["scores"]
        names = [name for name in ("overall", "argo", "meop", "fr1", "hr1") if name in scores]
        fig, axes = _figure(
            2,
            len(names),
            f"{part.title()}   /   RMSE by pressure (50 dbar bins)",
            (max(8, 3.4 * len(names)), 8),
        )
        for col, name in enumerate(names):
            by_depth = scores[name]["rmse_by_dbar"]
            for row, channel in enumerate(("t", "s")):
                ax = axes[row, col]
                for stage, color, style in (
                    ("observed", ORANGE, "--"),
                    ("corrected", BLUE, "-"),
                    ("baseline", "#67508b", "--"),
                    ("reconstruction", TEAL, "-"),
                ):
                    points = [
                        (vals[stage][channel], float(depth) + 25)
                        for depth, vals in by_depth.items()
                        if stage in vals
                    ]
                    if points:
                        ax.plot(
                            *zip(*points, strict=True),
                            ls=style,
                            lw=1.4,
                            color=color,
                            marker=".",
                            ms=4,
                            label=stage,
                        )
                ax.set_xlabel("T (°C)" if row == 0 else "S (PSU)")
                ax.invert_yaxis()
                if col == 0:
                    ax.set_ylabel("Pressure (dbar)")
            axes[0, col].set_title(name.upper(), fontsize=11)
        axes[0, 0].legend(fontsize=8, frameon=False)
        fig.savefig(directory / f"pressure_{part}.png", dpi=120)


@torch.inference_mode()
def _trajectory(directory, model, args, source, part):
    options = copy(args)
    options.max_profiles = 0
    options.examples_per_instrument = 1
    ex = next(iter(Trajectories([source], options, 0)), None)
    if ex is None:
        return False
    batch = {k: v.to(args.device) for k, v in collate([ex]).items()}
    output = {k: v[0].cpu().numpy() for k, v in model(batch).items()}
    mask = batch["native_mask"][0].cpu().numpy()
    residual = (batch["observed"] - batch["native_truth"])[0].cpu().numpy()
    title = f"{source.kind.upper()}   /   {part}   /   {Path(source.files[0]).name if source.kind == 'meop' else source.key.split(':')[-1][-35:]}"
    fig, axes = _figure(2, 2, title, (12, 7))
    n = len(ex.rows)
    idx = np.arange(n)
    for j, unit in enumerate(("T (°C)", "S (PSU)")):
        ax, err = axes[j]
        age = batch["meta"][0, :, 0].cpu().numpy()
        pred = output["params"]
        ax.plot(idx, pred[2 * j] + pred[4 + j] * age, label="Estimated", color=BLUE)
        if ex.parameters is not None:
            ax.plot(
                idx,
                ex.parameters[2 * j] + ex.parameters[4 + j] * age,
                label="Injected",
                ls="--",
                color=ORANGE,
            )
        ax.set(ylabel=unit, title="Surface bias including drift", xlabel="Cast index")
        for stage, values, color in (
            ("Input", residual, ORANGE),
            ("Corrected", residual - output["delta"], TEAL),
        ):
            mse = np.where(mask, values[:, :, j] ** 2, 0).sum(1) / np.maximum(mask.sum(1), 1)
            err.plot(idx, np.where(mask.any(1), np.sqrt(mse), np.nan), label=stage, color=color)
        err.set(title="RMSE against target at measured levels", xlabel="Cast index", ylabel=unit)
        for a in (ax, err):
            a.legend(frameon=False, fontsize=8)
    fig.savefig(directory / f"trajectory_{source.kind}.png", dpi=120)

    chosen = np.random.default_rng(args.seed).choice(n, min(n, 3), replace=False)
    fig, axes = _figure(2, len(chosen), title, (4.5 * len(chosen), 8))
    for col, i in enumerate(chosen):
        row = ex.rows[i]
        grid = row["grid"]
        ref = ("Original", "FR1", "HR1")[int(row["product"])]
        for j, unit in enumerate(("T (°C)", "S (PSU)")):
            ax = axes[j, col]
            mu = output["reconstruction"][i, :, j]
            half = 1.96 * output["reconstruction_std"][i, :, j]
            ax.fill_betweenx(grid, mu - half, mu + half, color=BLUE, alpha=0.13)
            ax.plot(mu, grid, color=BLUE, label="Reconstruction")
            ax.plot(
                np.where(row["grid_mask"], row["truth"][:, j], np.nan), grid, color=TEAL, label=ref
            )
            ax.scatter(row["observed"][:, j], row["pressure"], s=9, color=ORANGE, label="Input")
            ax.set(xlabel=unit, ylabel="Pressure (dbar)")
            if j == 0:
                ax.set_title(f"Cast {i}", fontsize=11)
                ax.legend(frameon=False, fontsize=8)
            ax.invert_yaxis()
    fig.savefig(directory / f"profiles_{source.kind}.png", dpi=120)
    return True


def plot_epoch(directory, model, args, history, record, stats, training, validation):
    _losses(directory, history)
    _calibration(directory, stats)
    _depth(directory, record)
    model.eval()
    for kind in ("argo", "meop"):
        for part, sources in (("validation", validation), ("train", training)):
            selected = [s for s in sources if s.kind == kind]
            if any(_trajectory(directory, model, args, s, part) for s in selected):
                break
