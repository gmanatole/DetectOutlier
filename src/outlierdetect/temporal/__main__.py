"""Run with python -m outlierdetect.temporal train|predict --help."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .examples import LEVEL_FEATURES, META_FEATURES, PARAMETERS, Trajectories, collate, make_example
from .metrics import EpochMetrics
from .model import TemporalNet, sequence_losses
from .sources import discover, read_instrument, split_instruments

FORMAT = "temporal-surface-v1"


def run_epoch(model, dataset, optimizer=None):
    args = dataset.args
    loader = DataLoader(
        dataset, batch_size=args.batch_size, collate_fn=collate, num_workers=args.workers
    )
    model.train(optimizer is not None)
    stats = EpochMetrics()
    count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            batch = {key: value.to(args.device) for key, value in batch.items()}
            out = model(batch)
            terms = sequence_losses(out, batch)
            metrics = {k: v.mean() for k, v in terms.items()}
            if not torch.isfinite(metrics["total"]):
                raise FloatingPointError("Non-finite temporal loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                metrics["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            n = len(batch["target"])
            count += n
            stats.update(batch, out, terms)
    if not count:
        raise ValueError("No eligible trajectories. Check the input variables, split and QC flags.")
    report = stats.report()
    overall = report["overall"]
    return {
        "sequences": count,
        **overall["loss"],
        **{"mae_" + k: v["mae"] for k, v in overall["calibration"].items()},
        "scores": report,
    }, stats


def train(args, sources):
    torch.manual_seed(args.seed)
    training, validation = split_instruments(sources, args.val_fraction, args.seed)
    if not validation:
        warnings.warn("No independent validation instruments", stacklevel=2)
    print(f"Train: {len(training)} instruments, validation: {len(validation)}", flush=True)
    config = {"width": args.width, "layers": args.layers}
    model = TemporalNet(**config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    report_dir = args.output.with_suffix(args.output.suffix + ".reports")
    report_dir.mkdir(exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        summary, train_stats = run_epoch(model, Trajectories(training, args, epoch), optimizer)
        record = {"epoch": epoch, "train": summary}
        plot_stats = {"train": train_stats}
        if validation:
            record["validation"], plot_stats["validation"] = run_epoch(
                model, Trajectories(validation, args, 0)
            )
        directory = report_dir / f"epoch_{epoch:03d}"
        directory.mkdir(exist_ok=True)
        (directory / "metrics.json").write_text(
            json.dumps(record, indent=2, allow_nan=False), encoding="utf-8"
        )
        compact = {
            "epoch": epoch,
            **{
                part: {k: v for k, v in record[part].items() if k != "scores"}
                for part in plot_stats
            },
        }
        print(json.dumps(compact, allow_nan=False), flush=True)
        history.append(compact)
        torch.save(
            {
                "format": FORMAT,
                "model": model.state_dict(),
                "config": config,
                "grid_size": args.grid_size,
                "level_features": LEVEL_FEATURES,
                "meta_features": META_FEATURES,
                "parameters": PARAMETERS,
                "history": history,
                "options": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "training": [s.key for s in training],
                "validation": [s.key for s in validation],
            },
            args.output,
        )
        if args.plots:
            from .plots import plot_epoch

            plot_epoch(directory, model, args, history, record, plot_stats, training, validation)


@torch.inference_mode()
def predict_instrument(model, source, casts, grid_size):
    example = make_example(casts, source.kind, grid_size=grid_size)
    device = next(model.parameters()).device
    batch = {k: v.to(device) for k, v in collate([example]).items()}
    out = {k: v[0].cpu() for k, v in model(batch).items()}
    profiles = []
    for i, cast in enumerate(casts):
        n = len(cast.pressure)
        profiles.append(
            {
                "file": str(cast.path),
                "row": cast.row,
                "juld": cast.day,
                "cycle": cast.cycle,
                "age": float(example.rows[i]["meta"][0]),
                "pressure": cast.pressure.tolist(),
                "observed_ts": cast.ts.tolist(),
                "profile_bad": out["profile_logits"][i].sigmoid().item(),
                "point_bad_t_s_density": out["point_logits"][i, :n].sigmoid().tolist(),
                "bias_ts": out["delta"][i, :n].tolist(),
                "corrected_ts": out["corrected"][i, :n].tolist(),
                "grid": example.rows[i]["grid"].tolist(),
                "reconstructed_ts": out["reconstruction"][i].tolist(),
                "reconstructed_std_ts": out["reconstruction_std"][i].tolist(),
            }
        )
    return {
        "instrument": source.key,
        "platform": source.kind,
        "params": dict(zip(PARAMETERS, out["params"].tolist(), strict=True)),
        "std": dict(zip(PARAMETERS, out["std"].tolist(), strict=True)),
        "profiles": profiles,
    }


def predict(args, sources):
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    if (
        ckpt.get("format") != FORMAT
        or ckpt["level_features"] != LEVEL_FEATURES
        or ckpt["meta_features"] != META_FEATURES
        or ckpt["parameters"] != PARAMETERS
    ):
        raise ValueError("Expected a compatible temporal checkpoint")
    model = TemporalNet(**ckpt["config"]).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    with args.output.open("x", encoding="utf-8") as stream:
        for source in sources:
            try:
                casts = read_instrument(source, adjusted=args.profile_type == "adjusted", qc=False)
            except ValueError as exc:
                warnings.warn(str(exc), stacklevel=2)
                continue
            result = predict_instrument(model, source, casts, ckpt["grid_size"])
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            print(f"{source.key}: {len(casts)} profiles", flush=True)
        if not stream.tell():
            raise ValueError("No usable trajectories for prediction")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    infer = commands.add_parser("predict")
    for cmd in (fit, infer):
        cmd.add_argument("--argo-root", type=Path, help="One float folder or a tree of folders")
        cmd.add_argument(
            "--meop-root",
            type=Path,
            help="LR0 file or tree of MEOP products. Training needs matching FR1 or HR1.",
        )
        cmd.add_argument("--device", default="cpu")
        cmd.add_argument(
            "--profile-type",
            choices=["raw", "adjusted"],
            default="adjusted" if cmd is fit else "raw",
        )
        cmd.add_argument("--output", type=Path, required=True, help="New checkpoint or JSONL path")
    infer.add_argument("--checkpoint", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=20)
    fit.add_argument("--batch-size", type=int, default=2, help="Sequences per batch")
    fit.add_argument("--max-profiles", type=int, default=64, help="Training window, 0 = full")
    fit.add_argument("--examples-per-instrument", type=int, default=1)
    fit.add_argument("--max-levels", type=int, default=128, help="Training only")
    fit.add_argument("--sparse-probability", type=float, default=0.5)
    fit.add_argument("--grid-size", type=int, default=80)
    fit.add_argument("--width", type=int, default=64)
    fit.add_argument("--layers", type=int, default=2, help="Layers per transformer")
    fit.add_argument("--lr", type=float, default=0.0005)
    fit.add_argument("--val-fraction", type=float, default=0.1)
    fit.add_argument("--seed", type=int, default=4)
    fit.add_argument("--workers", type=int, default=0)
    fit.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.command == "train":
        if (
            min(args.epochs, args.batch_size, args.examples_per_instrument, args.layers, args.width)
            < 1
            or args.width % 4
            or args.max_profiles < 0
            or args.max_profiles == 1
            or args.max_levels < 5
            or args.grid_size < 2
            or not 0 <= args.sparse_probability <= 1
        ):
            parser.error("Invalid sizes or probabilities. Width must be a positive multiple of 4.")
    if args.output.exists():
        parser.error(f"Choose a new output path. Already exists: {args.output}")
    sources = discover(args.argo_root, args.meop_root, paired=args.command == "train")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.command == "train":
        train(args, sources)
    else:
        predict(args, sources)


if __name__ == "__main__":
    main()
