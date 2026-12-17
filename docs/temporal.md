# Temporal calibration for Argo and MEOP

Run this separate pipeline from the repository root with the project's `train` and
`io` dependencies installed. The original CLI, TOML file, checkpoints and input
NetCDFs stay unchanged. There is no climatology lookup. Paired MEOP targets are used only for supervision and evaluation.

## Quick start (PowerShell)

Replace the two example roots with your data directories. Either root can be
omitted to run one platform alone. Choose fresh output filenames for each run.

```powershell
$env:PYTHONPATH = "src"
python -m outlierdetect.temporal train --argo-root E:\ARGO --meop-root E:\MEOP --epochs 20 --output checkpoints/temporal.pt
python -m outlierdetect.temporal predict --argo-root E:\ARGO --meop-root E:\MEOP --checkpoint checkpoints/temporal.pt --output artifacts/temporal.jsonl
```

For Argo, training defaults to QC-filtered adjusted profiles and prediction to raw measurements
without QC filtering. Use `--profile-type adjusted` for prediction on adjusted
data or `--profile-type raw` for training only if the raw inputs are trusted.
MEOP always reads LR0 as input. Use `train --help` or `predict --help` for options. Old single-profile checkpoints
are incompatible.

## Input and sampling

- Each Argo directory of cycle files is a float. Trees containing
  `<WMO>/profiles/*.nc` are supported. The reader skips aggregate files beside
  a `profiles` directory and combines repeated five- or seven-digit WMO folders
  across years. Use a single archive version to avoid duplicate casts.
- A MEOP tag is one group of files in the same folder. Product suffixes are
  case insensitive, for example `tag_lr0_prof.nc`, `tag_fr1_prof.nc`,
  `tag_hr1_prof.nc` or `tag-LR0.nc`. Supply a directory tree or one LR0 path.
  Keep a single version of each product per tag. LR1, HR0, HR2 and FR0 are ignored.
  Argo discovery skips all recognized MEOP products in mixed directories.
  Prediction also accepts LR0 without a target. Training skips unpaired tags.
- Both readers expect Argo-style `PRES`, `TEMP`, `PSAL` or their `_ADJUSTED`
  variants. LR0 uses raw fields preferentially. FR1 and HR1 use adjusted fields
  preferentially. If a preferred field is absent or entirely empty the MEOP reader
  uses its counterpart. The Argo profile-type and QC switches do not alter MEOP.
  Adjusted pressure falls back to `PRES` if absent. Argo training accepts
  flags 1 and 2 where QC fields exist. Arrays may be one-dimensional or
  profile-by-level, with reversed axes supported for `N_LEVELS` first.
  Both paths retain sorted, unique, nonnegative pressures with finite paired
  T/S and at least five levels. Keep files for different floats in separate folders.
- Match LR0 dives to corrected recovered FR1 casts first, then use HR1 for dives
  without an eligible FR1 match. Require a unique match within 60 seconds using
  `JULD` (prefer the same cycle), or a unique `CYCLE_NUMBER` when time is
  unavailable. Ambiguous, unmatched or non-overlapping dives are skipped.
  A target needs at least two valid levels. Only pressures within the target
  range contribute to T/S losses and error metrics. HR1 is interpolated from
  low-resolution observations, so it has a different interpretation from FR1.
- Order is by `JULD` (days) when complete, otherwise by `CYCLE_NUMBER` when
  complete, then natural filename and original row order. The model uses elapsed
  time, time gaps, relative position in the sequence, inter-cast distance when
  coordinates are present, optional per-cast `ASCENT_SPEED`, depth, sampling
  density and a platform indicator. Absolute coordinates are used for distance
  and TEOS-10 calculations only.
- Validation holds out whole instruments within each platform before drawing
  windows. A platform with only one instrument stays in training. Each training
  instrument needs at least two usable profiles. Validation repeats the same
  windows and Argo perturbations across epochs. Training draws fresh windows. Check warnings for
  missing variables, skipped files and instruments.
- A batch contains two sequences by default. Each example is one contiguous
  window of up to 64 profiles. Use `--max-profiles 0` for full deployments or
  `--examples-per-instrument 4` to sample four windows per epoch.
  `--max-levels 128` and `--sparse-probability 0.5` control Argo degradation
  only. LR0 observations are never synthetically degraded or thinned. Prediction retains all
  eligible levels and uses the full sequence. Attention cost grows quadratically
  with the number of levels and with the number of profiles on their respective axes.

## What the model learns

The first transformer encodes vertical structure and scores bad T, bad S,
density inconsistency and profile corruption. The second transformer operates
on the ordered sequence of profile embeddings. It predicts one set of six
parameters per instrument with marginal standard deviations. Both platforms
share the same weights and feature definitions. Each sequence has equal weight.
MEOP directly supervises corrected LR0 measurements with a robust T/S loss and
the reconstructed grid with a probabilistic loss against FR1 or HR1. The input
density inconsistency label is computed on both platforms. Parameter and drift
labels, spike labels and whole-profile QC labels are available only for Argo.
These loss terms are masked for MEOP. MEOP alone cannot supervise those QC heads
or validate absolute parameter uncertainty.

For X equal to T (°C) or S (practical salinity), the predicted instrument error is

```text
bias_X(p, u) = offset_X + slope_X * p / 1000 + drift_X * u
corrected_X  = observed_X - bias_X
```

The offset is at **0 dbar** at the first cast. The slope is per **1,000 dbar**,
independent of dive depth. Drift is total linear change over the sequence.
The age u runs from 0 to 1 using elapsed days or relative cast index when dates
are incomplete or tied throughout. A single cast has age zero and cannot
constrain drift.

The Argo simulator draws the shared parameters once per example, including zero-bias
and zero-drift controls. It adds independent observation noise, spikes, pressure
perturbations, missing levels, whole-profile corruption and a simplified ascent
lag proxy. The lag proxy is a training perturbation, not a sensor response model.
The clean target is the uncorrupted source profile interpolated over the sampled
pressure range. For sparse input sources this interpolation cannot recover
unobserved fine structure.

The decoder combines interpolated level embeddings, temporal context and a
bias-corrected interpolation of observed T/S. Training combines classification
losses, Gaussian negative log likelihood for bias, drift and reconstruction,
and a linearized TEOS-10 density inversion penalty. The penalty encourages stability
without guaranteeing it. The terminal prints losses and mean absolute parameter
errors in physical units. The checkpoint is refreshed each epoch with model
weights, training options, split membership and metric history.

## Epoch diagnostics

For a checkpoint `checkpoints/temporal.pt`, each epoch writes
`checkpoints/temporal.pt.reports/epoch_001/metrics.json` and figures.
Use `--no-plots` to keep the numerical reports only. Each split has a `scores`
section with overall, Argo and MEOP results when present. FR1 and HR1 subsets
are reported separately. A sequence with both target types appears once in
the MEOP total. Scores pool valid measurements, while losses average sequences.
Unavailable metrics are omitted or null, including ratios with zero denominators.

- `rmse` and `skill` compare corrected with observed T/S on measured pressure
  levels, and reconstructed T/S with the linear input interpolation on the grid.
  Skill is 1 minus the ratio of output RMSE to input RMSE. The pressure tables
  use 50 dbar bins. `reconstruction_coverage95` uses predicted mean ±1.96 σ.
- `calibration` gives MAE, RMSE, median and 90th percentile absolute errors, signed
  bias, R² and 95% coverage for the six known Argo parameters. On synthetic
  zero-bias controls, `rmse.spurious_correction` measures unwanted adjustments.
- `qc` gives precision, recall, F1 and false positive rate at 0.5 and trapezoidal
  PR area using 4096 score bins. Density labels describe observed instability.
- `stability` counts adjacent potential-density drops over 0.02 kg/m³, reports
  the maximum drop and the fraction of stable profiles using TEOS-10.
- Plots show loss history, parameter recovery including drift, error histograms,
  uncertainty versus empirical error, pressure-dependent RMSE and example casts.
  The example plots use an additional full-trajectory evaluation per available
  platform, choosing validation first and otherwise a labelled training example.
  The displayed cases may therefore span more casts than the metric windows.

## Prediction output and limits

Each JSONL line contains one instrument, `params`, `std` and ordered `profiles`.
Each cast records its source file and zero-based row, pressure, observed T/S,
QC scores, estimated bias and corrected T/S at the measured levels. The separate
`grid`, `reconstructed_ts` and `reconstructed_std_ts` describe the reconstruction.
T/S pairs use temperature first. Corrected measurements retain local outliers
for review. QC scores and standard deviations require independent validation.

Synthetic recovery measures performance against injected errors. A coherent
ocean anomaly can still be indistinguishable from an absolute instrument bias.
Evaluate on independent calibrated instruments before applying these estimates
to scientific products.
