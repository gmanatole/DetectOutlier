from argparse import Namespace
import json
import pickle

import numpy as np
import pytest

from outlierdetect import (
    Heuristic,
    NormalizationAccumulator,
    ProfileExample,
    ProfileInput,
    ProfileLabels,
    StreamingProfileDataset,
    build_level_features,
    linear_detrend,
)
from outlierdetect.argo import ArgoProfile
from outlierdetect.cli import _build_train_parser
from outlierdetect.en4 import read_en4_file
from outlierdetect.runtime_config import (
    load_app_config,
    resolve_profile_input,
    resolve_reference_source_mode,
    resolved_run_config_dict,
)
from outlierdetect.training.artifacts import TrainingRunWriter
from outlierdetect.training.en4 import build_en4_synthetic_examples
from outlierdetect.training.synthetic import degrade_highres_profile


def test_linear_detrend_recovers_known_line():
    p = np.linspace(0, 100, 10)
    x = (p - p.min()) / (p.max() - p.min())
    residual = 0.2 - 0.05 * x
    fit = linear_detrend(p, residual, sigma=np.ones_like(p))
    assert np.isclose(fit.intercept, 0.2)
    assert np.isclose(fit.slope, -0.05)
    assert np.nanmax(np.abs(fit.residual)) < 1e-10


def test_profile_features_have_expected_shape():
    p = np.array([0, 10, 30, 60, 100], dtype=float)
    profile = ProfileInput(
        pressure=p,
        temperature=np.linspace(5, 2, p.size),
        salinity=np.linspace(34.2, 34.7, p.size),
        residual_t=np.zeros(p.size),
        residual_s=np.zeros(p.size),
        sigma_t=np.full(p.size, 0.2),
        sigma_s=np.full(p.size, 0.03),
        sigma_vert=np.full(p.size, 30.0),
    )
    feats = build_level_features(profile)
    assert feats.level_features.shape[0] == p.size
    assert "sigma_vert" in feats.feature_names
    assert "detrended_z_s" in feats.feature_names


def test_profile_features_use_gsw_density(monkeypatch):
    import sys
    import types

    fake_gsw = types.SimpleNamespace()

    def sa_from_sp(sp, pressure, lon, lat):
        sp = np.asarray(sp, dtype=float)
        pressure = np.asarray(pressure, dtype=float)
        return sp + 0.1 * float(lon) + 0.01 * float(lat) + 0.001 * pressure

    def ct_from_t(sa, temp, pressure):
        return np.asarray(temp, dtype=float) - 0.5

    def sigma0(sa, ct):
        return np.asarray(sa, dtype=float) - 2.0 * np.asarray(ct, dtype=float)

    fake_gsw.SA_from_SP = sa_from_sp
    fake_gsw.CT_from_t = ct_from_t
    fake_gsw.sigma0 = sigma0
    monkeypatch.setitem(sys.modules, "gsw", fake_gsw)

    profile = ProfileInput(
        pressure=np.array([0.0, 10.0, 20.0], dtype=float),
        temperature=np.array([5.0, 4.5, 4.0], dtype=float),
        salinity=np.array([34.0, 34.1, 34.3], dtype=float),
        attrs={"latitude": 10.0, "longitude": 20.0},
    )
    feats = build_level_features(profile)

    expected_density = (
        profile.salinity
        + 0.1 * 20.0
        + 0.01 * 10.0
        + 0.001 * profile.pressure
        - 2.0 * (profile.temperature - 0.5)
    )
    expected_pair = np.maximum(-(np.diff(expected_density) - 1e-4), 0.0)
    expected_level = np.zeros_like(profile.pressure)
    for idx, mag in enumerate(expected_pair):
        expected_level[idx] = max(expected_level[idx], mag)
        expected_level[idx + 1] = max(expected_level[idx + 1], mag)

    assert np.allclose(feats.column("density_proxy"), expected_density)
    assert np.allclose(feats.column("density_inversion_magnitude"), expected_level)
    assert feats.diagnostics["feature_version"].startswith("outlierdetect_v3_gsw_sigma0")


def test_profile_features_expose_bayesian_nuisance_posterior():
    p = np.array([0, 20, 60, 120, 200, 320], dtype=float)
    profile = ProfileInput(
        pressure=p,
        temperature=np.linspace(6.0, 2.0, p.size),
        salinity=np.linspace(34.1, 34.8, p.size),
        residual_t=np.array([0.10, 0.08, 0.04, 0.01, -0.02, -0.04], dtype=float),
        residual_s=np.array([0.02, 0.03, 0.05, 0.06, 0.07, 0.08], dtype=float),
        sigma_t=np.full(p.size, 0.25),
        sigma_s=np.full(p.size, 0.04),
        sigma_vert=np.full(p.size, 25.0),
        rho_ts=np.full(p.size, 0.35),
    )
    feats = build_level_features(profile)
    posterior = feats.diagnostics["correction_posterior"]

    assert "posterior_debiased_z_t" in feats.feature_names
    assert posterior.prior.std[2] > posterior.prior.std[0]
    assert posterior.prior.correlation[0, 2] > 0
    bias = posterior.as_nuisance_bias()
    assert "correlation" in bias.uncertainty
    assert bias.uncertainty["correlation"][0][2] > 0


def test_reference_climatology_is_used_by_default(tmp_path):
    pytest.importorskip("netCDF4")

    from netCDF4 import Dataset

    ref_path = tmp_path / "reference.nc"
    z = np.array([0.0, 50.0, 100.0], dtype=np.float32)
    latitudes = np.array([10.0, 20.0], dtype=np.float32)
    longitudes = np.array([-30.0, 40.0], dtype=np.float32)

    with Dataset(ref_path, "w", format="NETCDF4") as ds:
        ds.createDimension("month", 12)
        ds.createDimension("Z", z.size)
        ds.createDimension("latitude", latitudes.size)
        ds.createDimension("longitude", longitudes.size)
        ds.createDimension("nv", 2)

        ds.createVariable("month", "i4", ("month",))[:] = np.arange(1, 13, dtype=np.int32)
        ds.createVariable("Z", "f4", ("Z",))[:] = z
        ds.createVariable("latitude", "f4", ("latitude",))[:] = latitudes
        ds.createVariable("longitude", "f4", ("longitude",))[:] = longitudes
        theta = ds.createVariable("THETA", "f4", ("month", "Z", "latitude", "longitude"), fill_value=9.96921e36)
        salt = ds.createVariable("SALT", "f4", ("month", "Z", "latitude", "longitude"), fill_value=9.96921e36)

        for month in range(12):
            for ilat in range(latitudes.size):
                for ilon in range(longitudes.size):
                    theta[month, :, ilat, ilon] = (month + 1) + 10.0 * ilat + 100.0 * ilon + 0.5 * z
                    salt[month, :, ilat, ilon] = (month + 1) + 2.0 * ilat + 3.0 * ilon + 0.1 * z

    profile = ProfileInput(
        pressure=np.array([0.0, 50.0, 100.0], dtype=float),
        temperature=np.array([112.25, 137.25, 162.25], dtype=float),
        salinity=np.array([6.5, 11.5, 16.5], dtype=float),
        sigma_vert=np.full(3, 4.0, dtype=float),
        attrs={"latitude": 19.8, "longitude": 39.7},
        day_of_year=45.0,
    )

    resolved = resolve_profile_input(profile, reference_source=ref_path)
    assert resolved.reference_residual_t is not None
    assert resolved.reference_residual_s is not None
    assert resolved.reference_sigma_heave_t is not None
    assert resolved.reference_sigma_heave_s is not None
    assert np.allclose(resolved.reference_residual_t, 0.25)
    assert np.allclose(resolved.reference_residual_s, -0.5)
    assert np.allclose(resolved.reference_sigma_heave_t, 2.0)
    assert np.allclose(resolved.reference_sigma_heave_s, 0.4)
    assert np.allclose(resolved.residual_t, 0.25)
    assert np.allclose(resolved.residual_s, -0.5)
    assert np.allclose(resolved.sigma_heave_t, 2.0)
    assert np.allclose(resolved.sigma_heave_s, 0.4)

    feats = build_level_features(resolved)
    assert np.allclose(feats.column("residual_t"), 0.25)
    assert np.allclose(feats.column("residual_s"), -0.5)
    assert np.allclose(feats.column("sigma_heave_t"), 2.0)
    assert np.allclose(feats.column("sigma_heave_s"), 0.4)
    assert np.allclose(feats.column("has_residual_t"), 1.0)
    assert np.allclose(feats.column("has_residual_s"), 1.0)


def test_degrade_highres_profile_uses_reference_climatology(tmp_path):
    pytest.importorskip("netCDF4")

    from netCDF4 import Dataset

    ref_path = tmp_path / "reference.nc"
    z = np.array([0.0, 50.0, 100.0], dtype=np.float32)
    latitudes = np.array([10.0, 20.0], dtype=np.float32)
    longitudes = np.array([-30.0, 40.0], dtype=np.float32)

    with Dataset(ref_path, "w", format="NETCDF4") as ds:
        ds.createDimension("month", 12)
        ds.createDimension("Z", z.size)
        ds.createDimension("latitude", latitudes.size)
        ds.createDimension("longitude", longitudes.size)
        ds.createDimension("nv", 2)

        ds.createVariable("month", "i4", ("month",))[:] = np.arange(1, 13, dtype=np.int32)
        ds.createVariable("Z", "f4", ("Z",))[:] = z
        ds.createVariable("latitude", "f4", ("latitude",))[:] = latitudes
        ds.createVariable("longitude", "f4", ("longitude",))[:] = longitudes
        theta = ds.createVariable("THETA", "f4", ("month", "Z", "latitude", "longitude"), fill_value=9.96921e36)
        salt = ds.createVariable("SALT", "f4", ("month", "Z", "latitude", "longitude"), fill_value=9.96921e36)

        for month in range(12):
            for ilat in range(latitudes.size):
                for ilon in range(longitudes.size):
                    theta[month, :, ilat, ilon] = (month + 1) + 10.0 * ilat + 100.0 * ilon + 0.5 * z
                    salt[month, :, ilat, ilon] = (month + 1) + 2.0 * ilat + 3.0 * ilon + 0.1 * z

    p_hr = np.linspace(0.0, 100.0, 8, dtype=float)
    t_hr = 10.0 + 0.2 * p_hr
    s_hr = 34.0 + 0.01 * p_hr

    synth = degrade_highres_profile(
        p_hr,
        t_hr,
        s_hr,
        rng=np.random.default_rng(4),
        pressure_levels=np.array([0.0, 50.0, 100.0], dtype=float),
        obs_noise_t=0.0,
        obs_noise_s=0.0,
        ref_noise_t=0.0,
        ref_noise_s=0.0,
        sigma_ocean_t=0.0,
        sigma_ocean_s=0.0,
        sigma_vert_range=(4.0, 4.0),
        spike_probability=0.0,
        pressure_error_probability=0.0,
        global_bad_probability=0.0,
        large_bias_probability=0.0,
        latitude=19.8,
        longitude=39.7,
        day_of_year=45.0,
        profile_id="synthetic_reference_profile",
        reference_source=ref_path,
    )

    resolved = resolve_profile_input(synth.example.profile, reference_source=ref_path)
    assert synth.example.profile.reference_residual_t is not None
    assert synth.example.profile.reference_residual_s is not None
    assert synth.example.profile.reference_sigma_heave_t is not None
    assert synth.example.profile.reference_sigma_heave_s is not None
    assert np.allclose(synth.example.profile.residual_t, resolved.reference_residual_t)
    assert np.allclose(synth.example.profile.residual_s, resolved.reference_residual_s)
    assert np.allclose(synth.example.profile.sigma_heave_t, resolved.reference_sigma_heave_t)
    assert np.allclose(synth.example.profile.sigma_heave_s, resolved.reference_sigma_heave_s)
    feats = build_level_features(synth.example.profile)
    assert np.allclose(feats.column("has_residual_t"), 1.0)
    assert np.allclose(feats.column("has_residual_s"), 1.0)


def test_profile_reference_mode_keeps_legacy_synthetic_residuals_and_disables_raw_climatology():
    assert resolve_reference_source_mode("ecco") is None
    assert resolve_reference_source_mode("profile") is False

    p_hr = np.linspace(0.0, 100.0, 8, dtype=float)
    t_hr = 10.0 + 0.2 * p_hr
    s_hr = 34.0 + 0.01 * p_hr

    synth = degrade_highres_profile(
        p_hr,
        t_hr,
        s_hr,
        rng=np.random.default_rng(5),
        pressure_levels=np.array([0.0, 50.0, 100.0], dtype=float),
        obs_noise_t=0.0,
        obs_noise_s=0.0,
        ref_noise_t=0.0,
        ref_noise_s=0.0,
        sigma_ocean_t=0.0,
        sigma_ocean_s=0.0,
        sigma_vert_range=(0.0, 0.0),
        spike_probability=0.0,
        pressure_error_probability=0.0,
        global_bad_probability=0.0,
        large_bias_probability=0.0,
        latitude=19.8,
        longitude=39.7,
        day_of_year=45.0,
        profile_id="synthetic_profile_mode",
        reference_source=False,
    )

    assert synth.example.profile.reference_residual_t is None
    assert synth.example.profile.reference_residual_s is None
    assert synth.example.profile.reference_sigma_heave_t is None
    assert synth.example.profile.reference_sigma_heave_s is None
    assert synth.example.profile.residual_t is not None
    assert synth.example.profile.residual_s is not None
    assert synth.example.profile.sigma_heave_t is not None
    assert synth.example.profile.sigma_heave_s is not None
    feats = build_level_features(synth.example.profile)
    assert np.allclose(feats.column("has_residual_t"), 1.0)
    assert np.allclose(feats.column("has_residual_s"), 1.0)

    raw_profile = ProfileInput(
        pressure=np.array([0.0, 50.0, 100.0], dtype=float),
        temperature=np.array([12.0, 13.0, 14.0], dtype=float),
        salinity=np.array([34.0, 34.1, 34.2], dtype=float),
        sigma_vert=np.full(3, 6.0, dtype=float),
        attrs={"latitude": 19.8, "longitude": 39.7},
        day_of_year=45.0,
    )
    resolved = resolve_profile_input(raw_profile, reference_source=False)
    assert resolved.reference_residual_t is None
    assert resolved.reference_residual_s is None
    assert resolved.reference_sigma_heave_t is None
    assert resolved.reference_sigma_heave_s is None
    assert resolved.sigma_heave_t is None
    assert resolved.sigma_heave_s is None
    raw_feats = build_level_features(resolved)
    assert np.allclose(raw_feats.column("has_residual_t"), 0.0)
    assert np.allclose(raw_feats.column("has_residual_s"), 0.0)


def test_train_parser_exposes_training_mode():
    parser = _build_train_parser(load_app_config(None))
    args = parser.parse_args(["--train-root", "data"])
    assert args.training_mode == "preload"
    assert np.isclose(args.subsampling_alpha, 0.75)
    args = parser.parse_args(["--train-root", "data", "--training-mode", "stream"])
    assert args.training_mode == "stream"
    args = parser.parse_args(["--train-root", "data", "--subsampling-alpha", "0.5"])
    assert np.isclose(args.subsampling_alpha, 0.5)


def test_train_parser_exposes_num_workers():
    parser = _build_train_parser(load_app_config(None))
    args = parser.parse_args(["--train-root", "data"])
    assert args.num_workers == 0
    args = parser.parse_args(["--train-root", "data", "--num-workers", "3"])
    assert args.num_workers == 3


def test_streaming_factory_is_picklable(tmp_path):
    from outlierdetect.training.streaming import make_training_example_factory

    factory = make_training_example_factory(
        tmp_path,
        data_source="argo",
        augment=False,
        profile_type="raw",
        raw_fallback=False,
        good_qc_only=False,
        min_levels=5,
        profile_limit=None,
        n_examples_per_profile=1,
        n_levels=20,
        grid_size=80,
        seed=4,
        upper_ocean_bias=1.7,
        use_raw_values=False,
        reference_source=False,
        use_residual_t=True,
        use_residual_s=True,
        use_sigma_t=True,
        use_sigma_s=True,
        use_sigma_vert=True,
        use_sigma_heave_t=True,
        use_sigma_heave_s=True,
        use_rho_ts=True,
        use_day_of_year=True,
        sigma_heave_source=False,
        source_files=[],
    )

    payload = pickle.dumps(factory)
    restored = pickle.loads(payload)
    assert callable(restored)


def test_preview_stream_examples_samples_random_subset(monkeypatch):
    from outlierdetect.training.streaming import preview_stream_examples

    items = [f"ex{i}" for i in range(10)]

    def factory():
        return iter(items)

    class FakeRNG:
        def choice(self, a, size=None, replace=True, p=None, axis=0, shuffle=True):
            assert a == 8
            assert size == 4
            assert replace is False
            return np.array([7, 5, 3, 1], dtype=np.int64)

    monkeypatch.setattr(np.random, "default_rng", lambda seed=None: FakeRNG())

    preview = preview_stream_examples(factory, limit=4, seed=123, sample_multiplier=2)
    assert preview == ["ex1", "ex3", "ex5", "ex7"]
    assert preview != items[:4]


def test_synthetic_pressure_selection_modes_are_distinct():
    from outlierdetect.training.subsampling import select_training_pressure_levels

    class FixedRNG:
        def __init__(self, *, mode_value: float, cutoff: float, level_count: int | None = None):
            self.mode_value = mode_value
            self.cutoff = cutoff
            self.level_count = level_count

        def random(self):
            return self.mode_value

        def uniform(self, low, high):
            return self.cutoff

        def integers(self, low, high=None, size=None, dtype=np.int64, endpoint=False):
            if self.level_count is None:
                raise AssertionError("integers should not be called in broken-stick mode")
            return int(self.level_count)

        def choice(self, a, size=None, replace=True, p=None, axis=0, shuffle=True):
            values = np.asarray(a)
            if size is None:
                return values[0]
            return values[:size]

    pressure = np.arange(0.0, 2001.0, 10.0, dtype=float)
    temperature = (
        12.0
        - 0.0015 * pressure
        + 0.7 * np.exp(-((pressure - 220.0) / 120.0) ** 2)
        - 0.4 * np.exp(-((pressure - 1200.0) / 250.0) ** 2)
    )
    salinity = 34.5 + 0.0004 * pressure

    broken_stick = select_training_pressure_levels(
        pressure,
        temperature,
        salinity,
        rng=FixedRNG(mode_value=0.0, cutoff=180.0),
        subsampling_alpha=1.0,
    )
    assert broken_stick.mode == "broken-stick"
    assert np.isclose(broken_stick.cutoff_pressure, 180.0)
    assert broken_stick.pressure_levels.size == 16
    assert np.all(np.diff(broken_stick.pressure_levels) > 0)
    assert np.isclose(broken_stick.pressure_levels[0], 0.0)
    assert np.isclose(broken_stick.pressure_levels[-1], 180.0)

    upper_ocean = select_training_pressure_levels(
        pressure,
        temperature,
        salinity,
        rng=FixedRNG(mode_value=1.0, cutoff=120.0, level_count=12),
        subsampling_alpha=0.0,
    )
    assert upper_ocean.mode == "upper-ocean"
    assert np.isclose(upper_ocean.cutoff_pressure, 120.0)
    assert upper_ocean.pressure_levels.size == 12
    assert np.all(np.diff(upper_ocean.pressure_levels) > 0)
    assert np.isclose(upper_ocean.pressure_levels[0], 0.0)
    assert np.isclose(upper_ocean.pressure_levels[-1], 120.0)


def test_synthetic_pressure_selection_falls_back_when_broken_stick_is_invalid():
    from outlierdetect.training.subsampling import select_training_pressure_levels

    class FixedRNG:
        def random(self):
            return 0.0

        def uniform(self, low, high):
            return high

    pressure = np.array([0.0, 100.0], dtype=float)
    temperature = np.array([12.0, 10.0], dtype=float)
    salinity = np.array([34.5, 34.7], dtype=float)

    selection = select_training_pressure_levels(
        pressure,
        temperature,
        salinity,
        rng=FixedRNG(),
        subsampling_alpha=1.0,
    )

    assert selection.mode == "upper-ocean"
    assert np.isclose(selection.cutoff_pressure, 100.0)
    assert np.allclose(selection.pressure_levels, pressure)


def test_streaming_dataset_and_norm_accumulator():
    p = np.array([0.0, 10.0, 20.0], dtype=float)
    examples = [
        ProfileExample(
            profile=ProfileInput(
                pressure=p,
                temperature=np.array([1.0, 2.0, 3.0], dtype=float),
                salinity=np.array([4.0, 5.0, 6.0], dtype=float),
                attrs={"latitude": 10.0, "longitude": 20.0},
            ),
            labels=ProfileLabels(
                truth_t=np.array([1.0, 3.0, 5.0], dtype=float),
                truth_s=np.array([2.0, 4.0, 6.0], dtype=float),
            ),
        ),
        ProfileExample(
            profile=ProfileInput(
                pressure=p,
                temperature=np.array([2.0, 4.0, 6.0], dtype=float),
                salinity=np.array([1.0, 3.0, 5.0], dtype=float),
                attrs={"latitude": 10.0, "longitude": 20.0},
            ),
            labels=ProfileLabels(
                truth_t=np.array([2.0, 4.0, 6.0], dtype=float),
                truth_s=np.array([3.0, 5.0, 7.0], dtype=float),
            ),
        ),
    ]

    dataset = StreamingProfileDataset(lambda: iter(examples), norm=None)
    samples = list(dataset)
    assert len(samples) == 2
    assert samples[0]["recon_truth_physical"] is not None
    assert samples[0]["norm_stats"] is None

    accumulator = NormalizationAccumulator()
    for sample in samples:
        accumulator.update_from_reconstruction(sample["recon_truth_physical"])
    stats = accumulator.to_stats()

    assert np.isclose(stats.temperature_mean, 3.5)
    assert np.isclose(stats.salinity_mean, 4.5)
    assert np.isclose(stats.temperature_std, np.std(np.array([1.0, 3.0, 5.0, 2.0, 4.0, 6.0])))
    assert np.isclose(stats.salinity_std, np.std(np.array([2.0, 4.0, 6.0, 3.0, 5.0, 7.0])))


def test_heuristic_predict_returns_object():
    p_hr = np.linspace(0, 500, 120)
    t_hr = 5 - 4 * (1 - np.exp(-p_hr / 120))
    s_hr = 34.1 + 0.6 * (1 - np.exp(-p_hr / 180))
    synth = degrade_highres_profile(p_hr, t_hr, s_hr, rng=np.random.default_rng(1))
    result = Heuristic().predict(synth.example.profile)
    assert 0 <= result.profile_bad_probability <= 1
    assert result.point_bad_t.shape == synth.example.profile.pressure.shape
    assert result.pressure_grid is not None
    assert result.temperature_reconstructed is not None
    assert result.salinity_reconstructed is not None
    assert result.correction_posterior is not None
    assert "correlation" in result.nuisance_bias.uncertainty


def test_reconstruction_plot_colors_input_points_by_outlier_probability(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")

    import matplotlib
    from matplotlib.collections import PathCollection

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    writer = TrainingRunWriter(run_root=tmp_path / "runs", examples=[])

    captured: dict[str, object] = {}
    real_subplots = plt.subplots

    def capture_subplots(*args, **kwargs):
        fig, ax = real_subplots(*args, **kwargs)
        captured["fig"] = fig
        captured["ax"] = ax
        return fig, ax

    monkeypatch.setattr(plt, "subplots", capture_subplots)
    monkeypatch.setattr(plt, "close", lambda *args, **kwargs: None)

    writer._save_reconstruction_plot(
        tmp_path / "plot.png",
        profile_id="demo",
        pressure=np.array([0.0, 10.0, 20.0]),
        temperature=np.array([5.0, 4.0, 3.0]),
        salinity=np.array([34.0, 34.2, 34.4]),
        point_outlier_probability=np.array([0.0, 0.5, 1.0]),
        recon_temperature=np.array([5.1, 4.1, 3.1]),
        recon_salinity=np.array([34.05, 34.15, 34.25]),
        truth_temperature=None,
        truth_salinity=None,
        epoch=1,
        rank=1,
    )

    fig = captured["fig"]
    ax = captured["ax"]
    scatter = next(
        coll
        for coll in ax.collections
        if isinstance(coll, PathCollection) and coll.get_cmap().name == "magma"
    )
    assert scatter.get_clim() == (0.0, 1.0)
    assert np.allclose(scatter.get_array(), np.array([0.0, 0.5, 1.0]))
    assert len(fig.axes) == 2
    assert fig.axes[1].get_ylabel() == "point_outlier_probability"


def test_reconstruction_plot_triggers_gc(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")

    import matplotlib

    matplotlib.use("Agg", force=True)

    writer = TrainingRunWriter(run_root=tmp_path / "runs", examples=[])

    calls = {"gc": 0, "trim": 0}

    def fake_collect():
        calls["gc"] += 1
        return 0

    def fake_trim():
        calls["trim"] += 1

    monkeypatch.setattr("outlierdetect.training.artifacts.gc.collect", fake_collect)
    monkeypatch.setattr("outlierdetect.training.artifacts._trim_memory", fake_trim)

    writer._save_reconstruction_plot(
        tmp_path / "plot.png",
        profile_id="demo",
        pressure=np.array([0.0, 10.0, 20.0]),
        temperature=np.array([5.0, 4.0, 3.0]),
        salinity=np.array([34.0, 34.2, 34.4]),
        point_outlier_probability=np.array([0.0, 0.5, 1.0]),
        recon_temperature=np.array([5.1, 4.1, 3.1]),
        recon_salinity=np.array([34.05, 34.15, 34.25]),
        truth_temperature=None,
        truth_salinity=None,
        epoch=1,
        rank=1,
    )

    assert calls["gc"] == 1
    assert calls["trim"] == 1


def test_training_input_plot_preserves_clean_pressure(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    p = np.arange(101, dtype=float)
    levels = p[::10]
    example = degrade_highres_profile(
        p, 10 - p / 10, 34 + p / 100, pressure_levels=levels,
        pressure_error_probability=1.0, rng=np.random.default_rng(42),
        reference_source=False, keep_inputs=True, profile_id="demo",
    ).example
    assert not np.array_equal(levels, example.profile.pressure)
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *args, **kwargs: figures.append(fig))
    writer = TrainingRunWriter(run_root=tmp_path, examples=[])
    writer.write_training_inputs([example])
    temperature, salinity, ts = figures[0].axes
    assert all(len(ax.lines) == 3 for ax in figures[0].axes)
    assert temperature.yaxis_inverted() and salinity.yaxis_inverted()
    np.testing.assert_array_equal(temperature.lines[0].get_ydata(), p)
    np.testing.assert_array_equal(temperature.lines[1].get_ydata(), levels)
    np.testing.assert_array_equal(temperature.lines[2].get_ydata(), example.profile.pressure)
    np.testing.assert_array_equal(ts.lines[1].get_xdata(), 34 + levels / 100)
    np.testing.assert_array_equal(ts.lines[2].get_ydata(), example.profile.temperature)


def test_reconstruction_plot_labels_synthetic_and_original(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    writer = TrainingRunWriter(run_root=tmp_path / "runs", examples=[])

    captured: dict[str, object] = {}
    real_subplots = plt.subplots

    def capture_subplots(*args, **kwargs):
        fig, ax = real_subplots(*args, **kwargs)
        captured["fig"] = fig
        captured["ax"] = ax
        return fig, ax

    monkeypatch.setattr(plt, "subplots", capture_subplots)
    monkeypatch.setattr(plt, "close", lambda *args, **kwargs: None)

    writer._save_reconstruction_plot(
        tmp_path / "plot.png",
        profile_id="demo",
        pressure=np.array([0.0, 10.0, 20.0]),
        temperature=np.array([5.0, 4.0, 3.0]),
        salinity=np.array([34.0, 34.2, 34.4]),
        point_outlier_probability=None,
        recon_temperature=np.array([5.1, 4.1, 3.1]),
        recon_salinity=np.array([34.05, 34.15, 34.25]),
        truth_temperature=np.array([5.2, 4.2, 3.2]),
        truth_salinity=np.array([34.02, 34.12, 34.22]),
        epoch=1,
        rank=1,
    )

    ax = captured["ax"]
    legend = ax.get_legend()
    labels = [text.get_text() for text in legend.get_texts()]
    assert "synthetic" in labels
    assert "original" in labels
    assert "reconstruction" in labels


def test_record_epoch_uses_model_density_probabilities(tmp_path, monkeypatch):
    pytest.importorskip("torch")

    import torch

    p_hr = np.linspace(0, 500, 120)
    t_hr = 5 - 4 * (1 - np.exp(-p_hr / 120))
    s_hr = 34.1 + 0.6 * (1 - np.exp(-p_hr / 180))
    synth = degrade_highres_profile(p_hr, t_hr, s_hr, rng=np.random.default_rng(2))
    example = synth.example

    writer = TrainingRunWriter(run_root=tmp_path / "runs", examples=[example], plot_count=1, seed=0)

    density_probs = torch.linspace(0.15, 0.85, example.profile.n_levels)
    t_s_prob = float(torch.sigmoid(torch.tensor(-1.0)).item())
    point_logits = torch.stack(
        [
            torch.full_like(density_probs, -1.0),
            torch.full_like(density_probs, -1.0),
            torch.logit(density_probs),
        ],
        dim=-1,
    ).unsqueeze(0)
    recon_mean = torch.stack(
        [
            torch.from_numpy(np.linspace(5.0, 3.0, 4)).float(),
            torch.from_numpy(np.linspace(34.0, 34.4, 4)).float(),
        ],
        dim=-1,
    ).unsqueeze(0)

    captured: dict[str, np.ndarray] = {}

    def capture_plot(self, *args, **kwargs):
        captured["probability"] = np.asarray(kwargs["point_outlier_probability"], dtype=float)

    class FakeModel:
        training = True

        def eval(self):
            self.training = False

        def train(self):
            self.training = True

        def __call__(self, features, mask=None, recon_pressure=None):
            return {
                "point_logits": point_logits,
                "profile_logit": torch.tensor([0.0]),
                "recon_mean": recon_mean,
            }

    monkeypatch.setattr(TrainingRunWriter, "_save_reconstruction_plot", capture_plot)
    monkeypatch.setattr(TrainingRunWriter, "_write_json", lambda *args, **kwargs: None)
    monkeypatch.setattr(TrainingRunWriter, "_write_progress", lambda self: None)

    writer.record_epoch(epoch=1, model=FakeModel(), history=[], device="cpu")

    expected = np.maximum(density_probs.numpy(), t_s_prob)
    assert np.allclose(captured["probability"], expected)


def test_predict_cli_rejects_plot_count():
    from outlierdetect.cli import _build_predict_parser

    parser = _build_predict_parser()

    try:
        parser.parse_args(
            [
                "--checkpoint",
                "checkpoint.pt",
                "--predict-root",
                "data",
                "--plot-count",
                "3",
            ]
        )
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("Expected --plot-count to be rejected by predict")


def test_predict_cli_rejects_legacy_argo_root_alias():
    from outlierdetect.cli import _build_predict_parser

    parser = _build_predict_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--checkpoint", "checkpoint.pt", "--argo-root", "data"])
    assert excinfo.value.code == 2


def test_en4_reader_applies_profile_and_level_qc(monkeypatch):
    class FakeVar:
        def __init__(self, data):
            self.data = np.asarray(data)

        def __getitem__(self, key):
            return self.data[key]

    class FakeDataset:
        def __init__(self, variables):
            self.variables = variables

        def __getitem__(self, key):
            return self.variables[key]

        def close(self):
            return None

    ds = FakeDataset(
        {
            "DEPH_CORRECTED": FakeVar(
                np.array([[0.0, 10.0, 20.0, 30.0], [0.0, 15.0, 25.0, 40.0]], dtype=float)
            ),
            "POTM_CORRECTED": FakeVar(
                np.array([[10.0, 9.5, 9.0, 8.5], [11.0, 10.5, 10.0, 9.5]], dtype=float)
            ),
            "PSAL_CORRECTED": FakeVar(
                np.array([[35.0, 34.9, 34.8, 34.7], [34.5, 34.6, 34.7, 34.8]], dtype=float)
            ),
            "DEPH_CORRECTED_QC": FakeVar(np.ones((2, 4), dtype=np.uint8)),
            "POTM_CORRECTED_QC": FakeVar(np.ones((2, 4), dtype=np.uint8)),
            "PSAL_CORRECTED_QC": FakeVar(np.array([[1, 1, 4, 1], [1, 1, 1, 1]], dtype=np.uint8)),
            "PROFILE_POTM_QC": FakeVar(np.array([1, 4], dtype=np.uint8)),
            "PROFILE_PSAL_QC": FakeVar(np.array([1, 1], dtype=np.uint8)),
            "CYCLE_NUMBER": FakeVar(np.array([7, 8], dtype=float)),
            "JULD": FakeVar(np.array([100.0, 130.0], dtype=float)),
            "LATITUDE": FakeVar(np.array([45.0, 46.0], dtype=float)),
            "LONGITUDE": FakeVar(np.array([-20.0, -21.0], dtype=float)),
        }
    )

    monkeypatch.setattr("outlierdetect.en4._open_nc", lambda path: ds)
    profiles = read_en4_file("demo_199001.nc", good_qc_only=True, min_levels=2)

    assert len(profiles) == 1
    profile = profiles[0]
    assert profile.profile_id == "demo_199001_0007"
    assert profile.cycle_number == 7
    assert profile.latitude == 45.0
    assert profile.longitude == -20.0
    assert profile.n_levels == 3
    assert np.allclose(profile.pressure, np.array([0.0, 10.0, 30.0]))


def test_en4_reader_falls_back_when_primary_variable_is_unreadable(monkeypatch):
    class FakeVar:
        def __init__(self, data, *, fail_on_read: bool = False):
            self.data = np.asarray(data)
            self.fail_on_read = fail_on_read

        def __getitem__(self, key):
            if self.fail_on_read:
                raise RuntimeError("NetCDF: HDF error")
            return self.data[key]

    class FakeDataset:
        def __init__(self, variables):
            self.variables = variables

        def __getitem__(self, key):
            return self.variables[key]

        def close(self):
            return None

    ds = FakeDataset(
        {
            "DEPH_CORRECTED": FakeVar(np.array([[0.0, 10.0, 20.0]], dtype=float)),
            "POTM_CORRECTED": FakeVar(np.array([[99.0, 99.0, 99.0]], dtype=float), fail_on_read=True),
            "TEMP": FakeVar(np.array([[10.0, 9.5, 9.0]], dtype=float)),
            "PSAL_CORRECTED": FakeVar(np.array([[35.0, 34.9, 34.8]], dtype=float)),
            "CYCLE_NUMBER": FakeVar(np.array([7], dtype=float)),
            "JULD": FakeVar(np.array([100.0], dtype=float)),
            "LATITUDE": FakeVar(np.array([45.0], dtype=float)),
            "LONGITUDE": FakeVar(np.array([-20.0], dtype=float)),
        }
    )

    monkeypatch.setattr("outlierdetect.en4._open_nc", lambda path: ds)
    with pytest.raises(RuntimeError):
        read_en4_file("demo_199001.nc", good_qc_only=False, min_levels=2)


def test_en4_reader_ignores_blank_profile_qc(monkeypatch):
    class FakeVar:
        def __init__(self, data):
            self.data = np.asarray(data)

        def __getitem__(self, key):
            return self.data[key]

    class FakeDataset:
        def __init__(self, variables):
            self.variables = variables

        def __getitem__(self, key):
            return self.variables[key]

        def close(self):
            return None

    ds = FakeDataset(
        {
            "DEPH_CORRECTED": FakeVar(np.array([[0.0, 10.0, 20.0]], dtype=float)),
            "TEMP_ADJUSTED": FakeVar(np.array([[10.0, 9.5, 9.0]], dtype=float)),
            "PSAL_CORRECTED": FakeVar(np.array([[35.0, 34.9, 34.8]], dtype=float)),
            "PROFILE_DEPH_QC": FakeVar(np.array([b""], dtype="S1")),
            "PROFILE_POTM_QC": FakeVar(np.array([1], dtype=np.uint8)),
            "PROFILE_PSAL_QC": FakeVar(np.array([1], dtype=np.uint8)),
            "CYCLE_NUMBER": FakeVar(np.array([7], dtype=float)),
            "JULD": FakeVar(np.array([100.0], dtype=float)),
            "LATITUDE": FakeVar(np.array([45.0], dtype=float)),
            "LONGITUDE": FakeVar(np.array([-20.0], dtype=float)),
        }
    )

    monkeypatch.setattr("outlierdetect.en4._open_nc", lambda path: ds)
    profiles = read_en4_file("demo_199001.nc", good_qc_only=True, min_levels=2)

    assert len(profiles) == 1
    assert np.allclose(profiles[0].temperature, np.array([10.0, 9.5, 9.0]))


def test_en4_reader_retries_without_qc_when_strict_qc_removes_all_profiles(monkeypatch):
    class FakeVar:
        def __init__(self, data):
            self.data = np.asarray(data)

        def __getitem__(self, key):
            return self.data[key]

    class FakeDataset:
        def __init__(self, variables):
            self.variables = variables

        def __getitem__(self, key):
            return self.variables[key]

        def close(self):
            return None

    ds = FakeDataset(
        {
            "DEPH_CORRECTED": FakeVar(np.array([[0.0, 10.0, 20.0]], dtype=float)),
            "POTM_CORRECTED": FakeVar(np.array([[10.0, 9.5, 9.0]], dtype=float)),
            "PSAL_CORRECTED": FakeVar(np.array([[35.0, 34.9, 34.8]], dtype=float)),
            "DEPH_CORRECTED_QC": FakeVar(np.ones((1, 3), dtype=np.uint8)),
            "POTM_CORRECTED_QC": FakeVar(np.ones((1, 3), dtype=np.uint8)),
            "PSAL_CORRECTED_QC": FakeVar(np.array([[4, 4, 4]], dtype=np.uint8)),
            "PROFILE_DEPH_QC": FakeVar(np.array([1], dtype=np.uint8)),
            "PROFILE_POTM_QC": FakeVar(np.array([1], dtype=np.uint8)),
            "PROFILE_PSAL_QC": FakeVar(np.array([1], dtype=np.uint8)),
            "CYCLE_NUMBER": FakeVar(np.array([7], dtype=float)),
            "JULD": FakeVar(np.array([100.0], dtype=float)),
            "LATITUDE": FakeVar(np.array([45.0], dtype=float)),
            "LONGITUDE": FakeVar(np.array([-20.0], dtype=float)),
        }
    )

    monkeypatch.setattr("outlierdetect.en4._open_nc", lambda path: ds)
    profiles = read_en4_file("demo_199001.nc", good_qc_only=True, min_levels=2)

    assert len(profiles) == 1
    assert np.allclose(profiles[0].salinity, np.array([35.0, 34.9, 34.8]))


def test_en4_reader_uses_raw_values_without_qc_masking(monkeypatch):
    class FakeVar:
        def __init__(self, data):
            self.data = np.asarray(data)

        def __getitem__(self, key):
            return self.data[key]

    class FakeDataset:
        def __init__(self, variables):
            self.variables = variables

        def __getitem__(self, key):
            return self.variables[key]

        def close(self):
            return None

    ds = FakeDataset(
        {
            "DEPH_CORRECTED": FakeVar(np.array([[0.0, 10.0, 20.0]], dtype=float)),
            "TEMP": FakeVar(np.array([[1.0, 2.0, 3.0]], dtype=float)),
            "PSAL": FakeVar(np.array([[31.0, 32.0, 33.0]], dtype=float)),
            "POTM_CORRECTED": FakeVar(np.array([[10.0, 20.0, 30.0]], dtype=float)),
            "PSAL_CORRECTED": FakeVar(np.array([[35.0, 36.0, 37.0]], dtype=float)),
            "PROFILE_DEPH_QC": FakeVar(np.array([1], dtype=np.uint8)),
            "PROFILE_POTM_QC": FakeVar(np.array([4], dtype=np.uint8)),
            "PROFILE_PSAL_QC": FakeVar(np.array([4], dtype=np.uint8)),
            "CYCLE_NUMBER": FakeVar(np.array([7], dtype=float)),
            "JULD": FakeVar(np.array([100.0], dtype=float)),
            "LATITUDE": FakeVar(np.array([45.0], dtype=float)),
            "LONGITUDE": FakeVar(np.array([-20.0], dtype=float)),
        }
    )

    monkeypatch.setattr("outlierdetect.en4._open_nc", lambda path: ds)
    profiles = read_en4_file("demo_199001.nc", good_qc_only=True, min_levels=2, use_raw_values=True)

    assert len(profiles) == 1
    profile = profiles[0]
    assert np.allclose(profile.temperature, np.array([1.0, 2.0, 3.0]))
    assert np.allclose(profile.salinity, np.array([31.0, 32.0, 33.0]))


def test_en4_reader_uses_raw_fallback_when_adjusted_salinity_is_missing(monkeypatch):
    class FakeVar:
        def __init__(self, data):
            self.data = np.asarray(data)

        def __getitem__(self, key):
            return self.data[key]

    class FakeDataset:
        def __init__(self, variables):
            self.variables = variables

        def __getitem__(self, key):
            return self.variables[key]

        def close(self):
            return None

    ds = FakeDataset(
        {
            "DEPH_CORRECTED": FakeVar(np.array([[0.0, 10.0, 20.0]], dtype=float)),
            "POTM_CORRECTED": FakeVar(np.array([[10.0, 9.5, 9.0]], dtype=float)),
            "PSAL": FakeVar(np.array([[35.0, 34.9, 34.8]], dtype=float)),
            "DEPH_CORRECTED_QC": FakeVar(np.array([[1, 1, 1]], dtype=np.uint8)),
            "POTM_CORRECTED_QC": FakeVar(np.array([[1, 1, 1]], dtype=np.uint8)),
            "PSAL_QC": FakeVar(np.array([[1, 1, 1]], dtype=np.uint8)),
            "CYCLE_NUMBER": FakeVar(np.array([7], dtype=float)),
            "JULD": FakeVar(np.array([100.0], dtype=float)),
            "LATITUDE": FakeVar(np.array([45.0], dtype=float)),
            "LONGITUDE": FakeVar(np.array([-20.0], dtype=float)),
        }
    )

    monkeypatch.setattr("outlierdetect.en4._open_nc", lambda path: ds)

    with pytest.raises(KeyError):
        read_en4_file("demo_199001.nc", good_qc_only=False, min_levels=2, profile_type="adjusted")

    profiles = read_en4_file(
        "demo_199001.nc",
        good_qc_only=False,
        min_levels=2,
        profile_type="adjusted",
        raw_fallback=True,
    )

    assert len(profiles) == 1
    profile = profiles[0]
    assert np.allclose(profile.temperature, np.array([10.0, 9.5, 9.0]))
    assert np.allclose(profile.salinity, np.array([35.0, 34.9, 34.8]))


def test_argo_reader_uses_raw_values_without_qc_masking(monkeypatch):
    class FakeVar:
        def __init__(self, data):
            self.data = np.asarray(data)

        def __getitem__(self, key):
            return self.data[key]

    class FakeDataset:
        def __init__(self, variables):
            self.variables = variables

        def __getitem__(self, key):
            return self.variables[key]

        def close(self):
            return None

    ds = FakeDataset(
        {
            "PRES": FakeVar(np.array([[0.0, 10.0, 20.0]], dtype=float)),
            "TEMP": FakeVar(np.array([[1.0, 2.0, 3.0]], dtype=float)),
            "PSAL": FakeVar(np.array([[31.0, 32.0, 33.0]], dtype=float)),
            "TEMP_ADJUSTED": FakeVar(np.array([[10.0, 20.0, 30.0]], dtype=float)),
            "PSAL_ADJUSTED": FakeVar(np.array([[35.0, 36.0, 37.0]], dtype=float)),
            "PRES_QC": FakeVar(np.array([[4, 4, 4]], dtype=np.uint8)),
            "TEMP_ADJUSTED_QC": FakeVar(np.array([[4, 4, 4]], dtype=np.uint8)),
            "PSAL_ADJUSTED_QC": FakeVar(np.array([[4, 4, 4]], dtype=np.uint8)),
            "CYCLE_NUMBER": FakeVar(np.array([7], dtype=float)),
            "JULD": FakeVar(np.array([100.0], dtype=float)),
            "LATITUDE": FakeVar(np.array([45.0], dtype=float)),
            "LONGITUDE": FakeVar(np.array([-20.0], dtype=float)),
        }
    )

    monkeypatch.setattr("outlierdetect.argo._open_nc", lambda path: ds)
    from outlierdetect.argo import read_argo_file

    profiles = read_argo_file("demo_199001.nc", good_qc_only=True, min_levels=2, use_raw_values=True)

    assert len(profiles) == 1
    profile = profiles[0]
    assert profile.source_location == ("demo_199001.nc", 0)
    assert np.allclose(profile.temperature, np.array([1.0, 2.0, 3.0]))
    assert np.allclose(profile.salinity, np.array([31.0, 32.0, 33.0]))


def test_argo_reader_uses_raw_fallback_when_adjusted_salinity_is_missing(monkeypatch):
    class FakeVar:
        def __init__(self, data):
            self.data = np.asarray(data)

        def __getitem__(self, key):
            return self.data[key]

    class FakeDataset:
        def __init__(self, variables):
            self.variables = variables

        def __getitem__(self, key):
            return self.variables[key]

        def close(self):
            return None

    ds = FakeDataset(
        {
            "PRES_ADJUSTED": FakeVar(np.array([[0.0, 10.0, 20.0]], dtype=float)),
            "TEMP_ADJUSTED": FakeVar(np.array([[1.0, 2.0, 3.0]], dtype=float)),
            "PSAL": FakeVar(np.array([[31.0, 32.0, 33.0]], dtype=float)),
            "PRES_ADJUSTED_QC": FakeVar(np.array([[1, 1, 1]], dtype=np.uint8)),
            "TEMP_ADJUSTED_QC": FakeVar(np.array([[1, 1, 1]], dtype=np.uint8)),
            "PSAL_QC": FakeVar(np.array([[1, 1, 1]], dtype=np.uint8)),
            "CYCLE_NUMBER": FakeVar(np.array([7], dtype=float)),
            "JULD": FakeVar(np.array([100.0], dtype=float)),
            "LATITUDE": FakeVar(np.array([45.0], dtype=float)),
            "LONGITUDE": FakeVar(np.array([-20.0], dtype=float)),
        }
    )

    monkeypatch.setattr("outlierdetect.argo._open_nc", lambda path: ds)
    from outlierdetect.argo import read_argo_file

    with pytest.raises(KeyError):
        read_argo_file("demo_199001.nc", good_qc_only=False, min_levels=2, profile_type="adjusted")

    profiles = read_argo_file(
        "demo_199001.nc",
        good_qc_only=False,
        min_levels=2,
        profile_type="adjusted",
        raw_fallback=True,
    )

    assert len(profiles) == 1
    profile = profiles[0]
    assert np.allclose(profile.temperature, np.array([1.0, 2.0, 3.0]))
    assert np.allclose(profile.salinity, np.array([31.0, 32.0, 33.0]))


def test_netcdf_backend_pads_truncated_hdf5(tmp_path, monkeypatch):
    import sys
    import types

    from outlierdetect.netcdf_backend import _open_padded_truncated_hdf5

    path = tmp_path / "truncated.nc"
    path.write_bytes(b"1234567890")

    calls: list[tuple[str, str, int | None]] = []

    class FakeHandle:
        def close(self):
            return None

    def fake_dataset(path_arg, mode="r", memory=None):
        calls.append((path_arg, mode, None if memory is None else len(memory)))
        if memory is None:
            raise OSError("primary open failed")
        assert len(memory) == 16
        return FakeHandle()

    fake_netCDF4 = types.ModuleType("netCDF4")
    fake_netCDF4.Dataset = fake_dataset
    monkeypatch.setitem(sys.modules, "netCDF4", fake_netCDF4)

    handle = _open_padded_truncated_hdf5(
        path,
        OSError("Unable to synchronously open file (truncated file: eof = 10, sblock->base_addr = 0, stored_eof = 16)"),
    )

    assert handle is not None
    assert calls == [("inmemory.nc", "r", 16)]


def test_en4_training_builder_marks_source_metadata():
    profile = ArgoProfile(
        profile_id="demo_0001",
        pressure=np.array([0.0, 10.0, 20.0, 30.0, 45.0], dtype=float),
        temperature=np.array([10.0, 9.5, 9.0, 8.5, 8.0], dtype=float),
        salinity=np.array([35.0, 34.9, 34.8, 34.7, 34.6], dtype=float),
        cycle_number=1,
        juld=100.0,
        latitude=45.0,
        longitude=-20.0,
    )

    synthetic = build_en4_synthetic_examples([profile], seed=2, n_examples_per_profile=1)

    assert len(synthetic) == 1
    example = synthetic[0].example.profile
    assert example.attrs["source"] == "en4"
    assert example.attrs["en4_profile_id"] == "demo_0001"


def test_train_cli_accepts_en4_data_source():
    parser = _build_train_parser()
    args = parser.parse_args(
        [
            "--train-root",
            "C:\\data\\en4",
            "--data-source",
            "en4",
        ]
    )

    assert args.data_source == "en4"


def test_degrade_highres_profile_drops_negative_pressures():
    p_hr = np.array([-5.0, 0.0, 10.0, 20.0, 40.0, 80.0], dtype=float)
    t_hr = np.linspace(6.0, 2.0, p_hr.size)
    s_hr = np.linspace(34.0, 34.6, p_hr.size)

    synth = degrade_highres_profile(p_hr, t_hr, s_hr, rng=np.random.default_rng(2), grid_size=6)

    assert np.all(synth.example.profile.pressure >= 0.0)
    assert np.all(synth.truth_pressure_grid >= 0.0)
    assert synth.example.labels.pressure_grid is not None
    assert np.all(synth.example.labels.pressure_grid >= 0.0)


def test_sigma0_from_ts_uses_gsw(monkeypatch):
    import sys
    import types

    from outlierdetect.density import sigma0_from_ts

    fake_gsw = types.SimpleNamespace()

    def sa_from_sp(sp, pressure, lon, lat):
        return np.asarray(sp, dtype=float) + 0.5

    def ct_from_t(sa, temp, pressure):
        return np.asarray(temp, dtype=float) - 0.1

    def sigma0(sa, ct):
        return np.asarray(sa, dtype=float) - np.asarray(ct, dtype=float)

    fake_gsw.SA_from_SP = sa_from_sp
    fake_gsw.CT_from_t = ct_from_t
    fake_gsw.sigma0 = sigma0
    monkeypatch.setitem(sys.modules, "gsw", fake_gsw)

    out = sigma0_from_ts(np.array([34.0, 35.0]), np.array([10.0, 11.0]))
    assert np.allclose(out, np.array([24.6, 24.6]))


def test_argo_subsampling_stays_profile_specific():
    from outlierdetect.argo import ArgoProfile
    from outlierdetect.training.argo import build_argo_synthetic_examples

    profile_a = ArgoProfile(
        "a",
        np.array([0, 10, 30, 60, 120, 200, 320], dtype=float),
        np.linspace(6, 2, 7),
        np.linspace(34.0, 34.7, 7),
    )
    profile_b = ArgoProfile(
        "b",
        np.array([5, 15, 45, 90, 150, 240, 360, 500, 650], dtype=float),
        np.linspace(7, 1, 9),
        np.linspace(33.8, 35.0, 9),
    )

    synth = build_argo_synthetic_examples(
        [profile_a, profile_b],
        n_examples_per_profile=1,
        n_levels=5,
        seed=2,
        subsampling_alpha=0.0,
    )
    pressures = [item.example.profile.pressure for item in synth]

    assert len(pressures) == 2
    assert pressures[0].shape[0] >= 2
    assert pressures[1].shape[0] >= 2
    assert not np.array_equal(pressures[0], pressures[1])
    assert np.all(np.diff(pressures[0]) > 0)
    assert np.all(np.diff(pressures[1]) > 0)
    assert np.isclose(pressures[0][0], profile_a.pressure[0])
    assert np.isclose(pressures[1][0], profile_b.pressure[0])
    assert pressures[0][-1] <= profile_a.pressure[-1]
    assert pressures[1][-1] <= profile_b.pressure[-1]


def test_argo_profile_limit_samples_after_filtering_and_randomly(monkeypatch):
    from outlierdetect.argo import ArgoProfile
    from outlierdetect.training.argo import build_argo_synthetic_examples

    profiles = [
        ArgoProfile(
            "too_short",
            np.array([0.0, 10.0, 20.0], dtype=float),
            np.array([5.0, 4.6, 4.2], dtype=float),
            np.array([34.0, 34.1, 34.2], dtype=float),
        ),
        ArgoProfile(
            "keep_a",
            np.array([0.0, 10.0, 20.0, 30.0, 40.0], dtype=float),
            np.array([5.0, 4.7, 4.4, 4.1, 3.8], dtype=float),
            np.array([34.0, 34.1, 34.2, 34.3, 34.4], dtype=float),
        ),
        ArgoProfile(
            "keep_b",
            np.array([0.0, 12.0, 24.0, 36.0, 48.0], dtype=float),
            np.array([5.2, 4.9, 4.5, 4.0, 3.6], dtype=float),
            np.array([34.1, 34.2, 34.3, 34.4, 34.5], dtype=float),
        ),
        ArgoProfile(
            "keep_c",
            np.array([0.0, 15.0, 30.0, 45.0, 60.0], dtype=float),
            np.array([5.1, 4.8, 4.3, 3.9, 3.5], dtype=float),
            np.array([34.05, 34.15, 34.25, 34.35, 34.45], dtype=float),
        ),
    ]

    real_default_rng = np.random.default_rng

    class WrappedRNG:
        def __init__(self, rng, *, force_choice: bool = False):
            self._rng = rng
            self._force_choice = force_choice

        def choice(self, a, size=None, replace=True, p=None, axis=0, shuffle=True):
            if self._force_choice and a == 3 and size == 1 and replace is False and p is None:
                return np.array([2], dtype=np.int64)
            return self._rng.choice(a, size=size, replace=replace, p=p, axis=axis, shuffle=shuffle)

        def __getattr__(self, name):
            return getattr(self._rng, name)

    def fake_default_rng(seed=None):
        return WrappedRNG(real_default_rng(seed), force_choice=seed == 123)

    monkeypatch.setattr(np.random, "default_rng", fake_default_rng)

    synth = build_argo_synthetic_examples(
        profiles,
        n_examples_per_profile=1,
        n_levels=5,
        profile_limit=1,
        min_levels=5,
        seed=123,
    )

    assert len(synth) == 1
    assert synth[0].example.profile.profile_id == "keep_c"


def test_load_app_config_resolves_relative_paths(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "outlierdetect.toml"
    config_path.write_text(
        """
[paths]
data_root = "data"
model_checkpoint = "checkpoints/train_dataset_20ep.pt"
train_run_root = "runs/train"
predict_run_root = "runs/predict"

[heave]
source = "heave/sigma.nc"

[inputs]
residual_t = false
residual_s = true
sigma_t = false
sigma_s = true
sigma_vert = false
sigma_heave_t = true
sigma_heave_s = false
rho_ts = true
day_of_year = false

[train]
argo_root = "argo/train"
test_root = "argo/test"
profile_type = "raw"
raw_fallback = true
output = "checkpoints/train.pt"
run_root = "runs/train"
epochs = 12
learning_rate = 0.005
val_fraction = 0.2

[predict]
predict_root = "argo/predict"
profile_type = "adjusted"
raw_fallback = false
checkpoint = "checkpoints/predict.pt"
run_root = "runs/predict"
""",
        encoding="utf-8",
    )

    config = load_app_config(config_path)

    assert config.paths.data_root == config_dir / "data"
    assert config.paths.model_checkpoint == config_dir / "checkpoints/train_dataset_20ep.pt"
    assert config.paths.train_run_root == config_dir / "runs/train"
    assert config.paths.predict_run_root == config_dir / "runs/predict"
    assert config.heave.source == config_dir / "heave/sigma.nc"
    assert config.train.train_root == config_dir / "argo/train"
    assert config.train.test_root == config_dir / "argo/test"
    assert config.train.profile_type == "raw"
    assert config.train.raw_fallback is True
    assert config.train.output == config_dir / "checkpoints/train.pt"
    assert config.predict.predict_root == config_dir / "argo/predict"
    assert config.predict.profile_type == "adjusted"
    assert config.predict.raw_fallback is False
    assert config.predict.checkpoint == config_dir / "checkpoints/predict.pt"


def test_resolved_run_config_dict_overrides_toml_defaults(tmp_path):
    config = load_app_config(None)
    args = Namespace(
        config=tmp_path / "outlierdetect.toml",
        train_root=tmp_path / "argo",
        checkpoint=tmp_path / "checkpoint.pt",
        output=tmp_path / "model.pt",
        seed=99,
        profile_limit=3,
        test_root=tmp_path / "argo-test",
        profile_type="raw",
        raw_fallback=True,
        n_examples_per_profile=2,
        n_levels=21,
        min_levels=6,
        grid_size=64,
        upper_ocean_bias=1.9,
        epochs=14,
        batch_size=4,
        learning_rate=0.01,
        val_fraction=0.25,
        test_augment=False,
        device="cpu",
        run_root=tmp_path / "runs",
        epoch_plot_count=5,
        good_qc_only=False,
        pattern="**/*.nc",
        use_residual_t=False,
        use_residual_s=True,
        use_sigma_t=False,
        use_sigma_s=True,
        use_sigma_vert=False,
        use_sigma_heave_t=True,
        use_sigma_heave_s=False,
        use_rho_ts=True,
        use_day_of_year=False,
        sigma_heave_source=False,
    )

    resolved = resolved_run_config_dict(config=config, command="train", args=args)

    assert resolved["paths"]["data_root"] == str(tmp_path / "argo")
    assert resolved["paths"]["model_checkpoint"] == str(tmp_path / "model.pt")
    assert resolved["paths"]["train_run_root"] == str(tmp_path / "runs")
    assert resolved["train"]["train_root"] == str(tmp_path / "argo")
    assert resolved["train"]["test_root"] == str(tmp_path / "argo-test")
    assert resolved["train"]["profile_type"] == "raw"
    assert resolved["train"]["raw_fallback"] is True
    assert resolved["train"]["epochs"] == 14
    assert resolved["train"]["learning_rate"] == 0.01
    assert resolved["train"]["run_root"] == str(tmp_path / "runs")
    assert resolved["inputs"]["residual_t"] is False
    assert resolved["inputs"]["sigma_vert"] is False
    assert resolved["heave"]["source"] is False
    assert resolved["runtime"]["command"] == "train"
    assert resolved["runtime"]["train_root"] == str(tmp_path / "argo")


def test_config_init_writes_starter_toml(tmp_path, capsys):
    from outlierdetect import cli

    output = tmp_path / "config" / "outlierdetect.toml"
    cli.main(["config", "init", "--output", str(output)])

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "written"
    assert payload["output"] == str(output)
    text = output.read_text(encoding="utf-8")
    assert "[paths]" in text
    assert "train_root = \"data\"" in text
    assert "source = false" in text
    assert "outlierdetect config init" in text


def test_config_show_prints_default_template(capsys):
    from outlierdetect import cli

    cli.main(["config", "show"])
    text = capsys.readouterr().out
    assert "[train]" in text
    assert "train_root = \"data\"" in text
    assert "outlierdetect config show" in text


def test_config_validate_prints_resolved_config(tmp_path, capsys):
    from outlierdetect import cli

    config_path = tmp_path / "outlierdetect.toml"
    config_path.write_text(
        """
[paths]
data_root = "data"
model_checkpoint = "checkpoints/train_dataset_20ep.pt"

[train]
argo_root = "argo/train"
output = "checkpoints/train.pt"

[predict]
predict_root = "argo/predict"
checkpoint = "checkpoints/predict.pt"
""",
        encoding="utf-8",
    )

    cli.main(["config", "validate", "--config", str(config_path)])
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "valid"
    assert payload["config_path"] == str(config_path.resolve())
    assert payload["config"]["paths"]["data_root"] == str(tmp_path / "data")
    assert payload["config"]["train"]["train_root"] == str(tmp_path / "argo/train")
    assert payload["config"]["train"]["output"] == str(tmp_path / "checkpoints/train.pt")
    assert payload["config"]["predict"]["predict_root"] == str(tmp_path / "argo/predict")
    assert payload["config"]["predict"]["checkpoint"] == str(tmp_path / "checkpoints/predict.pt")


def test_training_run_writer_updates_progress_each_epoch(tmp_path, monkeypatch):
    import torch

    from outlierdetect.training.artifacts import TrainingRunWriter

    synth = degrade_highres_profile(
        np.linspace(0, 500, 60),
        5.0 - 3.0 * np.exp(-np.linspace(0, 500, 60) / 160.0),
        34.1 + 0.4 * (1.0 - np.exp(-np.linspace(0, 500, 60) / 200.0)),
        rng=np.random.default_rng(3),
        profile_id="run_writer_profile",
    )
    examples = [synth.example, synth.example]

    class DummyModel(torch.nn.Module):
        def forward(self, features, mask=None, recon_pressure=None):
            batch = int(features.shape[0])
            grid = 20
            profile = torch.zeros((batch,), dtype=features.dtype, device=features.device)
            point = torch.zeros((batch, grid, 3), dtype=features.dtype, device=features.device)
            nuisance_mean = torch.zeros((batch, 4), dtype=features.dtype, device=features.device)
            nuisance_log_std = torch.zeros((batch, 4), dtype=features.dtype, device=features.device)
            recon = torch.zeros((batch, grid, 2), dtype=features.dtype, device=features.device)
            recon_log_std = torch.zeros((batch, grid, 2), dtype=features.dtype, device=features.device)
            return {
                "profile_logit": profile,
                "point_logits": point,
                "nuisance_mean": nuisance_mean,
                "nuisance_log_std": nuisance_log_std,
                "recon_mean": recon,
                "recon_log_std": recon_log_std,
            }

    def fake_plot(self, path, **kwargs):
        path.write_text("plot", encoding="utf-8")

    monkeypatch.setattr("outlierdetect.training.artifacts.TrainingRunWriter._save_reconstruction_plot", fake_plot)

    writer = TrainingRunWriter(tmp_path, examples, plot_count=1, seed=5)
    history = [
        {"train_total": 1.5, "train_reconstruction": 0.7, "epoch": 1.0},
        {"val_total": 1.2, "val_reconstruction": 0.6, "epoch": 1.0},
    ]
    writer.record_epoch(
        epoch=1,
        model=DummyModel(),
        history=history,
        device="cpu",
        n_train_examples=1,
        n_val_examples=1,
    )

    progress_path = writer.progress_path
    assert progress_path.exists()
    payload = json.loads(progress_path.read_text(encoding="utf-8"))
    assert payload["current_epoch"] == 1
    assert payload["epochs"][0]["train"]["total"] == 1.5
    assert payload["epochs"][0]["val"]["reconstruction"] == 0.6
    assert len(payload["plot_files"]) == 1
    assert (writer.run_dir / payload["plot_files"][0]).exists()
    assert len(payload["selected_profiles"]) == 1
    assert np.allclose(payload["selected_profiles"][0]["nuisance_head_mean"], 0.0)
    assert np.allclose(payload["selected_profiles"][0]["nuisance_head_std"], 1.0)
    prediction_path = writer.run_dir / payload["selected_profiles"][0]["prediction_file"]
    assert prediction_path.exists()
    prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
    assert np.isclose(prediction["profile_bad_probability"], 0.5)
    assert len(prediction["point_bad_t"]) == 20
    assert len(prediction["point_bad_s"]) == 20
    assert len(prediction["point_density_inconsistent"]) == 20
    assert np.allclose(prediction["nuisance_head_mean"], 0.0)
    assert np.allclose(prediction["nuisance_head_std"], 1.0)

    final = writer.finalize(history=history, checkpoint_path=tmp_path / "checkpoint.pt")
    payload = json.loads(progress_path.read_text(encoding="utf-8"))
    assert payload["status"] == "complete"
    assert payload["checkpoint_path"].endswith("checkpoint.pt")
    assert final["status"] == "complete"


def test_train_main_writes_epoch_progress(tmp_path, monkeypatch):
    from outlierdetect import cli
    from outlierdetect.training.synthetic import degrade_highres_profile

    synth = degrade_highres_profile(
        np.linspace(0, 500, 60),
        5.0 - 3.0 * np.exp(-np.linspace(0, 500, 60) / 160.0),
        34.1 + 0.4 * (1.0 - np.exp(-np.linspace(0, 500, 60) / 200.0)),
        rng=np.random.default_rng(11),
        profile_id="train_main_profile",
    )
    synthetic = [synth]

    def fake_build_argo_synthetic_examples(*args, **kwargs):
        return synthetic

    def fake_fit_model(
        model,
        train_loader,
        val_loader=None,
        *,
        eval_label="val",
        device="cpu",
        weights=None,
        grad_clip=1.0,
        epochs=1,
        optimizer=None,
        learning_rate=1e-3,
        epoch_callback=None,
        progress=True,
        normalization_accumulator=None,
        normalization_callback=None,
        **kwargs,
    ):
        history = [{"train_total": 1.0, "epoch": 1.0}]
        if epoch_callback is not None:
            epoch_callback(1, model, history)
        return history

    def fake_plot(self, path, **kwargs):
        path.write_text("plot", encoding="utf-8")

    monkeypatch.setattr(cli, "build_argo_synthetic_examples", fake_build_argo_synthetic_examples)
    monkeypatch.setattr(cli, "fit_model", fake_fit_model)
    monkeypatch.setattr("outlierdetect.training.artifacts.TrainingRunWriter._save_reconstruction_plot", fake_plot)

    cli.train_main(
        [
            "--train-root",
            str(tmp_path / "argo"),
            "--run-root",
            str(tmp_path / "runs"),
            "--epochs",
            "1",
            "--batch-size",
            "1",
            "--val-fraction",
            "0",
            "--device",
            "cpu",
        ]
    )

    progress_files = list((tmp_path / "runs").rglob("progress.json"))
    assert len(progress_files) == 1
    payload = json.loads(progress_files[0].read_text(encoding="utf-8"))
    assert payload["status"] == "complete"
    assert payload["current_epoch"] == 1
    assert len(payload["plot_files"]) == 1
    assert len(payload["selected_profiles"]) == 1
    prediction_path = progress_files[0].parent / payload["selected_profiles"][0]["prediction_file"]
    assert prediction_path.exists()


def test_train_main_uses_test_root_without_augment(tmp_path, monkeypatch):
    from outlierdetect import cli
    from outlierdetect.argo import ArgoProfile
    from outlierdetect.training.synthetic import degrade_highres_profile

    train_root = tmp_path / "train"
    test_root = tmp_path / "test"

    train_synth = degrade_highres_profile(
        np.linspace(0, 500, 60),
        5.0 - 3.0 * np.exp(-np.linspace(0, 500, 60) / 160.0),
        34.1 + 0.4 * (1.0 - np.exp(-np.linspace(0, 500, 60) / 200.0)),
        rng=np.random.default_rng(11),
        profile_id="train_main_train_profile",
    )
    raw_test_profile = ArgoProfile(
        profile_id="train_main_raw_test_profile",
        source_location=("raw.nc", 3),
        pressure=np.array([0.0, 25.0, 75.0], dtype=float),
        temperature=np.array([4.9, 4.4, 3.9], dtype=float),
        salinity=np.array([34.02, 34.08, 34.15], dtype=float),
        cycle_number=2,
        float_wmo="5901234",
        juld=12347.0,
    )

    calls = []
    raw_calls = {}

    def fake_build_argo_synthetic_examples(root, **kwargs):
        calls.append(str(root))
        if str(root) == str(train_root):
            return [train_synth]
        raise AssertionError(f"Unexpected root: {root}")

    def fake_iter_argo_files(root, **kwargs):
        raw_calls["root"] = str(root)
        raw_calls["good_qc_only"] = kwargs.get("good_qc_only")
        raw_calls["profile_type"] = kwargs.get("profile_type")
        raw_calls["raw_fallback"] = kwargs.get("raw_fallback")
        return [raw_test_profile]

    captured = {}

    def fake_fit_model(
        model,
        train_loader,
        val_loader=None,
        *,
        eval_label="val",
        device="cpu",
        weights=None,
        grad_clip=1.0,
        epochs=1,
        optimizer=None,
        learning_rate=1e-3,
        epoch_callback=None,
        progress=True,
        normalization_accumulator=None,
        normalization_callback=None,
        **kwargs,
    ):
        captured["train_ids"] = [ex.profile.profile_id for ex in train_loader.dataset.examples]
        captured["val_loader_none"] = val_loader is None
        captured["eval_ids"] = [] if val_loader is None else [ex.profile.profile_id for ex in val_loader.dataset.examples]
        captured["eval_label"] = eval_label
        history = [{"train_total": 1.0, "epoch": 1.0}]
        if epoch_callback is not None:
            epoch_callback(1, model, history)
        return history

    def fake_plot(self, path, **kwargs):
        path.write_text("plot", encoding="utf-8")

    monkeypatch.setattr(cli, "build_argo_synthetic_examples", fake_build_argo_synthetic_examples)
    monkeypatch.setattr(cli, "iter_argo_files", fake_iter_argo_files)
    monkeypatch.setattr(cli, "fit_model", fake_fit_model)
    monkeypatch.setattr("outlierdetect.training.artifacts.TrainingRunWriter._save_reconstruction_plot", fake_plot)

    cli.train_main(
        [
            "--train-root",
            str(train_root),
            "--test-root",
            str(test_root),
            "--run-root",
            str(tmp_path / "runs"),
            "--epochs",
            "1",
            "--batch-size",
            "1",
            "--val-fraction",
            "0.25",
            "--device",
            "cpu",
        ]
    )

    assert calls == [str(train_root)]
    assert raw_calls["root"] == str(test_root)
    assert raw_calls["good_qc_only"] is False
    assert raw_calls["profile_type"] == "raw"
    assert raw_calls["raw_fallback"] is False
    assert captured["train_ids"] == ["train_main_train_profile"]
    assert captured["val_loader_none"] is True
    assert captured["eval_ids"] == []
    assert captured["eval_label"] == "test"

    progress_files = list((tmp_path / "runs").rglob("progress.json"))
    assert len(progress_files) == 1
    payload = json.loads(progress_files[0].read_text(encoding="utf-8"))
    assert payload["status"] == "complete"
    assert payload["eval_label"] == "test"
    assert payload["n_test_examples"] == 1
    assert payload["epochs"][0]["train"]["total"] == 1.0
    assert "test" not in payload["epochs"][0]
    assert payload["selected_profiles"][0]["profile_id"] == "train_main_raw_test_profile"
    assert (progress_files[0].parent / "test_profiles.csv").read_text().splitlines() == [
        "source_file,profile_index,profile_id", "raw.nc,3,train_main_raw_test_profile",
    ]


def test_train_main_uses_test_root_with_augment(tmp_path, monkeypatch):
    from outlierdetect import cli
    from outlierdetect.training.synthetic import degrade_highres_profile

    train_root = tmp_path / "train"
    test_root = tmp_path / "test"

    train_synth = degrade_highres_profile(
        np.linspace(0, 500, 60),
        5.0 - 3.0 * np.exp(-np.linspace(0, 500, 60) / 160.0),
        34.1 + 0.4 * (1.0 - np.exp(-np.linspace(0, 500, 60) / 200.0)),
        rng=np.random.default_rng(11),
        profile_id="train_main_train_profile",
    )
    test_synth = degrade_highres_profile(
        np.linspace(0, 500, 60),
        4.8 - 2.8 * np.exp(-np.linspace(0, 500, 60) / 150.0),
        34.05 + 0.35 * (1.0 - np.exp(-np.linspace(0, 500, 60) / 190.0)),
        rng=np.random.default_rng(12),
        profile_id="train_main_test_profile",
    )

    calls = []

    def fake_build_argo_synthetic_examples(root, **kwargs):
        calls.append((str(root), kwargs.get("profile_type"), kwargs.get("raw_fallback")))
        if str(root) == str(train_root):
            return [train_synth]
        if str(root) == str(test_root):
            return [test_synth]
        raise AssertionError(f"Unexpected root: {root}")

    captured = {}

    def fake_fit_model(
        model,
        train_loader,
        val_loader=None,
        *,
        eval_label="val",
        device="cpu",
        weights=None,
        grad_clip=1.0,
        epochs=1,
        optimizer=None,
        learning_rate=1e-3,
        epoch_callback=None,
        progress=True,
        normalization_accumulator=None,
        normalization_callback=None,
        **kwargs,
    ):
        captured["train_ids"] = [ex.profile.profile_id for ex in train_loader.dataset.examples]
        captured["val_loader_none"] = val_loader is None
        captured["eval_ids"] = [] if val_loader is None else [ex.profile.profile_id for ex in val_loader.dataset.examples]
        captured["eval_label"] = eval_label
        history = [{"train_total": 1.0, "test_total": 0.5, "epoch": 1.0}]
        if epoch_callback is not None:
            epoch_callback(1, model, history)
        return history

    def fake_plot(self, path, **kwargs):
        path.write_text("plot", encoding="utf-8")

    monkeypatch.setattr(cli, "build_argo_synthetic_examples", fake_build_argo_synthetic_examples)
    monkeypatch.setattr(cli, "fit_model", fake_fit_model)
    monkeypatch.setattr("outlierdetect.training.artifacts.TrainingRunWriter._save_reconstruction_plot", fake_plot)

    cli.train_main(
        [
            "--train-root",
            str(train_root),
            "--test-root",
            str(test_root),
            "--test-augment",
            "--run-root",
            str(tmp_path / "runs"),
            "--epochs",
            "1",
            "--batch-size",
            "1",
            "--val-fraction",
            "0.25",
            "--device",
            "cpu",
        ]
    )

    assert calls == [
        (str(train_root), "adjusted", False),
        (str(test_root), "raw", False),
    ]
    assert captured["train_ids"] == ["train_main_train_profile"]
    assert captured["val_loader_none"] is False
    assert captured["eval_ids"] == ["train_main_test_profile"]
    assert captured["eval_label"] == "test"

    progress_files = list((tmp_path / "runs").rglob("progress.json"))
    assert len(progress_files) == 1
    payload = json.loads(progress_files[0].read_text(encoding="utf-8"))
    assert payload["status"] == "complete"
    assert payload["eval_label"] == "test"
    assert payload["n_test_examples"] == 1
    assert payload["epochs"][0]["test"]["total"] == 0.5


def test_train_main_saves_best_detection_checkpoint(tmp_path, monkeypatch):
    from outlierdetect import cli
    from outlierdetect.training.synthetic import degrade_highres_profile

    synthetic_examples = [
        degrade_highres_profile(
            np.linspace(0, 500, 60),
            5.0 - 3.0 * np.exp(-np.linspace(0, 500, 60) / 160.0),
            34.1 + 0.4 * (1.0 - np.exp(-np.linspace(0, 500, 60) / 200.0)),
            rng=np.random.default_rng(11),
            profile_id="best_checkpoint_train_1",
        ),
        degrade_highres_profile(
            np.linspace(0, 500, 60),
            4.8 - 2.8 * np.exp(-np.linspace(0, 500, 60) / 150.0),
            34.05 + 0.35 * (1.0 - np.exp(-np.linspace(0, 500, 60) / 190.0)),
            rng=np.random.default_rng(12),
            profile_id="best_checkpoint_train_2",
        ),
    ]

    saved_checkpoints: dict[str, dict[str, object]] = {}

    def fake_build_argo_synthetic_examples(*args, **kwargs):
        return synthetic_examples

    def fake_fit_model(
        model,
        train_loader,
        val_loader=None,
        *,
        eval_label="val",
        device="cpu",
        weights=None,
        grad_clip=1.0,
        epochs=1,
        optimizer=None,
        learning_rate=1e-3,
        epoch_callback=None,
        progress=True,
        normalization_accumulator=None,
        normalization_callback=None,
        **kwargs,
    ):
        history: list[dict[str, float]] = []
        epoch_payloads = [
            (1, 1.2, 0.6, 0.4, 1.2),
            (2, 0.9, 0.25, 0.2, 1.0),
            (3, 0.8, 0.30, 0.18, 0.65),
        ]
        for epoch, train_total, val_profile_qc, val_point_qc, val_nuisance in epoch_payloads:
            history.append({"train_total": float(train_total), "epoch": float(epoch)})
            history.append(
                {
                    "val_total": float(train_total - 0.1),
                    "val_profile_qc": float(val_profile_qc),
                    "val_point_qc": float(val_point_qc),
                    "val_nuisance": float(val_nuisance),
                    "epoch": float(epoch),
                }
            )
            if epoch_callback is not None:
                epoch_callback(epoch, model, history)
        return history

    def fake_save_checkpoint(path, model, metadata=None):
        saved_checkpoints[str(path)] = {
            "path": str(path),
            "metadata": metadata,
        }

    def fake_plot(self, path, **kwargs):
        path.write_text("plot", encoding="utf-8")

    monkeypatch.setattr(cli, "build_argo_synthetic_examples", fake_build_argo_synthetic_examples)
    monkeypatch.setattr(cli, "fit_model", fake_fit_model)
    monkeypatch.setattr(cli, "save_checkpoint", fake_save_checkpoint)
    monkeypatch.setattr("outlierdetect.training.artifacts.TrainingRunWriter._save_reconstruction_plot", fake_plot)

    output_path = tmp_path / "checkpoint.pt"
    cli.train_main(
        [
            "--train-root",
            str(tmp_path / "train"),
            "--output",
            str(output_path),
            "--run-root",
            str(tmp_path / "runs"),
            "--epochs",
            "3",
            "--batch-size",
            "1",
            "--val-fraction",
            "0.5",
            "--epoch-plot-count",
            "1",
            "--device",
            "cpu",
        ]
    )

    detection_path = str(cli._checkpoint_variant_path(output_path, "best_detection"))
    nuisance_path = str(cli._checkpoint_variant_path(output_path, "best_nuisance"))
    assert str(output_path) in saved_checkpoints
    assert detection_path in saved_checkpoints
    assert nuisance_path in saved_checkpoints

    detection = saved_checkpoints[detection_path]
    detection_selection = detection["metadata"]["checkpoint_selection"]
    assert detection["metadata"]["checkpoint_role"] == "best_detection"
    assert detection_selection["monitor"] == "val_profile_qc + val_point_qc"
    assert detection_selection["best_epoch"] == 2
    assert np.isclose(detection_selection["best_score"], 0.45)

    nuisance = saved_checkpoints[nuisance_path]
    nuisance_selection = nuisance["metadata"]["checkpoint_selection"]
    assert nuisance["metadata"]["checkpoint_role"] == "best_nuisance"
    assert nuisance_selection["monitor"] == "val_nuisance"
    assert nuisance_selection["best_epoch"] == 3
    assert np.isclose(nuisance_selection["best_score"], 0.65)

    final = saved_checkpoints[str(output_path)]
    assert final["path"] == str(output_path)
    assert final["metadata"]["checkpoint_role"] == "final"
    related = final["metadata"]["related_checkpoints"]
    assert related["best_detection"]["path"] == detection_path
    assert related["best_detection"]["epoch"] == 2
    assert np.isclose(related["best_detection"]["score"], 0.45)
    assert related["best_nuisance"]["path"] == nuisance_path
    assert related["best_nuisance"]["epoch"] == 3
    assert np.isclose(related["best_nuisance"]["score"], 0.65)

    progress_files = list((tmp_path / "runs").rglob("progress.json"))
    assert len(progress_files) == 1
    payload = json.loads(progress_files[0].read_text(encoding="utf-8"))
    assert payload["checkpoint_path"].endswith("checkpoint.pt")
    assert payload["checkpoint_paths"]["final"] == str(output_path)
    assert payload["checkpoint_paths"]["best_detection"] == detection_path
    assert payload["checkpoint_paths"]["best_nuisance"] == nuisance_path
    assert payload["epochs"][-1]["epoch"] == 3


def test_predict_main_writes_probability_json(tmp_path, monkeypatch):
    from outlierdetect import cli
    from outlierdetect.argo import ArgoProfile
    import torch

    profiles = [
        ArgoProfile(
            profile_id="pred_001",
            pressure=np.array([0.0, 10.0, 30.0], dtype=float),
            temperature=np.array([5.0, 4.6, 4.1], dtype=float),
            salinity=np.array([34.0, 34.1, 34.2], dtype=float),
            cycle_number=1,
            float_wmo="5900001",
            juld=12345.0,
        ),
        ArgoProfile(
            profile_id="pred_002",
            pressure=np.array([0.0, 15.0, 45.0], dtype=float),
            temperature=np.array([4.8, 4.3, 3.8], dtype=float),
            salinity=np.array([34.05, 34.12, 34.18], dtype=float),
            cycle_number=2,
            float_wmo="5900002",
            juld=12346.0,
        ),
    ]

    class DummyModel(torch.nn.Module):
        def forward(self, features, mask=None, recon_pressure=None):
            batch = int(features.shape[0])
            levels = int(features.shape[1])
            grid = int(recon_pressure.shape[1]) if recon_pressure is not None else 80
            profile = torch.zeros((batch,), dtype=features.dtype, device=features.device)
            point = torch.zeros((batch, levels, 3), dtype=features.dtype, device=features.device)
            nuisance_mean = torch.zeros((batch, 4), dtype=features.dtype, device=features.device)
            nuisance_log_std = torch.zeros((batch, 4), dtype=features.dtype, device=features.device)
            recon = torch.zeros((batch, grid, 2), dtype=features.dtype, device=features.device)
            recon_log_std = torch.zeros((batch, grid, 2), dtype=features.dtype, device=features.device)
            return {
                "profile_logit": profile,
                "point_logits": point,
                "nuisance_mean": nuisance_mean,
                "nuisance_log_std": nuisance_log_std,
                "recon_mean": recon,
                "recon_log_std": recon_log_std,
            }

    def fake_load_model_from_checkpoint(path, model_factory, *, map_location="cpu"):
        return DummyModel(), {
            "input_dim": 34,
            "grid_size": 80,
            "normalization": None,
            "feature_names": [f"f{i}" for i in range(34)],
        }

    captured = {}

    def fake_iter_argo_files(*args, **kwargs):
        captured["good_qc_only"] = kwargs.get("good_qc_only")
        return profiles

    monkeypatch.setattr(cli, "iter_argo_files", fake_iter_argo_files)
    monkeypatch.setattr(cli, "load_model_from_checkpoint", fake_load_model_from_checkpoint)

    run_root = tmp_path / "predict-runs"
    cli.main(
        [
            "--predict",
            "--predict-root",
            str(tmp_path / "argo"),
            "--checkpoint",
            str(tmp_path / "checkpoint.pt"),
            "--run-root",
            str(run_root),
            "--device",
            "cpu",
        ]
    )

    progress_files = list(run_root.rglob("progress.json"))
    assert len(progress_files) == 1
    payload = json.loads(progress_files[0].read_text(encoding="utf-8"))
    assert payload["status"] == "complete"
    assert payload["mode"] == "predict"
    assert payload["n_profiles"] == 2
    assert payload["n_predicted"] == 2
    assert payload["n_failed"] == 0
    assert payload["plot_count"] == 2
    assert len(payload["prediction_files"]) == 2
    assert len(payload["plot_files"]) == 2
    assert captured["good_qc_only"] is False
    assert np.allclose(payload["selected_profiles"][0]["nuisance_head_mean"], 0.0)
    assert np.allclose(payload["selected_profiles"][0]["nuisance_head_std"], 1.0)

    prediction_dir = progress_files[0].parent / "predictions"
    plot_dir = progress_files[0].parent / "plots" / "predict"
    assert len(list(prediction_dir.glob("*.json"))) == 2
    assert len(list(plot_dir.glob("*.png"))) == 2
    for prediction_file in payload["prediction_files"]:
        prediction_path = progress_files[0].parent / prediction_file
        assert prediction_path.exists()
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
        assert np.isclose(prediction["profile_bad_probability"], 0.5)
        assert len(prediction["point_bad_t"]) == 3
        assert len(prediction["point_bad_s"]) == 3
        assert len(prediction["point_density_inconsistent"]) == 3
        assert np.allclose(prediction["nuisance_head_mean"], 0.0)
        assert np.allclose(prediction["nuisance_head_std"], 1.0)


def test_predict_main_can_apply_good_qc_only(tmp_path, monkeypatch):
    from outlierdetect import cli
    from outlierdetect.argo import ArgoProfile
    import torch

    profiles = [
        ArgoProfile(
            profile_id="pred_002",
            pressure=np.array([0.0, 10.0, 30.0], dtype=float),
            temperature=np.array([5.0, 4.6, 4.1], dtype=float),
            salinity=np.array([34.0, 34.1, 34.2], dtype=float),
            cycle_number=2,
            float_wmo="5900002",
            juld=12346.0,
        )
    ]

    class DummyModel(torch.nn.Module):
        def forward(self, features, mask=None, recon_pressure=None):
            batch = int(features.shape[0])
            levels = int(features.shape[1])
            grid = int(recon_pressure.shape[1]) if recon_pressure is not None else 80
            profile = torch.zeros((batch,), dtype=features.dtype, device=features.device)
            point = torch.zeros((batch, levels, 3), dtype=features.dtype, device=features.device)
            nuisance_mean = torch.zeros((batch, 4), dtype=features.dtype, device=features.device)
            nuisance_log_std = torch.zeros((batch, 4), dtype=features.dtype, device=features.device)
            recon = torch.zeros((batch, grid, 2), dtype=features.dtype, device=features.device)
            recon_log_std = torch.zeros((batch, grid, 2), dtype=features.dtype, device=features.device)
            return {
                "profile_logit": profile,
                "point_logits": point,
                "nuisance_mean": nuisance_mean,
                "nuisance_log_std": nuisance_log_std,
                "recon_mean": recon,
                "recon_log_std": recon_log_std,
            }

    def fake_load_model_from_checkpoint(path, model_factory, *, map_location="cpu"):
        return DummyModel(), {
            "input_dim": 34,
            "grid_size": 80,
            "normalization": None,
            "feature_names": [f"f{i}" for i in range(34)],
        }

    captured = {}

    def fake_iter_argo_files(*args, **kwargs):
        captured["good_qc_only"] = kwargs.get("good_qc_only")
        return profiles

    monkeypatch.setattr(cli, "iter_argo_files", fake_iter_argo_files)
    monkeypatch.setattr(cli, "load_model_from_checkpoint", fake_load_model_from_checkpoint)

    run_root = tmp_path / "predict-runs"
    cli.main(
        [
            "--predict",
            "--predict-root",
            str(tmp_path / "argo"),
            "--checkpoint",
            str(tmp_path / "checkpoint.pt"),
            "--run-root",
            str(run_root),
            "--device",
            "cpu",
            "--good-qc-only",
        ]
    )

    assert captured["good_qc_only"] is True
    progress_files = list(run_root.rglob("progress.json"))
    assert len(progress_files) == 1
    payload = json.loads(progress_files[0].read_text(encoding="utf-8"))
    assert payload["plot_count"] == 1
    assert len(payload["plot_files"]) == 1
