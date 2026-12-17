import json
from pathlib import Path

import numpy as np
import pytest
import torch
from netCDF4 import Dataset

from outlierdetect.temporal.__main__ import main
from outlierdetect.temporal.examples import PARAMETERS, collate, make_example
from outlierdetect.temporal.metrics import EpochMetrics, calibration_scores
from outlierdetect.temporal.model import TemporalNet, correction, losses
from outlierdetect.temporal.sources import (
    Cast,
    discover,
    paired_casts,
    read_instrument,
    split_instruments,
)


def write_profiles(path, days, *, levels=16, transpose=False, use_juld=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as ds:
        ds.createDimension("N_PROF", len(days))
        ds.createDimension("N_LEVELS", levels)
        dims = ("N_PROF", "N_LEVELS")
        ds.createVariable("CYCLE_NUMBER", "i4", ("N_PROF",))[:] = days
        if use_juld:
            ds.createVariable("JULD", "f8", ("N_PROF",))[:] = np.array(days) + 20000
        p = np.tile(np.linspace(900, 0, levels), (len(days), 1))
        for name, array in (("PRES", p), ("TEMP", 5 - p / 200), ("PSAL", 34 + p / 900)):
            for suffix in ("",) if name == "PRES" else ("", "_ADJUSTED"):
                var = ds.createVariable(name + suffix, "f8", dims[::-1] if transpose else dims)
                var[:] = array.T if transpose else array
        qc = ds.createVariable("TEMP_ADJUSTED_QC", "S1", dims[::-1] if transpose else dims)
        qc[:] = np.full(qc.shape, b"1")
        qc[0, 0] = b"4"


@pytest.fixture
def roots(tmp_path):
    a, m = tmp_path / "argo", tmp_path / "meop"
    write_profiles(a / "1234567/profiles/a.nc", [8], levels=31)
    write_profiles(a / "1234567/profiles/b.nc", [2], levels=38)
    write_profiles(a / "2222222/profiles/c.nc", [9, 3], use_juld=False)
    write_profiles(m / "tag-a_lr0_prof.nc", [6, 1, 4], transpose=True)
    write_profiles(m / "tag-a_fr1_prof.nc", [1, 6], levels=100)
    write_profiles(m / "tag-a_hr1_prof.nc", [6, 4, 1], levels=92)
    write_profiles(m / "tag-b-LR0.nc", [1, 2, 3, 4])
    write_profiles(m / "tag-b-HR1.nc", [2, 1, 4, 3], levels=32)
    for product in ("lr1", "hr0", "hr2", "fr0"):
        write_profiles(m / f"tag-a_{product}_prof.nc", [9, 3])
    return a, m


def test_instrument_boundaries_order_and_qc(roots):
    sources = discover(*roots)
    assert [s.kind for s in sources] == ["argo", "argo", "meop", "meop"]
    assert [len(s.files) for s in sources] == [2, 1, 1, 1]
    casts = [read_instrument(s) for s in sources]
    assert [[c.cycle for c in seq] for seq in casts] == [[2, 8], [3, 9], [1, 4, 6], [1, 2, 3, 4]]
    assert [c.row for c in casts[2]] == [1, 2, 0]
    assert len(casts[2][-1].pressure) == 16
    assert np.all(np.diff(casts[2][-1].pressure) > 0)
    train, val = split_instruments(sources, 0.5, 42)
    assert len(train) == len(val) == 2
    assert {s.kind for s in train} == {s.kind for s in val} == {"argo", "meop"}
    assert split_instruments([sources[0], sources[2]], 0.1, 42)[1] == []
    assert set(train).isdisjoint(val)
    assert split_instruments(sources, 0.5, 42) == (train, val)


def test_only_argo_simulated_and_no_reference(roots, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("No climatology or profile-derived reference should be used")

    monkeypatch.setattr("outlierdetect.climatology.load_climatology_reference", forbidden)
    casts = read_instrument(discover(*roots)[0])
    original = casts[0].ts.copy()
    example = make_example(casts, "argo", rng=np.random.default_rng(42), sparse_probability=1.0)
    assert example.parameters is not None
    assert len(example.rows[0]["pressure"]) < 30
    source = discover(*roots)[2]
    inputs, refs = paired_casts(source, read_instrument(source))
    assert [r.cycle for r in refs] == [1, 4, 6]
    assert [r.path for r in refs] == [source.fr1, source.hr1, source.fr1]
    meop = make_example(
        inputs,
        "meop",
        references=refs,
        fr1_path=source.fr1,
        rng=np.random.default_rng(5),
        max_levels=5,
    )
    assert meop.parameters is None
    for row, cast in zip(meop.rows, inputs, strict=True):
        np.testing.assert_array_equal(row["observed"], cast.ts)
        np.testing.assert_array_equal(row["pressure"], cast.pressure)
        assert row["profile_target"] == -1
    raw = make_example(casts, "argo")
    assert raw.parameters is None and "truth" not in raw.rows[0]
    np.testing.assert_array_equal(raw.rows[0]["observed"], original)


def test_shared_physical_bias_and_drift():
    theta = torch.tensor([[0.1, 0.5, 0.05, 0.1, -0.02, 0.04]])
    p = torch.tensor([[[0.0, 200.0], [0.0, 1000.0], [0.0, 2000.0]]])
    age = torch.tensor([[0.0, 0.25, 1.0]])
    expected = torch.tensor(
        [[[[0.1, 0.05], [0.2, 0.07]], [[0.095, 0.06], [0.595, 0.16]], [[0.08, 0.09], [1.08, 0.29]]]]
    )
    torch.testing.assert_close(correction(theta, p, age), expected)


def test_temporal_masks_and_gradients(roots):
    torch.manual_seed(19)
    model = TemporalNet(width=16, layers=1).eval()
    sources = discover(*roots)
    casts, refs = paired_casts(sources[2], read_instrument(sources[2]))
    short = make_example(casts, "meop", references=refs, fr1_path=sources[2].fr1)
    long = make_example(
        read_instrument(sources[0]), "argo", rng=np.random.default_rng(5), sparse_probability=0
    )
    x = collate([short, long])
    out = model(x)
    alone = model(collate([short]))
    torch.testing.assert_close(out["params"][0], alone["params"][0], atol=1e-6, rtol=1e-5)
    assert not x["profile_mask"][1, -1]
    assert not x["level_mask"][0, 0, -1]
    metrics = losses(out, x)
    assert torch.isfinite(metrics["total"])
    short_batch, long_batch = collate([short]), collate([long])
    separate = [losses(model(item), item) for item in (short_batch, long_batch)]
    for term, value in metrics.items():
        torch.testing.assert_close(value, (separate[0][term] + separate[1][term]) / 2)
    metrics["total"].backward()
    for encoder in (model.profile_encoder, model.instrument_encoder):
        grad = encoder.layers[0].self_attn.in_proj_weight.grad
        assert torch.isfinite(grad).all() and grad.norm() > 0
    x["features"][~x["level_mask"]] = 5000
    x["meta"][~x["profile_mask"]] = 5000
    x["truth"][~x["profile_mask"]] = 5000
    again = model(x)
    torch.testing.assert_close(again["params"], out["params"])
    torch.testing.assert_close(losses(again, x)["total"], metrics["total"])


def test_simulation_uses_elapsed_time_and_clean_targets():
    pressure = np.linspace(0, 1000, 10)
    ts = np.column_stack((6 - pressure / 200, 34 + pressure / 1000))
    casts = [Cast(Path("a.nc"), i, pressure, ts, day=d) for i, d in enumerate([20, 21, 30])]
    ex = make_example(casts, "argo", rng=np.random.default_rng(42), grid_size=10)
    assert [r["meta"][0] for r in ex.rows] == [0, 0.1, 1]
    for r in ex.rows:
        np.testing.assert_allclose(r["truth"], ts)
    # No drift, pressure shift, spikes or noise can enter the clean targets.
    assert not np.array_equal(ex.rows[0]["baseline"], ts)


def test_train_predict_cpu(roots, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "outlierdetect.climatology.load_climatology_reference",
        lambda *a, **k: pytest.fail("Unexpected climatology access"),
    )
    checkpoint, predictions = tmp_path / "model.pt", tmp_path / "predictions.jsonl"
    paths = ["--argo-root", str(roots[0]), "--meop-root", str(roots[1])]
    main(
        [
            "train",
            *paths,
            "--output",
            str(checkpoint),
            "--epochs",
            "1",
            "--width",
            "16",
            "--layers",
            "1",
            "--val-fraction",
            "0.5",
            "--grid-size",
            "12",
        ]
    )
    ckpt = torch.load(checkpoint, weights_only=True)
    report = tmp_path / "model.pt.reports" / "epoch_001"
    metrics = json.loads((report / "metrics.json").read_text())
    for name in (
        "losses",
        "calibration",
        "profiles_meop",
        "trajectory_argo",
        "pressure_validation",
    ):
        assert (report / f"{name}.png").stat().st_size > 1000
    for part in ("train", "validation"):
        scores = metrics[part]["scores"]
        assert scores["meop"]["calibration"] == {}
        assert set(scores["meop"]["qc"]) == {"density"}
        assert set(scores["argo"]["calibration"]) == set(PARAMETERS)
        assert (
            scores["overall"]["profiles"] == scores["argo"]["profiles"] + scores["meop"]["profiles"]
        )
        assert scores["meop"]["profiles"] == sum(
            scores[k]["profiles"] for k in ("hr1", "fr1") if k in scores
        )
    assert set(ckpt["training"]).isdisjoint(ckpt["validation"])
    assert np.isfinite(ckpt["history"][0]["validation"]["mae_drift_s"])
    main(["predict", *paths, "--checkpoint", str(checkpoint), "--output", str(predictions)])
    results = [json.loads(line) for line in predictions.read_text().splitlines()]
    assert [len(r["profiles"]) for r in results] == [2, 2, 3, 4]
    for result in results:
        if result["platform"] == "meop":
            assert all("lr0" in p["file"].lower() for p in result["profiles"])
        assert set(result["params"]) == set(PARAMETERS)
        assert all(v > 0 for v in result["std"].values())
        for row in result["profiles"]:
            assert len(row["reconstructed_ts"]) == 12
            assert len(row["point_bad_t_s_density"]) == len(row["pressure"])
            np.testing.assert_allclose(
                np.array(row["observed_ts"]) - row["bias_ts"], row["corrected_ts"], atol=5e-6
            )


def test_hr2_excluded_in_mixed_folder(tmp_path):
    argo = tmp_path / "D1900926_238.nc"
    lr0 = tmp_path / "tag_lr0_prof.nc"
    hr2 = tmp_path / "tag_HR2_prof.nc"
    for path in (argo, lr0, hr2):
        write_profiles(path, [1, 2])
    float_source, tag_source = discover(tmp_path, tmp_path)
    assert float_source.files == (argo,)
    assert tag_source.files == (lr0,)
    assert tag_source.fr1 is tag_source.hr1 is None
    with pytest.warns(UserWarning, match="no FR1"):
        with pytest.raises(ValueError, match="LR0"):
            discover(meop_root=tmp_path, paired=True)


def test_lr0_prediction_only_and_unmatched_dives(tmp_path):
    lr0 = tmp_path / "tag_lr0.nc"
    write_profiles(lr0, [1, 2, 3])
    write_profiles(tmp_path / "tag_lr1.nc", [1, 2, 3])
    assert discover(meop_root=tmp_path)[0].files == (lr0,)
    with pytest.warns(UserWarning, match="no FR1"):
        with pytest.raises(ValueError, match="LR0"):
            discover(meop_root=tmp_path, paired=True)
    write_profiles(tmp_path / "tag_hr1.nc", [2, 3, 4])
    source = discover(meop_root=lr0, paired=True)[0]
    with pytest.warns(UserWarning, match="1 LR0"):
        casts, refs = paired_casts(source, read_instrument(source))
    assert [c.cycle for c in casts] == [2, 3]
    assert [r.cycle for r in refs] == [2, 3]


def test_meop_targets_never_enter_inputs_or_synthetic_losses(roots, monkeypatch):
    monkeypatch.setattr(
        "outlierdetect.temporal.examples._degrade", lambda *a, **k: pytest.fail("Degraded MEOP")
    )
    source = discover(*roots, paired=True)[2]
    casts, refs = paired_casts(source, read_instrument(source))
    for ref in refs:
        ref.pressure = ref.pressure[5:-5]
        ref.ts = ref.ts[5:-5] + [1.0, 0.1]
    ex = make_example(
        casts, "meop", references=refs, fr1_path=source.fr1, rng=np.random.default_rng(42)
    )
    sample = collate([ex])
    model = TemporalNet(width=16, layers=1).eval()
    out = model(sample)
    raw = model(collate([make_example(casts, "meop")]))
    for key in out:
        torch.testing.assert_close(out[key], raw[key])
    assert not sample["native_mask"][0, 0, 0] and not sample["grid_mask"][0, 0, -1]
    original = losses(out, sample)
    assert original["bias"] == original["drift"] == original["profile"] == 0
    assert original["paired"] > 0
    sample["native_truth"][~sample["native_mask"]] = 5000
    sample["truth"][~sample["grid_mask"]] = -5000
    torch.testing.assert_close(losses(out, sample)["total"], original["total"])
    original["total"].backward()
    assert model.calibration[-1].weight.grad.norm() > 0


def test_known_diagnostics():
    params = np.array([[[0.0] * 6, [1.0] * 6, [1.0] * 6], [[2.0] * 6, [0.0] * 6, [0.1] * 6]])
    scores = calibration_scores(params)["offset_t"]
    assert scores["mae"] == scores["median_abs"] == 1.5
    assert scores["bias"] == -0.5
    assert scores["r2"] == -1.5
    assert scores["p90_abs"] == pytest.approx(1.9)
    assert scores["coverage95"] == 0.5
    p = np.linspace(0, 100, 6)
    ts = np.column_stack((6 - p / 100, 34 + p / 100))
    casts = [Cast(Path("a.nc"), i, p, ts, day=i) for i in [1, 2]]
    ex = make_example(casts, "argo", rng=np.random.default_rng(1))
    batch = collate([ex])
    batch["target"].zero_()
    batch["point_target"].zero_()
    batch["point_target"][0, 0, 0, 0] = 1
    batch["observed"] = batch["native_truth"] + 2
    batch["baseline"] = batch["truth"] + 2
    out = TemporalNet(width=16, layers=1).eval()(batch)
    out.update(
        corrected=batch["native_truth"] + 1,
        reconstruction=batch["truth"],
        point_logits=batch["point_target"] * 10 - 5,
    )
    stats = EpochMetrics()
    stats.update(batch, out, {})
    summary = stats.report()["overall"]
    assert summary["zero_bias_sequences"] == 1
    assert summary["rmse"]["spurious_correction"]["t"] == pytest.approx(1)
    assert summary["skill"]["corrected"]["s"] == pytest.approx(0.5)
    assert summary["skill"]["reconstruction"]["t"] == 1
    assert summary["qc"]["temperature"]["pr_auc"] == 1
    assert summary["qc"]["temperature"]["f1"] == 1
    assert summary["qc"]["temperature"]["false_positive_rate"] == 0
    assert summary["stability"]["corrected"]["stable_fraction"] == 1
