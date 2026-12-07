"""Tests of the model code on small synthetic drives: pytest tests/"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "model"))

import metrics  # noqa: E402
import test as test_script  # noqa: E402
import train as train_script  # noqa: E402
from baselines import Persistence  # noqa: E402
from dataset import Scaler, WindowDataset, group_parallel_drives, load_drives, read_drive, split_validation  # noqa: E402
from engine import load_checkpoint, masked_bce, pick_device  # noqa: E402
from models import build_model  # noqa: E402
from schema import FEATURE_SETS, LABELS, RADIO_FEATURES  # noqa: E402


def write_drive(path: Path, seconds=200, start="2024-01-01T00:00:00Z", skip=(), seed=0) -> Path:
    """A drive whose labels depend on RSRP, so that a model can learn them."""
    rng = np.random.default_rng(seed)
    rsrp = -90 + np.cumsum(rng.normal(0, 1, seconds)).clip(-30, 30)
    time = pd.date_range(start, periods=seconds, freq="s").strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = pd.DataFrame({"timestamp": time, "rat": "4G", "RSRP": rsrp, "RSRQ": -10.0, "SINR": rsrp / 10 + 15,
                         "RSSI": rsrp + 25, "dl_tput": 20.0, "ul_tput": np.nan})
    for i, label in enumerate(LABELS):
        rows[label] = (rsrp > -95 + i).astype(int)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.drop(index=list(skip)).to_csv(path, index=False)
    return path


def windows(drives, window=5, warmup=10, **kwargs):
    return WindowDataset(drives, Scaler.fit(drives), RADIO_FEATURES, window, warmup, **kwargs)


@pytest.mark.parametrize("name", ["cnn", "gru"])
@pytest.mark.parametrize("window", [1, 5, 20, 60])
def test_output_shape_and_gradients(name, window):
    model = build_model(name, in_channels=8)
    logits = model(torch.randn(4, window, 8))
    assert logits.shape == (4, 9)
    logits.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_unknown_labels_are_ignored():
    logits = torch.tensor([[2.0, 5.0]], requires_grad=True)
    loss = masked_bce(logits, torch.tensor([[1.0, float("nan")]]))
    loss.backward()
    assert loss.item() == pytest.approx(np.log1p(np.exp(-2)), rel=1e-5)
    assert logits.grad[0, 1] == 0


def test_gap_becomes_unobserved_seconds(tmp_path):
    drive = read_drive(write_drive(tmp_path / "a.csv", 50, skip=range(20, 25)), "irish", RADIO_FEATURES)
    assert len(drive.labels) == 50
    data = windows([drive])
    x, _ = data[list(data.ends).index(27)]  # covers seconds 23-27; 23 and 24 were never logged
    assert x[:, 4].tolist() == [0, 0, 1, 1, 1]
    assert (x[:2] == 0).all()
    assert not set(range(20, 25)) & set(data.ends.tolist())


def test_window_is_paired_with_its_last_second(tmp_path):
    drive = read_drive(write_drive(tmp_path / "a.csv", 50), "irish", RADIO_FEATURES)
    data = windows([drive])
    x, y = data[0]
    scaled = (drive.features[5:10, 0] - data_mean(drive)) / drive.features[:, 0].std()
    np.testing.assert_allclose(x[:, 0], scaled, atol=1e-4)
    np.testing.assert_array_equal(y, drive.labels[9])


def data_mean(drive):
    return drive.features[:, 0].mean()


def test_windows_never_cross_drives(tmp_path):
    drives = [read_drive(write_drive(tmp_path / f"{i}.csv", 30, seed=i), "irish", RADIO_FEATURES) for i in range(2)]
    ends = windows(drives).ends.tolist()
    assert ends == list(range(9, 30)) + list(range(39, 60))


def test_samples_do_not_depend_on_window_length(tmp_path):
    drive = read_drive(write_drive(tmp_path / "a.csv", 80, skip=range(30, 40)), "irish", RADIO_FEATURES)
    assert torch.equal(windows([drive], 5, 30).ends, windows([drive], 30, 30).ends)


def test_rssi_masking_hides_only_rssi(tmp_path):
    drive = read_drive(write_drive(tmp_path / "a.csv"), "irish", RADIO_FEATURES)
    clean, _ = windows([drive])[0]
    masked, _ = windows([drive], rssi_mask_prob=1.0)[0]
    assert (masked[:, [3, 7]] == 0).all()
    keep = [0, 1, 2, 4, 5, 6]
    assert torch.equal(clean[:, keep], masked[:, keep])
    again, _ = windows([drive])[0]
    assert torch.equal(clean, again)


def test_out_of_range_rsrp_is_missing(tmp_path):
    path = write_drive(tmp_path / "a.csv", 30)
    rows = pd.read_csv(path)
    rows.loc[3, "RSRP"] = -200.0
    rows.to_csv(path, index=False)
    assert np.isnan(read_drive(path, "irish", RADIO_FEATURES).features[3, 0])


def test_parallel_drives_stay_together(tmp_path):
    drives = []
    for block in range(6):
        for car in range(3):
            path = write_drive(tmp_path / f"{block}_{car}.csv", 60, f"2024-01-0{block + 1}T00:00:0{car}Z")
            drives.append(read_drive(path, "berlin", RADIO_FEATURES))
    assert len(group_parallel_drives(drives)) == 6
    train, val = split_validation(drives, 0.34, seed=1)
    assert train and val
    assert not {d.name[0] for d in train} & {d.name[0] for d in val}


def test_flat_layout_gets_a_fixed_test_split(tmp_path):
    for dataset in ("salzburg", "irish"):
        for i in range(10):
            write_drive(tmp_path / dataset / f"{i:04d}_d.csv", 100, f"2024-01-{i + 1:02d}T00:00:00Z", seed=i)
    train = load_drives(tmp_path, "train", RADIO_FEATURES)
    test = load_drives(tmp_path, "test", RADIO_FEATURES)
    names = lambda drives: {(d.dataset, d.name) for d in drives}  # noqa: E731
    assert len(train) + len(test) == 20 and not names(train) & names(test)
    assert {d.dataset for d in test} == {"salzburg", "irish"}
    # A dataset's test drives do not depend on which other datasets are loaded.
    alone = load_drives(tmp_path, "test", RADIO_FEATURES, ["irish"])
    assert names(alone) == {n for n in names(test) if n[0] == "irish"}
    # Irish call and pilot labels are not about the link, so they are unknown.
    irish = next(d for d in train if d.dataset == "irish")
    assert np.isnan(irish.labels[:, 3:]).all() and not np.isnan(irish.labels[:, :3]).any()


def test_bad_labelled_folders_are_rejected(tmp_path):
    write_drive(tmp_path / "labelled" / "madrid" / "0000_a.csv")
    with pytest.raises(ValueError, match="unknown dataset folders"):
        load_drives(tmp_path / "labelled", "train", RADIO_FEATURES)

    path = write_drive(tmp_path / "other" / "a.csv")
    rows = pd.read_csv(path)
    rows.assign(**{LABELS[0]: 2}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="0, 1 or empty"):
        read_drive(path, "irish", RADIO_FEATURES)
    rows.drop(columns=LABELS[0]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        read_drive(path, "irish", RADIO_FEATURES)


def test_metrics_match_hand_computed_values():
    y, p = np.array([1.0, 0.0, 1.0, 0.0]), np.array([0.9, 0.8, 0.4, 0.1])
    result = metrics.binary_metrics(y, p)
    assert result["precision"] == 0.5
    assert result["accuracy"] == 0.5
    assert result["auroc"] == 0.75
    assert result["brier"] == pytest.approx((0.01 + 0.64 + 0.36 + 0.01) / 4)
    assert result["brier_skill"] == pytest.approx(1 - 0.255 / 0.25)
    assert result["ece"] == pytest.approx((0.1 + 0.8 + 0.6 + 0.1) / 4)


def labelled_root(tmp_path, names=("berlin",), drives=10, seconds=300) -> Path:
    root = tmp_path / "labelled"
    for d, name in enumerate(names):
        for i in range(drives):
            start = f"2024-01-{i + 1:02d}T00:00:00Z"
            path = write_drive(root / name / f"{i:04d}_a.csv", seconds, start, seed=100 * d + i)
            rows = pd.read_csv(path)
            rows.loc[:20, LABELS[0]] = np.nan
            rows.to_csv(path, index=False)
    return root


def train_args(root, run_dir, name, *extra):
    return train_script.parse_args([
        "-m", name, "-i", str(root), "-o", str(run_dir), "--datasets", "berlin", "--epochs", "25", "--batch-size", "64",
        "--window", "10", "--warmup", "30", "--lr", "0.005", "--device", "cpu", "--input-noise", "0", *extra,
    ])


@pytest.mark.parametrize("name", ["cnn", "gru"])
@pytest.mark.parametrize("features", ["radio", "radio+dl", "dl"])
def test_train_then_test(tmp_path, name, features):
    root = labelled_root(tmp_path)
    run_dir = tmp_path / "run"
    train_script.train(train_args(root, run_dir, name, "--features", features, "--track-test"))
    table = test_script.test(run_dir, root, "cpu", 256, 0.5)
    if "RSRP" in FEATURE_SETS[features]:  # the synthetic labels follow RSRP; throughput is constant
        assert table.loc[("all", "macro"), "auroc"] > 0.85
    assert {"test_metrics.csv", "test_predictions.npz", "test_reliability.png"} <= {f.name for f in run_dir.iterdir()}
    assert {"test_loss", "train_eval_loss"} <= set(pd.read_csv(run_dir / "history.csv").columns)

    first, _ = load_checkpoint(run_dir / "best.pt", pick_device("cpu"))
    second, _ = load_checkpoint(run_dir / "best.pt", pick_device("cpu"))
    x = torch.randn(2, 10, 2 * len(FEATURE_SETS[features]))
    assert torch.equal(first.eval()(x), second.eval()(x))
# ------------------------------------------------ options, baselines and experiments


@pytest.mark.parametrize("name,kwargs", [
    ("cnn", {"pool": "avgmax"}),
    ("gru", {"pool": "mean", "num_layers": 1}),
    ("logreg", {"window": 20}),
])
def test_architecture_options(name, kwargs):
    assert build_model(name, in_channels=8, **kwargs)(torch.randn(3, 20, 8)).shape == (3, 9)


@pytest.mark.parametrize("name", ["cnn", "gru"])
def test_nested_outputs_never_rise_with_resolution(name):
    model = build_model(name, in_channels=8, nested=True).eval()
    probs = torch.sigmoid(model(torch.randn(64, 20, 8) * 5)).view(64, 3, 3)
    assert (probs[:, :, 1:] <= probs[:, :, :-1] + 1e-6).all()


def test_tuned_settings_are_the_defaults_but_flags_win():
    assert train_script.parse_args(["-m", "gru"]).dropout == 0.5
    assert train_script.parse_args(["-m", "cnn"]).lr == 3e-4
    assert train_script.parse_args(["-m", "cnn", "--lr", "0.01"]).lr == 0.01
    assert train_script.parse_args(["-m", "cnn", "--seed", "7"]).split_seed == 1000


def test_brier_skill_is_zero_for_the_base_rate():
    labels = np.tile(np.array([[1.0], [0.0], [0.0], [0.0]]), (1, 9))
    table = metrics.evaluate(labels, np.full((4, 9), 0.25))
    assert table["brier_skill"].to_numpy() == pytest.approx(0)
    single = metrics.evaluate(np.zeros((4, 9)), np.full((4, 9), 0.1))
    assert np.isnan(single.loc["macro", "brier_skill"])


def test_persistence_uses_the_label_of_the_last_seconds(tmp_path):
    drive = read_drive(write_drive(tmp_path / "a.csv", 300), "berlin", RADIO_FEATURES)
    data = windows([drive], warmup=30)
    model = Persistence(after_s=20)
    model.fit(data, data)
    probs, past = model.predict(data), data.past_labels(20)
    assert np.array_equal(past, drive.labels[data.ends.numpy() - 20])
    for i in range(9):
        for value in (0, 1):
            assert np.allclose(probs[past[:, i] == value, i], model.table[i][value])


def test_fine_tuning_starts_from_the_pretrained_weights(tmp_path):
    root = labelled_root(tmp_path, seconds=200)
    first = train_script.train(train_args(root, tmp_path / "pre", "gru", "--epochs", "2"))
    args = train_args(root, tmp_path / "fine", "gru", "--epochs", "1", "--init", str(first), "--hidden-size", "8")
    train_script.train(args)
    pre, fine = (json.loads((tmp_path / run / "config.json").read_text()) for run in ("pre", "fine"))
    assert fine["model_kwargs"] == pre["model_kwargs"] and fine["scaler"] == pre["scaler"]


def test_experiment_jobs_refer_to_their_own_seed(tmp_path, capsys):
    import experiments

    args = argparse.Namespace(output=tmp_path, seeds=[1, 2], trials=2, dry_run=True)
    experiments.Runner(args).experiment("datasets")
    commands = capsys.readouterr().out.splitlines()
    fine_tune = [line for line in commands if "gru_all_then_main_s2" in line]
    assert len(commands) == 2 * 2 * 5 and str(tmp_path / "runs" / "gru_all_s2") in fine_tune[0]


def test_xgboost_survives_saving(tmp_path):
    """In a subprocess, because macOS may need another OpenMP library (see baselines.ensure_openmp)."""
    import subprocess

    root = labelled_root(tmp_path)
    src = Path(train_script.__file__).parent
    for command in (
        ["train.py", "-m", "xgb", "-i", str(root), "-o", str(tmp_path / "xgb"), "--rounds", "20", "--warmup", "30",
         "--window", "10", "--datasets", "berlin"],
        ["test.py", str(tmp_path / "xgb"), "-i", str(root)],
    ):
        done = subprocess.run([sys.executable, src / command[0], *command[1:]], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
    table = pd.read_csv(tmp_path / "xgb" / "test_metrics.csv")
    assert table["auroc"].max() > 0.8
