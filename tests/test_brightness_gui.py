"""The min brightness picker on a small results file: the brightness it reads and the split at a value."""

import json

import h5py
import numpy as np
import pytest
import torch

from fastophys import cli, launcher
from fastophys.utils._serialization import save_dict
from fastophys.visualization import brightness_gui

HEIGHT, WIDTH, FRAMES = 12, 20, 50


@pytest.fixture
def filepath_results(tmp_path) -> str:
    """Three 3 x 3 signals, the last two overlapping, in a run that used min brightness 0.5."""
    rng = np.random.default_rng(0)
    footprints = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    for k, (row, col) in enumerate([(2, 3), (6, 12), (7, 13)]):
        footprints[row : row + 3, col : col + 3, k] = rng.uniform(0.2, 1.0, (3, 3))
    traces = rng.normal(size=(FRAMES, 3)).astype(np.float32) * np.array([0.5, 2.0, -8.0], dtype=np.float32)
    results = {
        "shape": np.array([FRAMES, HEIGHT, WIDTH]),
        "spatial_demixed": torch.from_numpy(footprints.reshape(-1, 3)).to_sparse_coo(),
        "temporal_demixed": torch.from_numpy(traces),
        "mean_image": torch.rand(HEIGHT, WIDTH),
    }
    filepath = tmp_path / "results.hdf5"
    save_dict(results, filename=str(filepath), group="DemixingResults")
    with h5py.File(filepath, "r+") as file:
        file.attrs["nmf_config"] = json.dumps({"min_brightness": 0.5})
    return str(filepath)


def test_brightness_is_footprint_peak_times_trace_peak(filepath_results):
    data = brightness_gui.read_brightness(filepath=filepath_results)
    with h5py.File(filepath_results) as file:
        group = file["DemixingResults"]
        signals, values = group["spatial_demixed/indices"][1], group["spatial_demixed/values"][()]
        peaks_trace = np.abs(group["temporal_demixed"][()]).max(axis=0)
    expected = [values[signals == k].max() * peaks_trace[k] for k in range(3)]
    np.testing.assert_allclose(data.brightness, expected, rtol=1e-5)
    assert data.min_brightness_run == 0.5 and list(data.images) == ["mean_image"]


def test_value_splits_the_signals(filepath_results):
    data = brightness_gui.read_brightness(filepath=filepath_results)
    editor = brightness_gui.BrightnessGui(data=data)
    assert editor.value == 0.5
    editor.value = float(np.median(data.brightness))
    assert editor.kept.tolist() == (data.brightness >= editor.value).tolist() and editor.kept.sum() == 2
    assert editor.signals_at(row=8, col=14).tolist() == sorted([1, 2], key=lambda k: -data.brightness[k])
    assert editor.signals_at(row=0, col=0).size == 0

    rgb = brightness_gui.compose_rgb(
        data=data, image=np.zeros((HEIGHT, WIDTH)), kept=editor.kept, opacity=1.0
    ).astype(int)
    deleted = int(np.flatnonzero(~editor.kept)[0])
    pixels = data.pixels[data.signals == deleted]
    red, _, blue = rgb.reshape(-1, 3)[pixels].T
    assert (red > blue).all() and (rgb[0, 0] == 0).all()


def test_view_prints_the_value(filepath_results, monkeypatch, capsys):
    monkeypatch.setattr(launcher, "run_editor", lambda editor, title: setattr(editor, "value", 1.25))
    for flag in ("--brightness-gui", "--br"):
        cli.main(["view", filepath_results, flag])
        assert "--min-brightness 1.25" in capsys.readouterr().out


def test_view_refuses_other_viewers_options(filepath_results):
    with pytest.raises(SystemExit):
        cli.main(["view", filepath_results, "--br", "--classify"])
    with pytest.raises(SystemExit):
        cli.main(["view", filepath_results, filepath_results, "--br", "--raw", "movie.tif"])
