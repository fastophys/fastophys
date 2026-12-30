"""The photobleaching detrender removes a decay and keeps long responses, and the 1p pipeline uses it only when asked."""

import json

import h5py
import pytest
import torch

import fastophys
from fastophys.compression.preprocessing import PhotobleachingDetrend
from test_pipelines import cells_movie, close_log

FRAME_RATE = 10


def bleaching_traces(num_seconds: int = 900) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Baselines that decay with 150 s and 600 s, a 200 s long response, and noise, each (frames, 3)."""
    seconds = torch.arange(num_seconds * FRAME_RATE) / FRAME_RATE
    decay = 40 * torch.exp(-seconds / 150) + 60 * torch.exp(-seconds / 600)
    baseline = 100 + decay[:, None] * torch.tensor([1.0, 0.5, 0.0])
    response = 20.0 * ((seconds > 400) & (seconds < 600))[:, None].expand(-1, 3)
    noise = torch.randn(baseline.shape, generator=torch.Generator().manual_seed(0))
    return baseline, response, noise


def test_a_decay_is_removed_and_a_long_response_is_kept():
    baseline, response, noise = bleaching_traces()
    detrender = PhotobleachingDetrend(num_frames=len(baseline), frame_rate=FRAME_RATE)
    detrended, coeffs = detrender(baseline + response + noise)
    assert (detrended - response - noise).abs().max() < 2
    assert detrender.spline_rank == len(coeffs) == 5 and (coeffs[1:] >= 0).all()
    fitted = detrender.reconstruct_baseline(coeffs)
    torch.testing.assert_close(detrended + fitted, baseline + response + noise)
    assert (torch.diff(fitted, dim=0) <= 1e-4).all()


def test_the_pixel_batch_size_does_not_change_the_fit():
    baseline, response, noise = bleaching_traces()
    data = baseline + response + noise
    whole = PhotobleachingDetrend(num_frames=len(data), frame_rate=FRAME_RATE)(data)
    batched = PhotobleachingDetrend(num_frames=len(data), frame_rate=FRAME_RATE, pixel_batch_size=2)(data)
    for a, b in zip(whole, batched):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-3)


def test_a_recording_too_short_for_the_fit_is_refused():
    with pytest.raises(ValueError, match="need at least 6"):
        PhotobleachingDetrend(num_frames=50, frame_rate=FRAME_RATE)


@pytest.mark.parametrize("given, rank", [({}, 9), ({"compression_detrender": "photobleaching"}, 5)])
def test_the_pipeline_compresses_with_the_spline_unless_told(given, rank, tmp_path):
    pipeline = fastophys.OnePhotonCalciumPipeline(output_folder=tmp_path, device="cpu", motion_correct_config="skip")
    folder = pipeline.run(cells_movie(), frame_rate=30, stop_after="compression", **given)
    close_log(pipeline)
    name = given.get("compression_detrender", "spline")
    assert json.loads((folder / "config.json").read_text())["configs"]["compression_detrender"] == name
    with h5py.File(folder / "results.hdf5") as file:
        assert file["CompressionArray/temporal_trend_basis"].shape == (rank, 1500)

    # a run that reuses the compression records the detrender it was made with, whatever it is given
    pipeline = fastophys.OnePhotonCalciumPipeline(output_folder=tmp_path, device="cpu", motion_correct_config="skip",
                                                  compress_config="skip", filtered_demixing_config="skip")
    resumed = pipeline.run(None, resume=folder / "results.hdf5", compression_detrender="spline")
    close_log(pipeline)
    assert json.loads((resumed / "config.json").read_text())["configs"]["compression_detrender"] == name


def test_the_pipeline_refuses_another_detrender(tmp_path):
    pipeline = fastophys.OnePhotonCalciumPipeline(output_folder=tmp_path, device="cpu", motion_correct_config="skip")
    with pytest.raises(ValueError, match="compression_detrender"):
        pipeline.run(cells_movie(), frame_rate=30, compression_detrender="linear")
