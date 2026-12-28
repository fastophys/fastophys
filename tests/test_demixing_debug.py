"""debug=True records why each demixing pass seeded, merged and deleted its signals, and leaves the results alone."""

import numpy as np
import pytest
import torch

import fastophys
from fastophys.demixing import DemixingDebug, check_compression, diagnose_location, explain_location, load_debug, load_signals
from fastophys.demixing.debug import FATES, compare_to_seeds
from test_pipelines import cells_movie, close_log


def test_signals_are_followed_through_a_merge_and_a_deletion():
    debug = DemixingDebug()
    a = torch.zeros(20, 5)
    a[torch.tensor([3, 7, 8, 12, 19]), torch.arange(5)] = 1.0
    debug.start_nmf(a.to_sparse_csr(), fov_width=5)
    debug.iteration = 4
    debug.record_merge([[1, 3]])  ## order is now 0, 2, 4, (1, 3)
    debug.iteration = 7
    debug.record_deletion(np.array([False, True, True, True]), np.full(4, FATES.index("deleted: empty footprint")))
    debug.iteration = 8
    debug.record_support_check(np.array([False, True, True]), np.array([0.1, 5.0, 5.0]), min_brightness=0.5)

    record = debug.passes[0]
    assert record["signal_location"].tolist() == [[0, 3], [1, 2], [1, 3], [2, 2], [3, 4]]
    assert [FATES[k] for k in record["signal_fate"]] == ["deleted: empty footprint", "merged", "deleted: min_brightness",
                                                               "merged", "kept"]
    assert record["signal_final_index"].tolist() == [-1, 1, -1, 1, 0]
    assert record["signal_iteration"].tolist() == [7, 4, 8, 4, -1]
    assert record["signal_brightness"][2] == pytest.approx(0.1)


def test_a_dropped_candidate_names_the_seed_it_repeats():
    traces = torch.rand(200, 3, generator=torch.Generator().manual_seed(0))
    traces[:, 2] = traces[:, 0] * 2
    values = compare_to_seeds(traces, np.array([[2, 2], [2, 8], [6, 2]]), np.array([True, True, False]), (10, 10))
    assert values["candidate_duplicate_of"].tolist() == [-1, -1, 0]
    assert values["candidate_remaining_norm"][2] == pytest.approx(0, abs=1e-5)
    assert values["candidate_duplicate_correlation"][2] == pytest.approx(1)


def test_a_pass_without_candidates_has_the_same_keys():
    values = compare_to_seeds(torch.empty(200, 0), np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=bool), (10, 10))
    assert all(len(value) == 0 for value in values.values()) and len(values) == 3


def test_each_way_to_lose_a_cell_is_told_apart():
    debug = DemixingDebug()
    image = np.zeros((60, 60))
    image[5, 5] = image[45, 45] = 0.7
    image[25, 25] = 0.3
    debug.record_seeding({"correlation_image": image, "correlation_image_no_detrender": image,
                          "correlation_image_no_noise_term": image * 2, "candidate_remaining_norm": np.array([np.nan, 0.1]),
                          "candidate_duplicate_of": np.array([-1, 0]), "candidate_duplicate_correlation": np.array([np.nan, 0.9])},
                         np.array([[5, 5], [45, 45]]), np.array([True, False]), mad_correlation_threshold=0.5,
                         residual_threshold=0.3, min_peak_distance=3)
    a = torch.zeros(3600, 4)
    a[torch.tensor([5 * 60 + 5, 5 * 60 + 25, 5 * 60 + 35, 25 * 60 + 5]), torch.arange(4)] = 1.0
    debug.start_nmf(a.to_sparse_csr(), fov_width=60, merge_threshold=0.8, merge_overlap_threshold=0.5)
    debug.iteration = 4
    debug.record_merge([[1, 2]], [(1, 2, 0.6, 0.95)])  ## order is now 0, 3, (1, 2)
    debug.record_support_check(np.array([True, False, True]), np.array([5.0, 0.1, 5.0]), min_brightness=0.5)
    debug.record_end(image)
    passes = {"unfiltered demixing pass 1": debug.passes[0]}
    found = {place: diagnose_location(passes, *place)[0] for place in ((5, 5), (45, 45), (25, 25), (5, 25), (25, 5))}
    assert [step["stage"] for step in found.values()] == ["kept", "initialization", "initialization", "merging", "deletion"]
    assert "redundant" in found[45, 45]["reason"] and "(5, 5)" in found[45, 45]["reason"]
    assert "below the cutoff" in found[25, 25]["reason"] and "without the noise term" in found[25, 25]["reason"]
    assert "overlap 0.60 and trace r 0.95" in found[5, 25]["reason"] and "(5, 35)" in found[5, 25]["reason"]
    assert "min_brightness" in found[25, 5]["reason"]
    assert found[5, 5]["residual"] == pytest.approx(0.7)


def test_a_kept_signal_that_moved_to_a_neighbour_is_reported():
    debug = DemixingDebug()
    generator = torch.Generator().manual_seed(0)
    a, c = torch.zeros(3600, 2), torch.rand(200, 2, generator=generator)
    a[5 * 60 + 5, 0] = a[40 * 60 + 40, 1] = 1.0
    debug.start_nmf(a.to_sparse_csr(), fov_width=60, c=c)
    moved, c_end = torch.zeros(3600, 2), torch.rand(200, 2, generator=generator)
    moved[5 * 60 + 13:5 * 60 + 16, 0] = torch.tensor([1.0, 0.8, 0.2])
    moved[40 * 60 + 40, 1] = 1.0
    c_end[:, 1] = c[:, 1]
    debug.record_end(np.zeros((60, 60)), moved.to_sparse_csr(), c_end)
    debug.start_nmf(moved.to_sparse_csr(), fov_width=60, c=c_end)
    debug.record_end(np.zeros((60, 60)), moved.to_sparse_csr(), c_end)
    covered, edge = (diagnose_location({"unfiltered demixing pass 2": debug.passes[1]}, 5, col, radius=0)[0]["reason"] for col in (14, 15))
    assert "signal 0 of the start, peak at (5, 13), covers it and is kept" in covered and "covers it" not in edge
    passes = {"unfiltered demixing pass 1": debug.passes[0]}
    first, second = (diagnose_location(passes, *place)[0]["reason"] for place in ((5, 5), (40, 40)))
    assert "peak at (5, 13), 8 px away, 1 to 3 px" in first
    assert "peak at (40, 40), 0 px away" in second and "trace r with its start 1.00" in second


def test_a_signal_dropped_between_the_filtered_and_unfiltered_passes_is_reported():
    debug = DemixingDebug()
    a = torch.zeros(3600, 3)
    a[torch.tensor([5 * 60 + 5, 20 * 60 + 20, 40 * 60 + 40]), torch.arange(3)] = 1.0
    debug.record_given(a.to_sparse(), np.array([0, 2]), fov_width=60)
    debug.start_nmf(a[:, [0, 2]].to_sparse_csr(), fov_width=60)
    debug.record_end(np.zeros((60, 60)))
    record = debug.passes[0]
    assert record["signal_previous_index"].tolist() == [0, 2] and record["given_dropped_index"].tolist() == [1]
    step = diagnose_location({"unfiltered demixing pass 1": record}, 20, 20)[0]
    assert step["stage"] == "initialization" and "signal(s) [1] of the pass before were dropped" in step["reason"]


def test_the_compression_check_finds_a_cell_that_was_removed_or_put_in_the_trend():
    rng = np.random.default_rng(0)
    traces = rng.random((900, 3))
    footprints = np.zeros((40 * 40, 3))
    for k, (row, col) in enumerate(((10, 10), (10, 30), (30, 10))):
        image = np.zeros((40, 40))
        image[row - 2:row + 3, col - 2:col + 3] = 1.0
        footprints[:, k] = image.ravel()
    movie = (100 + (footprints @ (20 * traces).T).T.reshape(900, 40, 40) + rng.normal(0, 1, (900, 40, 40))).astype(np.float32)
    # the first cell is compressed, the second goes into the trend and the third is dropped
    u, v = torch.tensor(footprints[:, :1]).float(), torch.tensor(20 * (traces - traces.mean(0)).T).float()
    compressed = fastophys.CompressionArray.from_tensors(
        (900, 40, 40), u.to_sparse_coo(), v[:1], torch.tensor(movie.mean(0)), torch.ones(40, 40),
        spatial_trend_basis=torch.tensor(footprints[:, 1:2]).float(), temporal_trend_basis=v[1:2])
    checked = check_compression(movie, compressed, frame_batch_size=250, footprints=footprints, traces=traces)
    np.testing.assert_allclose(checked["cell_kept"], [1, 0, 0], atol=0.02)
    np.testing.assert_allclose(checked["cell_in_trend"], [0, 1, 0], atol=0.02)
    image = checked["removed_correlation_image"]
    assert image[30, 10] > 0.9 and abs(image[10, 10]) < 0.1 and abs(image[10, 30]) < 0.1
    removed = movie - compressed[:].numpy()
    assert image[20, 20] == pytest.approx(np.mean([np.corrcoef(removed[:, 20, 20], removed[:, r, c])[0, 1]
                                                   for r, c in ((19, 20), (21, 20), (20, 19), (20, 21))]) , abs=1e-3)


def test_debug_run_matches_a_plain_run_and_its_record_matches_the_results(tmp_path):
    results = {}
    # one compression for both runs: training its denoiser differs a little from run to run
    pipeline = fastophys.OnePhotonCalciumPipeline(output_folder=str(tmp_path / "compression"), device="cpu",
                                                  motion_correct_config="skip")
    compressed = pipeline.run(cells_movie(), frame_rate=30, stop_after="compression") / "results.hdf5"
    close_log(pipeline)
    for debug in (False, True):
        pipeline = fastophys.OnePhotonCalciumPipeline(output_folder=str(tmp_path / str(debug)), device="cpu",
                                                      motion_correct_config="skip", compress_config="skip")
        pipeline.cell_radius = 3
        for config_pass in pipeline.demixing_passes():
            config_pass.NMFConfig.background_downsampling_factor = 8  ## the default leaves one pixel of a 64 px movie
            config_pass.NMFConfig.min_brightness = 0.05  ## the default deletes every cell of this movie in some runs
        torch.manual_seed(0)
        path = pipeline.run(cells_movie(), frame_rate=30, resume=compressed, debug=debug) / "results.hdf5"
        close_log(pipeline)
        results[debug] = fastophys.DemixingResults.from_hdf5(path)
    torch.testing.assert_close(results[True].temporal_demixed, results[False].temporal_demixed)
    torch.testing.assert_close(results[True].spatial_demixed.to_dense(), results[False].spatial_demixed.to_dense())

    passes = load_debug(path)
    assert "filtered demixing pass 1" in passes and "unfiltered demixing pass 1" in passes
    assert list(passes)[0] == "compression" and passes["compression"]["removed_correlation_image"].shape == (64, 64)
    before = None
    for name, record in passes.items():
        if "end_footprint_values" in record:
            start, traces_start = load_signals(record, "start")
            end, traces_end = load_signals(record, "end")
            given = record["signal_previous_index"] >= 0
            assert start.shape[1] == len(record["signal_fate"]) and given.any() == (before is not None)
            if before is not None:
                # what a pass starts from is what the pass before ended with, less the signals dropped at the hand-over
                previous = record["signal_previous_index"][given]
                dropped = record.get("given_dropped_index", np.empty(0, dtype=np.int64))
                assert sorted([*previous, *dropped]) == list(range(before[0].shape[1]))
                np.testing.assert_allclose(start[:, given].toarray(), before[0][:, previous].toarray(), rtol=1e-5)
                assert min(np.corrcoef(x, y)[0, 1] for x, y in zip(traces_start[:, given].T, before[1][:, previous].T)) > 0.99
            assert record["history_pixels"].shape == (len(record["signal_fate"]), len(record["history_iteration"]))
            assert ((record["history_pixels"][:, -1] == -1) == (record["signal_final_index"] < 0)).all()
            before = end, traces_end
    final_footprints = results[True].spatial_demixed.to_dense().numpy()
    np.testing.assert_allclose(before[0].toarray(), final_footprints, rtol=1e-5)
    last = [record for record in passes.values() if "end_background_term1" in record][-1]
    np.testing.assert_allclose(last["end_background_term2"], results[True].factorized_background_term2.numpy(), rtol=1e-5)
    for record in passes.values():
        if "correlation_image" in record:
            rows, cols = record["candidates"].T
            assert (record["correlation_image"][rows, cols] > record["mad_correlation_threshold"]).all()
            dropped = ~record["candidate_is_seeded"].astype(bool)
            assert (record["candidate_remaining_norm"][dropped] <= record["residual_threshold"] + 1e-3).all()
        if "signal_fate" in record:
            assert record["correlation_image_after"].shape == (64, 64)
            assert (record["merge_overlap"] > record["merge_overlap_threshold"]).all()
    ran_nmf = [record for name, record in passes.items() if name.startswith("unfiltered") and "signal_fate" in record]
    final = ran_nmf[-1]["signal_final_index"]
    assert set(final[final >= 0]) == set(range(results[True].spatial_demixed.shape[1]))

    row, col = passes["filtered demixing pass 1"]["candidates"][0]
    first = explain_location(passes, row=row, col=col)[0]
    assert first["candidates"] >= 1 and first["correlation_image"] > first["mad_correlation_threshold"]


def test_load_debug_names_the_flag_when_the_run_had_none(tmp_path):
    path = tmp_path / "results.hdf5"
    fastophys.utils._serialization.save_dict({"x": np.zeros(3)}, filename=path, group="Other")
    with pytest.raises(KeyError, match="debug=True"):
        load_debug(path)
