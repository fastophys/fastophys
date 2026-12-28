"""Records why each demixing pass seeded, merged and deleted the signals it did, for finding out why a cell is missing."""
import logging
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse
import torch

from fastophys.compression import CompressionArray
from fastophys.utils._serialization import load_dict, save_dict

logger = logging.getLogger(__name__)

GROUP = "DemixingDebug"
FATES = ("kept", "merged", "deleted: min_brightness", "deleted: deletion_threshold", "deleted: empty footprint",
         "deleted: zero trace")


class DemixingDebug:
    """
    The record of a demixer's passes, one dict per pass in ``passes``. SignalDemixer fills it when ``debug`` is True.
    The pipeline adds the record of the compression, see check_compression.

    Keys of a pass that seeded signals:
        correlation_image: (height, width), the image the seeds were taken from
        correlation_image_no_detrender: the same image computed without the detrender
        correlation_image_no_noise_term: the same image computed with the noise term at 0
        candidates: (n, 2) rows and columns of the local maxima above mad_correlation_threshold
        candidate_is_seeded: (n,), False where successive projection dropped the candidate as redundant
        candidate_remaining_norm: (n,), the share of the candidate's trace that the seeds of its patch do not explain;
            a candidate at or below residual_threshold is dropped. nan for the seeds
        candidate_duplicate_of: (n,), the candidate index of the seed in its patch it correlates with most, -1 for the seeds
        candidate_duplicate_correlation: (n,), that correlation, nan for the seeds
        mad_correlation_threshold, residual_threshold, min_peak_distance

    Keys of a pass that ran NMF, one entry per signal it started from:
        signal_location: (k, 2) row and column of the footprint's largest pixel at the start of the pass
        signal_fate: index into FATES
        signal_iteration: the iteration that merged (for the last time) or deleted it, -1 when kept
        signal_brightness: its brightness when the support check deleted it, nan otherwise
        signal_final_index: its index in the pass's results, or that of the signal it merged into; -1 when deleted
        merge_signals: (m, 2) pairs of signals that passed both merge thresholds. A signal that is itself a merger is
            given by the first of the signals in it
        merge_iteration, merge_overlap, merge_correlation: (m,) the iteration, the smaller overlap fraction of the pair's
            correlation images above merge_threshold, and the correlation of their traces
        merge_threshold, merge_overlap_threshold, min_brightness (nan when there is none)
        correlation_image_after: (height, width), the seeding image recomputed from what the pass left in the residual
        given_dropped_index, given_dropped_location: signals of the pass before that never started this one, because
            their trace fitted to this pass's movie was zero: (d,) indices in its results and (d, 2) peak pixels
        signal_previous_index: its index in the results of the pass before (the last filtered pass, for the first
            unfiltered one), -1 when this pass seeded it
        start_footprints, start_traces: what the pass started from; read them with load_signals
        end_footprints, end_traces: the results of the pass, in the order of signal_final_index
        end_background_term1, end_background_term2: (rank, r) and (r, frames), the fluctuating background the pass ended
            with; spatial_compressed @ term1 @ term2 is its movie, in the units of the compressed data
        history_iteration: (u,), the iterations with a support update
        history_pixels, history_brightness: (k, u), the support size and brightness of each signal after that update,
            those of the merger for a merged signal, -1 and nan once it is deleted
    """

    def __init__(self):
        self.passes: list[dict] = []
        # the NMF iteration in progress, counted from 1; the demixer keeps it up to date
        self.iteration = 0
        self._pending: dict = {}

    def record_seeding(self, images: dict[str, np.ndarray], candidates: np.ndarray, is_seeded: np.ndarray,
                       **settings: float):
        """Hold a pass's seeding until its NMF starts."""
        self._pending = {**images, "candidates": candidates, "candidate_is_seeded": is_seeded, **settings}
        logger.info(f"seeding: {len(candidates)} candidates above {settings['mad_correlation_threshold']}, "
                    f"{int(is_seeded.sum())} seeded, {int((~is_seeded).sum())} dropped as redundant")

    def record_given(self, a: torch.Tensor, kept: np.ndarray, fov_width: int):
        """Hold the signals a pass was given as the columns of the sparse footprints a, of which it starts from kept."""
        dropped = np.setdiff1d(np.arange(a.shape[1]), kept)
        self._pending = {"given_kept_index": kept, "given_dropped_index": dropped,
                         "given_dropped_location": _find_peaks(a, fov_width)[dropped]}
        logger.info(f"given {a.shape[1]} signals, {dropped.size} dropped because their fitted trace is zero")

    def start_nmf(self, a: torch.Tensor, fov_width: int, c: torch.Tensor | None = None, **settings: float):
        """Open the pass's record, with the signals in the columns of the sparse csr footprints a and the traces c."""
        num_signals = a.shape[1]
        num_seeded = int(self._pending["candidate_is_seeded"].sum()) if "candidate_is_seeded" in self._pending else 0
        previous = self._pending.pop("given_kept_index", np.arange(num_signals)).copy()
        previous[num_signals - num_seeded:] = -1  # the seeds come after the signals of the pass before
        location = _find_peaks(a, fov_width)
        self.passes.append({**self._pending,
                            "signal_location": location,
                            "signal_fate": np.zeros(num_signals, dtype=np.int64),
                            "signal_iteration": np.full(num_signals, -1),
                            "signal_brightness": np.full(num_signals, np.nan),
                            "signal_final_index": np.arange(num_signals),
                            "merge_signals": np.empty((0, 2), dtype=np.int64),
                            "merge_iteration": np.empty(0, dtype=np.int64),
                            "merge_overlap": np.empty(0),
                            "merge_correlation": np.empty(0),
                            "min_brightness": float("nan"),
                            "signal_previous_index": previous,
                            "history_iteration": np.empty(0, dtype=np.int64),
                            "history_pixels": np.empty((num_signals, 0), dtype=np.int64),
                            "history_brightness": np.empty((num_signals, 0)),
                            **_pack_signals("start", a, c),
                            **settings})
        self._pending = {}
        self.iteration = 0

    def record_merge(self, groups: list[list[int]], pairs: list[tuple[int, int, float, float]] = ()):
        """
        Follow merge_signal_groups: the signals in no group keep their order and each group comes after them.
        pairs holds (index, index, overlap fraction, trace correlation) of the pairs that made the groups.
        """
        if len(groups) == 0:
            return
        current = self.passes[-1]
        index = current["signal_final_index"]
        if len(pairs) > 0:
            first = np.array([[np.flatnonzero(index == k)[0] for k in pair[:2]] for pair in pairs])
            values = {"merge_signals": first, "merge_iteration": np.full(len(pairs), self.iteration),
                      "merge_overlap": np.array([pair[2] for pair in pairs]),
                      "merge_correlation": np.array([pair[3] for pair in pairs])}
            for key, value in values.items():
                current[key] = np.concatenate([current[key], value])
        members = np.concatenate([np.asarray(group) for group in groups])
        kept = np.setdiff1d(np.arange(index.max() + 1), members)
        new_index = np.empty(index.max() + 1, dtype=np.int64)
        new_index[kept] = np.arange(kept.size)
        for i, group in enumerate(groups):
            new_index[np.asarray(group)] = kept.size + i
        is_merged = np.isin(index, members)
        current["signal_fate"][is_merged] = FATES.index("merged")
        current["signal_iteration"][is_merged] = self.iteration
        current["signal_final_index"] = np.where(index >= 0, new_index[index], -1)

    def record_support_check(self, is_kept: np.ndarray, brightness: np.ndarray, min_brightness: float | None):
        """Mark the signals the support check deleted, with their brightness and the criterion they failed."""
        self.passes[-1]["min_brightness"] = float("nan") if min_brightness is None else float(min_brightness)
        is_dim = np.zeros(brightness.size, dtype=bool) if min_brightness is None else brightness < min_brightness
        self.record_deletion(is_kept, np.where(is_dim, FATES.index("deleted: min_brightness"),
                                               FATES.index("deleted: deletion_threshold")), brightness)

    def record_deletion(self, is_kept: np.ndarray, fates: np.ndarray, brightness: np.ndarray | None = None):
        """Mark the signals where is_kept is False with their fates. Every array has one entry per current signal."""
        current = self.passes[-1]
        index = current["signal_final_index"]
        if index.max() + 1 != is_kept.size:
            raise RuntimeError(f"the debug record follows {index.max() + 1} signals but the demixer holds {is_kept.size}")
        new_index = np.where(is_kept, np.cumsum(is_kept) - 1, -1)
        is_deleted = (index >= 0) & (new_index[index] < 0)
        current["signal_fate"][is_deleted] = fates[index[is_deleted]]
        current["signal_iteration"][is_deleted] = self.iteration
        if brightness is not None:
            current["signal_brightness"][is_deleted] = brightness[index[is_deleted]]
        current["signal_final_index"] = np.where(index >= 0, new_index[index], -1)

    def record_support(self, a: torch.Tensor, brightness: np.ndarray):
        """Add the support size and brightness of every current signal after a support update."""
        current = self.passes[-1]
        pixels = torch.bincount(a.to_sparse_coo().coalesce().indices()[1], minlength=a.shape[1]).cpu().numpy()
        index = current["signal_final_index"]
        for key, value, missing in (("history_pixels", pixels, -1), ("history_brightness", brightness, np.nan)):
            column = np.where(index >= 0, value[index], missing)
            current[key] = np.concatenate([current[key], column[:, None]], axis=1)
        current["history_iteration"] = np.append(current["history_iteration"], self.iteration)

    def record_end(self, correlation_image: np.ndarray, a: torch.Tensor | None = None, c: torch.Tensor | None = None,
                   background: tuple[torch.Tensor, torch.Tensor] | None = None):
        """Close the pass's record with the correlation image of its residual, its signals and its background."""
        self.passes[-1]["correlation_image_after"] = correlation_image
        if a is not None:
            self.passes[-1] |= _pack_signals("end", a, c)
        if background is not None:
            for i, term in enumerate(background):
                self.passes[-1][f"end_background_term{i + 1}"] = term.detach().cpu().numpy().astype(np.float32)

    def export(self, path: str | Path, name: str):
        """
        Write the passes to path as the groups "DemixingDebug/<name> pass <n>". A last seeding that found no
        candidate, and so ran no NMF, is written too.
        """
        for i, record in enumerate(self.passes + [self._pending] * bool(self._pending)):
            save_dict(record, filename=path, group=f"{GROUP}/{name} pass {i + 1}", exists_ok=True)


def _find_peaks(a: torch.Tensor, fov_width: int) -> np.ndarray:
    """The (signals, 2) row and column of the largest pixel of each sparse footprint, -1 for an empty one."""
    a = a.to_sparse_coo().coalesce().cpu()
    (pixels, signals), values = a.indices().numpy(), a.values().numpy()
    location = np.full((a.shape[1], 2), -1)
    order = np.argsort(values, kind="stable")  # the last write per signal is its largest pixel
    location[signals[order]] = np.stack(np.divmod(pixels[order], fov_width), axis=1)
    return location


def _pack_signals(stage: str, a: torch.Tensor, c: torch.Tensor | None) -> dict[str, np.ndarray]:
    """The nonzeros of the sparse footprints a, and the traces c when given, as arrays of a pass's record."""
    a = a.to_sparse_coo().coalesce().cpu()
    packed = {f"{stage}_footprint_indices": a.indices().numpy().astype(np.int32),
              f"{stage}_footprint_values": a.values().numpy().astype(np.float32),
              f"{stage}_footprint_shape": np.array(a.shape)}
    if c is not None:
        packed[f"{stage}_traces"] = c.detach().cpu().numpy().astype(np.float32)
    return packed


def load_signals(record: dict, stage: str) -> tuple[scipy.sparse.csc_matrix, np.ndarray]:
    """
    The footprints (pixels, signals) and traces (frames, signals) of one pass of load_debug, at its "start" or "end".
    Pixels count along rows. The start is in the order of signal_location, the end in that of signal_final_index.
    """
    pixels, signals = record[f"{stage}_footprint_indices"]
    shape = tuple(int(n) for n in record[f"{stage}_footprint_shape"])
    footprints = scipy.sparse.csc_matrix((record[f"{stage}_footprint_values"], (pixels, signals)), shape=shape)
    return footprints, record[f"{stage}_traces"]


def check_compression(movie, compressed, frame_batch_size: int = 300, device: str = "cpu",
                      footprints: scipy.sparse.spmatrix | None = None,
                      traces: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """
    Whether the compression kept the signals: what structure is left in the movie minus the compressed movie. The
    slow trend that a detrending compression sets apart counts as kept in the images. The demixer never sees it, so
    the shares per cell give it on its own.

    Args:
        movie: (frames, height, width), the movie that was compressed (registered), indexed by frames
        compressed (CompressionArray): its compression
        frame_batch_size (int): the frames read at once
        device (str): where the statistics are computed
        footprints (scipy.sparse.spmatrix | None): (pixels, cells), known cells to check one by one, pixels along rows
        traces (np.ndarray | None): (frames, cells), their activity
    Returns:
        dict: images of shape (height, width), and arrays of shape (cells,) when footprints and traces are given:
            removed_correlation_image: mean temporal correlation of each pixel of movie - compressed with its four
                neighbours. High where the compression removed a signal; noise alone gives the
                level of the rest of the image
            removed_std, movie_std: temporal standard deviation of movie - compressed and of movie
            cell_kept: the share of the cell's activity that the demixer gets: the slope of the footprint-weighted
                sum of the compressed movie on the trace, over that of movie. 1 when all of it is kept
            cell_in_trend: the share that went into the trend. The rest, 1 - cell_kept - cell_in_trend, was removed
            cell_movie_r, cell_compressed_r: correlation of each footprint-weighted sum with the trace
    """
    num_frames, height, width = movie.shape
    if tuple(compressed.shape) != tuple(movie.shape):
        raise ValueError(f"the movie has shape {tuple(movie.shape)} and its compression {tuple(compressed.shape)}")
    demixed = CompressionArray.from_flyweight(compressed.shape, compressed.flyweight)
    whole = CompressionArray.from_flyweight(compressed.shape, compressed.flyweight, include_trend=True)
    is_cell = footprints is not None
    if is_cell:
        weights = scipy.sparse.coo_matrix(footprints)
        weights = torch.sparse_coo_tensor(np.stack([weights.col, weights.row]), weights.data.astype(np.float64),
                                          (weights.shape[1], weights.shape[0])).coalesce().to(device)
        means = {"movie": [], "compressed": [], "trend": []}
    sums = {key: torch.zeros(height, width, dtype=torch.float64, device=device)
            for key in ("removed", "removed_square", "movie", "movie_square")}
    products = [torch.zeros(height, width - 1, dtype=torch.float64, device=device),
                torch.zeros(height - 1, width, dtype=torch.float64, device=device)]
    first = None
    for start in range(0, num_frames, frame_batch_size):
        frames = slice(start, min(start + frame_batch_size, num_frames))
        y, u = (torch.as_tensor(array[frames]).to(device).double().reshape(-1, height, width) for array in (movie, whole))
        first = y[0].clone() if first is None else first  # an offset, so the squares keep their precision
        removed, y_offset = y - u, y - first
        sums["removed"] += removed.sum(0)
        sums["removed_square"] += (removed ** 2).sum(0)
        sums["movie"] += y_offset.sum(0)
        sums["movie_square"] += (y_offset ** 2).sum(0)
        products[0] += (removed[:, :, 1:] * removed[:, :, :-1]).sum(0)
        products[1] += (removed[:, 1:] * removed[:, :-1]).sum(0)
        if is_cell:
            u_demixed = demixed[frames].to(device).double().reshape(-1, height, width)
            for key, array in (("movie", y), ("compressed", u_demixed), ("trend", u - u_demixed)):
                means[key].append(torch.sparse.mm(weights, array.reshape(len(array), -1).T).T.cpu().numpy())
    mean = sums["removed"] / num_frames
    std = (sums["removed_square"] / num_frames - mean ** 2).clamp_min(1e-12).sqrt()
    total, count = torch.zeros_like(mean), torch.zeros_like(mean)
    for product, a, b in ((products[0], (slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                          (products[1], (slice(1, None), slice(None)), (slice(None, -1), slice(None)))):
        r = (product / num_frames - mean[a] * mean[b]) / (std[a] * std[b])
        for part in (a, b):
            total[part] += r
            count[part] += 1
    checked = {"removed_correlation_image": (total / count).float().cpu().numpy(), "removed_std": std.float().cpu().numpy(),
               "movie_std": (sums["movie_square"] / num_frames - (sums["movie"] / num_frames) ** 2)
               .clamp_min(0).sqrt().float().cpu().numpy()}
    if is_cell:
        c = traces - traces.mean(axis=0)
        slope, r = {}, {}
        for key, value in means.items():
            y = np.concatenate(value)
            y -= y.mean(axis=0)
            slope[key] = (y * c).sum(axis=0) / (c ** 2).sum(axis=0)
            r[key] = (y * c).sum(axis=0) / np.sqrt((c ** 2).sum(axis=0) * (y ** 2).sum(axis=0)).clip(1e-12)
        checked |= {"cell_kept": slope["compressed"] / slope["movie"], "cell_in_trend": slope["trend"] / slope["movie"],
                    "cell_movie_r": r["movie"], "cell_compressed_r": r["compressed"]}
    return checked


def compare_to_seeds(traces: torch.Tensor, candidates: np.ndarray, is_seeded: np.ndarray,
                     patch_size: tuple[int, int]) -> dict[str, np.ndarray]:
    """
    How the candidates that successive projection dropped relate to the seeds of their patch.

    Args:
        traces (torch.Tensor): (frames, n), the candidates' initial traces
        candidates (np.ndarray): (n, 2) rows and columns
        is_seeded (np.ndarray): (n,) bool
        patch_size (tuple[int, int]): the patches within which candidates were compared
    Returns:
        dict: candidate_remaining_norm, candidate_duplicate_of and candidate_duplicate_correlation, see DemixingDebug
    """
    remaining, partner = np.full(len(candidates), np.nan), np.full(len(candidates), -1)
    correlation = np.full(len(candidates), np.nan)
    patch = candidates // np.asarray(patch_size)
    for key in {tuple(p) for p in patch[~is_seeded].tolist()}:
        in_patch = (patch == key).all(axis=1)
        seeds, dropped = np.flatnonzero(in_patch & is_seeded), np.flatnonzero(in_patch & ~is_seeded)
        if seeds.size == 0:
            continue
        x, y = traces[:, torch.as_tensor(seeds)].double(), traces[:, torch.as_tensor(dropped)].double()
        q = torch.linalg.qr(x / torch.linalg.norm(x, dim=0).clamp_min(1e-12))[0]
        norm = torch.linalg.norm(y, dim=0).clamp_min(1e-12)
        remaining[dropped] = (torch.linalg.norm(y - q @ (q.T @ y), dim=0) / norm).cpu().numpy()
        x, y = x - x.mean(dim=0), y - y.mean(dim=0)
        r = (y / torch.linalg.norm(y, dim=0).clamp_min(1e-12)).T @ (x / torch.linalg.norm(x, dim=0).clamp_min(1e-12))
        best = r.max(dim=1)
        partner[dropped], correlation[dropped] = seeds[best.indices.cpu().numpy()], best.values.cpu().numpy()
    return {"candidate_remaining_norm": remaining, "candidate_duplicate_of": partner,
            "candidate_duplicate_correlation": correlation}


def load_debug(path: str | Path) -> dict[str, dict]:
    """The passes :meth:`DemixingDebug.export` wrote to a results file, by name, after "compression" when it was checked."""
    with h5py.File(path, "r") as f:
        if GROUP not in f:
            raise KeyError(f"{path} holds no {GROUP}; run the pipeline with debug=True")
        names = sorted(set(f[GROUP]) - {"compression"}, key=lambda name: (name.rsplit(" ", 1)[0], int(name.rsplit(" ", 1)[1])))
        names = ["compression"] * ("compression" in f[GROUP]) + names
    return {name: load_dict(path, f"{GROUP}/{name}") for name in names}


def explain_location(passes: dict[str, dict], row: int, col: int, radius: int = 4) -> list[dict]:
    """
    What each pass saw and did within radius pixels of (row, col).

    Returns one dict per pass: the largest value of each correlation image there, the cutoff, the number of
    candidates and of seeds, and the signals the pass started from there with their fates.
    """
    explained = []
    for name, record in passes.items():
        if name == "compression":
            continue
        entry = {"pass": name}
        if "correlation_image" in record:
            image = record["correlation_image"]
            rows, cols = np.ogrid[:image.shape[0], :image.shape[1]]
            is_near = (rows - row) ** 2 + (cols - col) ** 2 <= radius ** 2
            entry |= {key: float(record[key][is_near].max()) for key in record if key.startswith("correlation_image")}
            entry["mad_correlation_threshold"] = float(record["mad_correlation_threshold"])
            near = np.linalg.norm(record["candidates"] - (row, col), axis=1) <= radius
            entry["candidates"] = int(near.sum())
            entry["seeds"] = int((near & record["candidate_is_seeded"]).sum())
        location = record.get("signal_location", np.empty((0, 2)))
        near = np.flatnonzero(np.linalg.norm(location - (row, col), axis=1) <= radius)
        entry["signals"] = [{"fate": FATES[record["signal_fate"][k]],
                             "iteration": int(record["signal_iteration"][k]),
                             "brightness": float(record["signal_brightness"][k]),
                             "final_index": int(record["signal_final_index"][k])} for k in near]
        explained.append(entry)
    return explained


def diagnose_location(passes: dict[str, dict], row: int, col: int, radius: int = 4) -> list[dict]:
    """
    Why the signal within radius pixels of (row, col) is or is not among the results, one step per pass.

    Returns one dict for the compression when it was checked, with stage "compression", and one per pass that ran NMF:
        stage: where the location stood at the end of the pass, "initialization", "merging", "deletion" or "kept".
            A location where no signal peaks is at "initialization"; the reason then names the signals that peak
            elsewhere and cover it
        reason: a sentence with the values and the thresholds they were compared with
        residual: the largest value of correlation_image_after there; a "kept" signal beside a high value explains
            the location poorly
    """
    steps = []
    for name, record in passes.items():
        if name == "compression":
            image = record["removed_correlation_image"]
            rows, cols = np.ogrid[:image.shape[0], :image.shape[1]]
            value = float(image[(rows - row) ** 2 + (cols - col) ** 2 <= radius ** 2].max())
            low, high = np.percentile(image, (50, 99))
            steps.append({"pass": name, "stage": "compression", "residual": value,
                          "reason": f"what the compression removed here correlates at {value:.2f} between neighbouring pixels; "
                                    f"median of the field {low:.2f}, 99th percentile {high:.2f}"})
        if "signal_fate" not in record:
            continue
        image = record["correlation_image_after"]
        rows, cols = np.ogrid[:image.shape[0], :image.shape[1]]
        is_near = (rows - row) ** 2 + (cols - col) ** 2 <= radius ** 2
        location = record["signal_location"]
        near = np.flatnonzero(np.linalg.norm(location - (row, col), axis=1) <= radius)
        fates = np.array([FATES[k] for k in record["signal_fate"][near]], dtype=object)
        if near.size == 0:
            stage, reason = "initialization", _explain_no_seed(record, row, col, radius, is_near)
            if "start_footprint_values" in record:
                reason += _explain_cover(record, row, col, image.shape[1])
        elif (fates == "kept").any():
            index = [int(k) for k in record["signal_final_index"][near[fates == "kept"]]]
            stage, reason = "kept", f"signal(s) {index} of the pass's results started here"
            if "end_footprint_values" in record:
                reason += "; " + _explain_end(record, near[fates == "kept"], row, col)
        elif (fates == "merged").any():
            stage, reason = "merging", "; ".join(_explain_merge(record, k) for k in near[fates == "merged"])
        else:
            stage = "deletion"
            reason = "; ".join(f"{fate} in iteration {record['signal_iteration'][k]}, brightness "
                               f"{record['signal_brightness'][k]:.3g}, min_brightness {float(record['min_brightness']):.3g}"
                               for k, fate in zip(near, fates))
        steps.append({"pass": name, "stage": stage, "reason": reason, "residual": float(image[is_near].max())})
    return steps


def _explain_no_seed(record: dict, row: int, col: int, radius: int, is_near: np.ndarray) -> str:
    """The reason a pass started no signal at a location."""
    if "correlation_image" not in record:
        dropped = np.linalg.norm(record.get("given_dropped_location", np.empty((0, 2))) - (row, col), axis=1) <= radius
        if dropped.any():
            index = [int(k) for k in record["given_dropped_index"][dropped]]
            return f"signal(s) {index} of the pass before were dropped at the start: their trace fitted to this movie is zero"
        return "the pass started from given signals and seeded none"
    cutoff = float(record["mad_correlation_threshold"])
    distance = np.linalg.norm(record["candidates"] - (row, col), axis=1)
    near = np.argsort(distance, kind="stable")[:int((distance <= radius).sum())]
    if near.size > 0:
        k = near[0]
        if record["candidate_is_seeded"][k]:
            place = tuple(int(v) for v in record["candidates"][k])
            return f"the candidate at {place} was seeded, but no signal of the pass has its largest pixel here"
        partner = record["candidate_duplicate_of"][k]
        seed = "no seed of its patch" if partner < 0 else f"the seed at {tuple(int(v) for v in record['candidates'][partner])}"
        return (f"candidate dropped as redundant: {record['candidate_remaining_norm'][k]:.2f} of its trace is left after the "
                f"seeds of its patch, residual_threshold {float(record['residual_threshold']):.2f}; closest to {seed}, "
                f"r {record['candidate_duplicate_correlation'][k]:.2f}")
    value = record["correlation_image"][is_near].max()
    if value > cutoff:
        return f"correlation {value:.2f} is above the cutoff {cutoff:.2f} but no local maximum lies here"
    causes = [text for key, text in (("correlation_image_no_noise_term", "without the noise term"),
                                     ("correlation_image_no_detrender", "without the detrender"))
              if record[key][is_near].max() > cutoff]
    extra = f"; it passes {' and '.join(causes)}" if causes else ""
    return f"correlation {value:.2f} is below the cutoff {cutoff:.2f}{extra}"


def _explain_cover(record: dict, row: int, col: int, fov_width: int) -> str:
    """The signals a pass started from that peak elsewhere but hold the pixel at half their peak or more."""
    pixels, signals = record["start_footprint_indices"]
    values = record["start_footprint_values"]
    peaks = np.zeros(int(record["start_footprint_shape"][1]))
    np.maximum.at(peaks, signals, values)
    covering = signals[(pixels == row * fov_width + col) & (values >= 0.5 * peaks[signals]) & (values > 0)]
    return "".join(f"; signal {int(k)} of the start, peak at {tuple(int(v) for v in record['signal_location'][k])}, covers it and is "
                   f"{FATES[record['signal_fate'][k]]}" for k in covering)


def _explain_end(record: dict, signals: np.ndarray, row: int, col: int) -> str:
    """The end of a pass for signals it kept: where their peaks are, their sizes, and how much their traces changed."""
    end, traces_end = load_signals(record, "end")
    start, traces_start = load_signals(record, "start")
    width = record["correlation_image_after"].shape[1]
    parts = []
    for k in signals:
        final = int(record["signal_final_index"][k])
        column = end[:, final]
        place = divmod(int(column.indices[column.data.argmax()]), width)
        r = np.corrcoef(traces_start[:, k], traces_end[:, final])[0, 1]
        parts.append(f"signal {final} ends with its peak at {place}, {np.hypot(place[0] - row, place[1] - col):.0f} px away, "
                     f"{start[:, k].nnz} to {column.nnz} px, trace r with its start {r:.2f}")
    return "; ".join(parts)


def _explain_merge(record: dict, signal: int) -> str:
    """The signals a signal merged with, and the values that made them merge."""
    group = np.flatnonzero((record["signal_final_index"] == record["signal_final_index"][signal])
                           & (record["signal_fate"] == FATES.index("merged")))
    pairs = np.flatnonzero(np.isin(record["merge_signals"], group).all(axis=1)) if len(record["merge_signals"]) else []
    values = ", ".join(f"overlap {record['merge_overlap'][p]:.2f} and trace r {record['merge_correlation'][p]:.2f} "
                       f"in iteration {record['merge_iteration'][p]}" for p in pairs)
    others = [tuple(int(v) for v in record["signal_location"][k]) for k in group if k != signal]
    final = int(record["signal_final_index"][signal])
    result = f"signal {final} of the pass's results" if final >= 0 else "a signal that was then deleted"
    return (f"merged with the signal(s) at {others} into {result}: {values} (merge_threshold "
            f"{float(record['merge_threshold']):.2f}, merge_overlap_threshold {float(record['merge_overlap_threshold']):.2f})")
