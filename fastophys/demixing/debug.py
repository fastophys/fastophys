"""Records why each demixing pass seeded, merged and deleted the signals it did, for finding out why a cell is missing."""
import logging
from pathlib import Path

import h5py
import numpy as np
import scipy.ndimage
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
        signal_fate: index into FATES, the last thing that happened to it. A signal that merged and whose merger was then
            deleted has the fate of the deletion; its merge stays in merge_signals
        signal_iteration: the iteration of that fate, -1 when kept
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
        history_pixels: (k, u), the support size of each signal after that update
        history_brightness: (k, u), its brightness just before that update, the value compared with min_brightness.
            Both are those of the merger for a merged signal, and -1 and nan once it is deleted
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
        """Add the support size of every current signal after a support update, and its brightness before it."""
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


def check_compression(movie, compressed, frame_batch_size: int = 300, device: str = "cpu") -> dict[str, np.ndarray]:
    """
    Images of the structure left in the movie minus the compressed movie, which show the signals the compression lost. The
    slow trend that a detrending compression sets apart counts as kept, though the demixer never sees it.

    Args:
        movie: (frames, height, width), the movie that was compressed (registered), indexed by frames
        compressed (CompressionArray): its compression
        frame_batch_size (int): the frames read at once
        device (str): where the statistics are computed
    Returns:
        dict: images of shape (height, width):
            removed_correlation_image: mean temporal correlation of each pixel of movie - compressed with its four
                neighbours, high where the compression removed a signal
            removed_std, movie_std: temporal standard deviation of movie - compressed and of movie
    """
    num_frames, height, width = movie.shape
    if tuple(compressed.shape) != tuple(movie.shape):
        raise ValueError(f"the movie has shape {tuple(movie.shape)} and its compression {tuple(compressed.shape)}")
    whole = CompressionArray.from_flyweight(compressed.shape, compressed.flyweight, include_trend=True)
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
    mean = sums["removed"] / num_frames
    std = (sums["removed_square"] / num_frames - mean ** 2).clamp_min(1e-12).sqrt()
    total, count = torch.zeros_like(mean), torch.zeros_like(mean)
    for product, a, b in ((products[0], (slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                          (products[1], (slice(1, None), slice(None)), (slice(None, -1), slice(None)))):
        r = (product / num_frames - mean[a] * mean[b]) / (std[a] * std[b])
        for part in (a, b):
            total[part] += r
            count[part] += 1
    return {"removed_correlation_image": (total / count).float().cpu().numpy(), "removed_std": std.float().cpu().numpy(),
            "movie_std": (sums["movie_square"] / num_frames - (sums["movie"] / num_frames) ** 2)
            .clamp_min(0).sqrt().float().cpu().numpy()}


def compare_to_seeds(traces: torch.Tensor, candidates: np.ndarray, is_seeded: np.ndarray,
                     patch_size: tuple[int, int]) -> dict[str, np.ndarray]:
    """
    Compares the candidates that successive projection dropped with the seeds of their patch.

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


def format_debug(passes: dict[str, dict]) -> str:
    """
    The record of load_debug as text: the settings, the totals of each pass, and pass by pass every spot without a signal.

    A spot is a local maximum of a seeding image, or of the image the last pass left, above half the seeding cutoff. It is
    listed when no signal of the last pass has its largest pixel within min_peak_distance of it.
    """
    every_pass = {name: record for name, record in passes.items() if name != "compression"}
    passes = {name: record for name, record in every_pass.items() if "signal_fate" in record}  # without one that found no peak
    seeding = [record for record in passes.values() if "candidates" in record]
    lines = ["SETTINGS"]
    for key in ("min_peak_distance", "residual_threshold", "merge_threshold", "merge_overlap_threshold", "min_brightness",
                "support_threshold", "ring_radius", "final_refit_radius", "final_refit_iters"):
        values = [str(np.asarray(record[key]).tolist()) for record in passes.values() if key in record]
        if values:
            lines.append(f"{key:26s}{values[0] if len(set(values)) == 1 else ', '.join(values)}")

    lines += ["", "TOTALS PER PASS", f"{'pass':28s}{'cutoff':>8s}{'peaks':>7s}{'seeded':>8s}{'dropped':>9s}{'started':>9s}"
                                     f"{'merged':>8s}{'deleted':>9s}{'ended':>7s}"]
    for name, record in every_pass.items():
        seeds, counts = ("-",) * 4, ("-",) * 4
        if "candidates" in record:
            is_seeded = record["candidate_is_seeded"].astype(bool)
            seeds = (f"{float(record['mad_correlation_threshold']):.2f}", is_seeded.size, is_seeded.sum(), (~is_seeded).sum())
        if "signal_fate" in record:
            fate, merged = record["signal_fate"], FATES.index("merged")
            counts = fate.size, (fate == merged).sum(), (fate > merged).sum(), int(record["end_footprint_shape"][1])
        lines.append(f"{name.replace(' demixing', ''):28s}{seeds[0]:>8}{seeds[1]:>7}{seeds[2]:>8}{seeds[3]:>9}"
                     f"{counts[0]:>9}{counts[1]:>8}{counts[2]:>9}{counts[3]:>7}")
    if not seeding:
        return "\n".join(lines)

    radius, cutoff = int(seeding[-1]["min_peak_distance"]), float(seeding[-1]["mad_correlation_threshold"])
    images = [(record["correlation_image"], float(record["mad_correlation_threshold"])) for record in seeding]
    images.append((list(passes.values())[-1]["correlation_image_after"], cutoff))
    width = images[0][0].shape[1]
    ends = {name: load_signals(record, "end")[0] for name, record in passes.items()}
    peaks = {name: _find_peaks_csc(end, width) for name, end in ends.items()}
    spots = _find_spots(images, radius)
    distance = np.linalg.norm(spots[:, None] - list(peaks.values())[-1][None], axis=2).min(axis=1, initial=np.inf)
    spots = spots[distance > radius]
    lines += ["", f"{len(spots)} SPOTS WITHOUT A SIGNAL OF THEIR OWN"]
    for row, col in spots:
        lines += ["", f"spot at ({row}, {col})"]
        for name, record in passes.items():
            events = [_describe_seeding(record, row, col, radius), *_describe_signals(record, row, col, radius)]
            weights = ends[name][row * width + col].toarray().ravel()
            if weights.any():
                k = int(weights.argmax())
                place = peaks[name][k]
                events.append(f"covered by signal {k}, whose peak is {np.hypot(*(place - (row, col))):.0f} px away at "
                              f"({place[0]}, {place[1]})")
            else:
                events.append("no signal covers it")
            title = name.replace(" demixing", "")
            lines += [f"  {title if i == 0 else '':20s}{event}" for i, event in enumerate(events)]
        lines.append(f"  {'left over':20s}correlation {_max_near(record['correlation_image_after'], row, col, radius):.2f}")
    return "\n".join(lines)


def _find_peaks_csc(footprints: scipy.sparse.csc_matrix, width: int) -> np.ndarray:
    """The (signals, 2) row and column of the largest pixel of each footprint."""
    if footprints.shape[1] == 0:
        return np.empty((0, 2), dtype=np.int64)
    return np.stack(np.divmod(np.asarray(footprints.argmax(axis=0)).ravel(), width), axis=1)


def _find_spots(images: list[tuple[np.ndarray, float]], radius: int) -> np.ndarray:
    """The (spots, 2) local maxima above half the cutoff of each (image, cutoff), the first kept of those within radius."""
    spots = np.empty((0, 2), dtype=np.int64)
    for image, cutoff in images:
        is_peak = (image == scipy.ndimage.maximum_filter(image, size=2 * radius + 1)) & (image > cutoff / 2)
        for place in np.argwhere(is_peak):
            if np.linalg.norm(spots - place, axis=1).min(initial=np.inf) > radius:
                spots = np.vstack([spots, place])
    return spots[np.lexsort(spots.T[::-1])]


def _max_near(image: np.ndarray, row: int, col: int, radius: int) -> float:
    """The largest value of image within radius pixels of (row, col)."""
    rows, cols = np.ogrid[:image.shape[0], :image.shape[1]]
    return float(image[(rows - row) ** 2 + (cols - col) ** 2 <= radius ** 2].max())


def _describe_seeding(record: dict, row: int, col: int, radius: int) -> str:
    """Whether a pass seeded a signal at a spot, and why not."""
    if "candidates" not in record:
        return "this pass does not seed"
    value, cutoff = _max_near(record["correlation_image"], row, col, radius), float(record["mad_correlation_threshold"])
    text = f"correlation {value:.2f}, cutoff {cutoff:.2f}: "
    if value <= cutoff:
        return text + "below the cutoff, no seed"
    distance = np.linalg.norm(record["candidates"] - (row, col), axis=1)
    if distance.min(initial=np.inf) > radius:
        nearest = f"; nearest peak {distance.min():.0f} px away" if distance.size else ""
        return text + "above the cutoff, but no peak of its own" + nearest
    k = int(distance.argmin())
    text += f"peak {distance[k]:.0f} px away at ({record['candidates'][k][0]}, {record['candidates'][k][1]}), "
    if record["candidate_is_seeded"][k]:
        return text + "seeded"
    partner = int(record["candidate_duplicate_of"][k])
    seed = "" if partner < 0 else (f"; repeats the seed at ({record['candidates'][partner][0]}, "
                                   f"{record['candidates'][partner][1]}), r {record['candidate_duplicate_correlation'][k]:.2f}")
    return (text + f"dropped as redundant: {record['candidate_remaining_norm'][k]:.2f} of its trace is new, "
                   f"residual_threshold {float(record['residual_threshold']):.2f}" + seed)


def _describe_signals(record: dict, row: int, col: int, radius: int) -> list[str]:
    """What merged, deleted or dropped the signals that started a pass within radius pixels of a spot."""
    texts = []
    if "given_dropped_location" in record:
        for place in record["given_dropped_location"]:
            if np.hypot(*(place - (row, col))) <= radius:
                texts.append("the signal of the pass before was dropped here: its trace fitted to this movie is zero")
    location, fate = record["signal_location"], record["signal_fate"]
    for k in np.flatnonzero(np.linalg.norm(location - (row, col), axis=1) <= radius):
        for pair in np.flatnonzero((record["merge_signals"] == k).any(axis=1)):
            other = location[record["merge_signals"][pair][record["merge_signals"][pair] != k][0]]
            texts.append(f"merged with the signal at ({other[0]}, {other[1]}): overlap {record['merge_overlap'][pair]:.2f} "
                         f"over {float(record['merge_overlap_threshold']):.2f}, r {record['merge_correlation'][pair]:.2f}, "
                         f"iteration {record['merge_iteration'][pair]}")
        if fate[k] > FATES.index("merged"):
            texts.append(f"{FATES[fate[k]]}, brightness {record['signal_brightness'][k]:.3g}, iteration {record['signal_iteration'][k]}")
    return texts
