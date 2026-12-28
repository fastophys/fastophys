"""
Draws the cells of one FastOphys run as filled masks, scaled by signal peak, opacity 0.7, gamma 0.5.

    python plot_cells.py <run>/results.hdf5 --filepath_save cells.png

Import ``load_cells``, ``trim_refit`` and ``draw_cells`` to place the masks in a figure of your own.
"""

import argparse
import json
from pathlib import Path  ## built-ins

import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage
import scipy.sparse  ## third-party

import fastophys
import fastophys.visualization.rois  ## personal

OPACITY = 0.7
GAMMA = 0.5
PIXELS_TRIMMED = 4
FRACTION_OF_PEAK_NEIGHBOUR = 0.1  ## a footprint's pixels above this fraction of its peak count for who its neighbours are
PIXELS_NEIGHBOUR = 3


def load_cells(filepath_results: Path) -> dict:
    """
    Loads footprints in raw units, denoised traces and the mean image of a run.

    Parameters
    ----------
    filepath_results : Path
        The run's ``results.hdf5``.

    Returns
    -------
    dict
        ``footprints`` csc (pixels, cells) with pixel index row * width + column, ``traces`` (frames, cells),
        ``image_mean`` (height, width).
    """
    results = fastophys.DemixingResults.from_hdf5(filepath_results, device="cpu")
    footprints = results.spatial_demixed.coalesce()
    footprints = scipy.sparse.csr_matrix((footprints.values().numpy(), tuple(footprints.indices().numpy())), shape=tuple(footprints.shape))
    normalizer = results.normalizer.cpu().numpy().ravel()
    return {
        "footprints": (scipy.sparse.diags(normalizer) @ footprints).tocsc(),
        "traces": results.temporal_demixed.cpu().numpy(),
        "image_mean": results.mean_image.cpu().numpy(),
    }


def read_refit_radius(filepath_config: Path) -> int:
    """Returns the ``final_refit_radius`` of the run's last demixing pass, 0 when its refit was off."""
    configs = json.loads(Path(filepath_config).read_text())["configs"]
    nmf = configs["unfiltered_demixing_config"]["DemixingConfigs"][-1]["NMFConfig"]
    return nmf.get("final_refit_radius", 0) if nmf.get("final_refit_iters", 0) else 0


def trim_refit(footprints: scipy.sparse.csc_matrix, shape: tuple, pixels: int = PIXELS_TRIMMED) -> scipy.sparse.csc_matrix:
    """
    Sets the outer ``pixels`` of each footprint to 0, for drawing only.

    Parameters
    ----------
    footprints : scipy.sparse.csc_matrix
        Shape (pixels, cells).
    shape : tuple
        (height, width).
    pixels : int
        Width removed. The refit adds a square neighbourhood, so a square is removed.

    Returns
    -------
    scipy.sparse.csc_matrix
        Shape (pixels, cells). A cell narrower than twice ``pixels`` comes back empty.
    """
    trimmed = []
    for k in range(footprints.shape[1]):
        weights = footprints[:, [k]].toarray().reshape(shape)
        support = scipy.ndimage.binary_closing(np.pad(weights > 0, 2), np.ones((3, 3)))[2:-2, 2:-2]
        support = scipy.ndimage.binary_erosion(scipy.ndimage.binary_fill_holes(support), np.ones((2 * pixels + 1,) * 2), border_value=1)
        trimmed.append(scipy.sparse.csc_matrix((weights * support).reshape(-1, 1)))
    return scipy.sparse.hstack(trimmed).tocsc()


def choose_colors_distinct(footprints: list, shape: tuple) -> np.ndarray:
    """
    A colour of the viewer's palette per footprint, chosen so that footprints near each other differ in hue.

    Two footprints are neighbours when their pixels above ``FRACTION_OF_PEAK_NEIGHBOUR`` of the peak come within
    ``PIXELS_NEIGHBOUR`` px of each other. Footprints are coloured from the most neighbours to the fewest; each takes
    the palette colour whose hue is farthest from its nearest-hued coloured neighbour, the least used one on a tie.

    Parameters
    ----------
    footprints : list
        (ypix, xpix, weights) per footprint.
    shape : tuple
        (height, width).

    Returns
    -------
    np.ndarray
        RGB in 0 to 1. Shape (footprints, 3).
    """
    palette = np.unique(np.asarray(fastophys.visualization.rois.ROI_COLORS, dtype=np.float64) / 255, axis=0)
    hues = matplotlib.colors.rgb_to_hsv(palette)[:, 0]
    distance_hue = np.abs(hues[:, None] - hues[None, :])
    distance_hue = np.minimum(distance_hue, 1 - distance_hue)  ## (colours, colours), hue is circular

    rows, columns = [], []
    for index, (ypix, xpix, weights) in enumerate(footprints):
        if weights.size == 0:
            continue
        is_kept = weights >= FRACTION_OF_PEAK_NEIGHBOUR * weights.max()
        rows.append(ypix[is_kept].astype(np.int64) * shape[1] + xpix[is_kept])
        columns.append(np.full(is_kept.sum(), index))
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    size = (shape[0] * shape[1], len(footprints))
    supports = scipy.sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=size)
    y, x = np.divmod(rows, shape[1])
    offsets = np.arange(-PIXELS_NEIGHBOUR, PIXELS_NEIGHBOUR + 1)
    y_near = (y[:, None, None] + offsets[None, :, None]) + 0 * offsets[None, None, :]  ## (pixels, dy, dx)
    x_near = (x[:, None, None] + offsets[None, None, :]) + 0 * offsets[None, :, None]
    is_inside = (y_near >= 0) & (y_near < shape[0]) & (x_near >= 0) & (x_near < shape[1])
    columns_near = np.broadcast_to(columns[:, None, None], y_near.shape)
    dilated = scipy.sparse.csr_matrix(
        (np.ones(is_inside.sum()), ((y_near * shape[1] + x_near)[is_inside], columns_near[is_inside])), shape=size
    )
    adjacency = (dilated.T @ supports).tolil()
    adjacency.setdiag(0)
    neighbours = adjacency.tocsr()
    neighbours.eliminate_zeros()

    index_color = np.full(len(footprints), -1)
    counts_used = np.zeros(len(palette))
    for index in np.argsort(-np.diff(neighbours.indptr), kind="stable"):
        colors_near = index_color[neighbours.indices[neighbours.indptr[index] : neighbours.indptr[index + 1]]]
        colors_near = colors_near[colors_near >= 0]
        distance_nearest = distance_hue[:, colors_near].min(axis=1) if colors_near.size else np.ones(len(palette))
        is_best = distance_nearest >= distance_nearest.max() - 1e-9
        index_color[index] = np.flatnonzero(is_best)[np.argmin(counts_used[is_best])]
        counts_used[index_color[index]] += 1
    return palette[index_color].astype(np.float32)


def draw_cells(ax: plt.Axes, image: np.ndarray, footprints: scipy.sparse.csc_matrix, traces: np.ndarray, colors: np.ndarray | None = None) -> None:
    """
    Draws every cell as a filled mask over a grey image.

    Parameters
    ----------
    ax : plt.Axes
        Axes drawn on.
    image : np.ndarray
        Shape (height, width). White is its 99.7th percentile.
    footprints : scipy.sparse.csc_matrix
        In raw units. Shape (pixels, cells).
    traces : np.ndarray
        Shape (frames, cells). Each cell's maximum sets its brightness.
    colors : np.ndarray, optional
        RGB in 0 to 1, shape (cells, 3). ``None`` gives neighbours different hues.
    """
    cells = []
    for k in range(footprints.shape[1]):
        column = footprints[:, [k]].tocoo()
        is_drawn = column.data > 0
        cells.append((*np.divmod(column.row[is_drawn], image.shape[1]), column.data[is_drawn].astype(np.float32)))
    if colors is None:
        colors = choose_colors_distinct(footprints=cells, shape=image.shape)
    footprint_set = fastophys.visualization.rois.FootprintSet(cells, colors=colors, peaks=traces.max(axis=0))
    overlay = footprint_set.rgba(shape=image.shape, opacity=1.0, by_peak=True).astype(np.float32) / 255
    overlay[..., 3] = OPACITY * overlay[..., 3] ** GAMMA
    ax.imshow(image, cmap="gray", vmin=np.percentile(image, 5), vmax=np.percentile(image, 99.7), interpolation="nearest")
    ax.imshow(overlay, interpolation="nearest")
    ax.set_axis_off()


def main() -> None:
    """Draws the run named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("filepath_results", type=Path)
    parser.add_argument("--filepath_image", type=Path, default=None, help="npy of the image under the masks; default the mean image")
    parser.add_argument("--filepath_save", type=Path, required=True)
    args = parser.parse_args()
    cells = load_cells(filepath_results=args.filepath_results)
    image = cells["image_mean"] if args.filepath_image is None else np.load(args.filepath_image)
    footprints = cells["footprints"]
    radius = read_refit_radius(filepath_config=args.filepath_results.parent / "config.json")
    if radius > 0:
        footprints = trim_refit(footprints=footprints, shape=image.shape, pixels=min(radius, PIXELS_TRIMMED))
    is_empty = np.diff(footprints.indptr) == 0
    print(f"{footprints.shape[1]} cells, refit radius {radius} px, {is_empty.sum()} empty after trimming and not visible")
    fig, ax = plt.subplots(figsize=(6, 6 * image.shape[0] / image.shape[1]))
    fig.subplots_adjust(0, 0, 1, 1)
    draw_cells(ax=ax, image=image, footprints=footprints, traces=cells["traces"])
    fig.savefig(args.filepath_save, dpi=200)


if __name__ == "__main__":
    main()
