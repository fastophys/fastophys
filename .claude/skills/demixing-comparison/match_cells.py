"""
Pairs the cells of two demixing methods, or of one method and a simulated ground truth, one to one.

Footprints are scipy sparse (pixels, cells) with pixel index row * width + column, both on one registered frame. Traces are
(frames, cells) over the same frames.
"""

import numpy as np
import scipy.optimize
import scipy.sparse  ## third-party


def compute_cosine_similarity(footprints_a: scipy.sparse.spmatrix, footprints_b: scipy.sparse.spmatrix) -> np.ndarray:
    """Returns the cosine of every footprint of a with every footprint of b, shape (cells_a, cells_b). Empty ones give 0."""
    normalized = []
    for footprints in (footprints_a, footprints_b):
        norms = np.sqrt(np.asarray(footprints.multiply(footprints).sum(axis=0)).ravel())
        scales = np.divide(1.0, norms, out=np.zeros(norms.size), where=norms > 0)
        normalized.append(footprints @ scipy.sparse.diags(scales))
    return np.asarray((normalized[0].T @ normalized[1]).todense())


def match_cells(cosine: np.ndarray, traces_a: np.ndarray, traces_b: np.ndarray, min_cosine: float = 0.5, min_correlation: float = 0.5) -> dict:
    """
    Pairs cells by footprint cosine, then drops the pairs whose traces disagree.

    Parameters
    ----------
    cosine : np.ndarray
        Shape (cells_a, cells_b).
    traces_a, traces_b : np.ndarray
        Shape (frames, cells) each, the same frames.
    min_cosine : float
        A lower cosine never pairs.
    min_correlation : float
        A lower trace correlation drops the pair.

    Returns
    -------
    dict
        ``index_a``, ``index_b``, ``cosine`` and ``correlation`` per pair, and ``num_before_correlation``.
    """
    if traces_a.shape[0] != traces_b.shape[0]:
        raise ValueError(f"the traces have {traces_a.shape[0]} and {traces_b.shape[0]} frames")
    allowed = np.where(cosine >= min_cosine, cosine, 0.0)
    index_a, index_b = scipy.optimize.linear_sum_assignment(allowed, maximize=True)
    is_pair = allowed[index_a, index_b] > 0
    index_a, index_b = index_a[is_pair], index_b[is_pair]
    centred_a = traces_a[:, index_a] - traces_a[:, index_a].mean(axis=0)
    centred_b = traces_b[:, index_b] - traces_b[:, index_b].mean(axis=0)
    norms = np.linalg.norm(centred_a, axis=0) * np.linalg.norm(centred_b, axis=0)
    correlation = np.divide((centred_a * centred_b).sum(axis=0), norms, out=np.zeros(norms.size), where=norms > 0)
    is_kept = correlation >= min_correlation
    return {
        "index_a": index_a[is_kept],
        "index_b": index_b[is_kept],
        "cosine": cosine[index_a, index_b][is_kept],
        "correlation": correlation[is_kept],
        "num_before_correlation": int(is_pair.sum()),
    }
