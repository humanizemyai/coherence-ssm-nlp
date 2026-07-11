"""Family B — semantic self-similarity (the SSM heart) + shared SSM utilities.

The self-similarity matrix M[i,j] = cos(e_i, e_j) (Foote 1999, ported from music-information
retrieval to text) exposes structure the local trajectory misses: a *motif* is a theme that
returns after a digression -> a bright off-diagonal stripe; a *segment* is a coherent block ->
a bright diagonal block with a Foote-kernel novelty spike at its border.

Family-B features quantify that texture: off-diagonal recurrence beyond adjacency, how similarity
decays with sentence distance (lag-autocorrelation), recurrence quantification (RR/DET/LAM), and
Foote-novelty segmentation strength. `build_ssm`, `foote_novelty`, `peak_pick` are reused by family C.
"""
from __future__ import annotations

import numpy as np

FEATURES = ["recur_lag2plus", "lag_decay", "offdiag_mean", "offdiag_std",
            "rqa_rr", "rqa_det", "rqa_lam", "novelty_mean", "novelty_peak", "n_segments"]


# --------------------------------------------------------------------------- shared SSM utilities
def build_ssm(E: np.ndarray) -> np.ndarray:
    """Cosine self-similarity matrix (rows of E are unit-normalized)."""
    if E is None or len(E) == 0:
        return np.zeros((0, 0))
    M = E @ E.T
    return np.clip(M, -1.0, 1.0)


def _checkerboard_kernel(half: int) -> np.ndarray:
    """Gaussian-tapered checkerboard kernel (Foote 1999) of size 2*half x 2*half."""
    size = 2 * half
    ax = np.arange(-half, half) + 0.5
    xx, yy = np.meshgrid(ax, ax)
    gauss = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * (half / 1.5) ** 2))
    sign = np.sign(xx) * np.sign(yy)        # +1 in TL/BR (within-block), -1 in TR/BL (across)
    return sign * gauss


def foote_novelty(M: np.ndarray, half: int) -> np.ndarray:
    """Novelty curve: correlate the checkerboard kernel along the SSM diagonal.

    High novelty at i = strong block boundary (low cross-similarity, high within-similarity).
    """
    n = M.shape[0]
    if n < 2 * half + 1 or half < 1:
        return np.zeros(n)
    K = _checkerboard_kernel(half)
    nov = np.zeros(n)
    for i in range(half, n - half):
        win = M[i - half:i + half, i - half:i + half]
        nov[i] = float(np.sum(win * K))
    if nov.max() > nov.min():
        nov = (nov - nov.min()) / (nov.max() - nov.min())
    return nov


def peak_pick(nov: np.ndarray, rel_height: float = 0.3, min_gap: int = 3) -> list[int]:
    """Local maxima of a novelty curve above rel_height, separated by >= min_gap."""
    n = len(nov)
    if n == 0:
        return []
    thr = rel_height * float(nov.max()) if nov.max() > 0 else 1.0
    peaks: list[int] = []
    for i in range(1, n - 1):
        if nov[i] >= thr and nov[i] >= nov[i - 1] and nov[i] >= nov[i + 1]:
            if not peaks or (i - peaks[-1]) >= min_gap:
                peaks.append(i)
    return peaks


def _line_fraction(R: np.ndarray, min_line: int, vertical: bool) -> float:
    """Fraction of recurrence points lying on diagonal (DET) or vertical (LAM) lines >= min_line."""
    pts = int(R.sum())
    if pts == 0:
        return 0.0
    on_line = 0
    n = R.shape[0]
    if vertical:
        for j in range(n):
            run = 0
            for i in range(n):
                if R[i, j]:
                    run += 1
                else:
                    if run >= min_line:
                        on_line += run
                    run = 0
            if run >= min_line:
                on_line += run
    else:
        for off in range(-(n - 1), n):
            diag = np.diagonal(R, offset=off)
            run = 0
            for v in diag:
                if v:
                    run += 1
                else:
                    if run >= min_line:
                        on_line += run
                    run = 0
            if run >= min_line:
                on_line += run
    return on_line / pts


# --------------------------------------------------------------------------- family B features
def ssm_family(M: np.ndarray, max_lag_frac: float = 0.5, rqa_threshold: float = 0.5,
               rqa_min_line: int = 2, foote_kernels=(4, 8, 16)) -> dict:
    """SSM M -> semantic-self-similarity features (family B)."""
    z = {k: 0.0 for k in FEATURES}
    n = M.shape[0]
    if n < 3:
        return z

    # lag-autocorrelation: mean similarity as a function of sentence distance k
    max_lag = max(2, int(n * max_lag_frac))
    lags = list(range(1, min(max_lag, n - 1) + 1))
    lag_means = [float(np.mean(np.diagonal(M, offset=k))) for k in lags]
    if len(lags) >= 2:
        z["recur_lag2plus"] = float(np.mean(lag_means[1:]))          # motif return beyond adjacency
        z["lag_decay"] = float(np.polyfit(lags, lag_means, 1)[0])    # slope: how fast themes fade

    iu = np.triu_indices(n, k=1)
    off = M[iu]
    z["offdiag_mean"] = float(off.mean())
    z["offdiag_std"] = float(off.std())

    # recurrence quantification (RQA) on the thresholded off-diagonal recurrence plot
    R = (M >= rqa_threshold).astype(np.int8)
    np.fill_diagonal(R, 0)
    denom = n * (n - 1)
    z["rqa_rr"] = float(R.sum()) / denom if denom else 0.0
    z["rqa_det"] = _line_fraction(R, rqa_min_line, vertical=False)
    z["rqa_lam"] = _line_fraction(R, rqa_min_line, vertical=True)

    # Foote-novelty segmentation strength (mid kernel), pooled across scales for robustness
    novs = [foote_novelty(M, h) for h in foote_kernels if n >= 2 * h + 1]
    if novs:
        nov = np.mean(np.vstack(novs), axis=0)
        z["novelty_mean"] = float(nov.mean())
        z["novelty_peak"] = float(nov.max())
        z["n_segments"] = float(len(peak_pick(nov)) + 1)
    return z
