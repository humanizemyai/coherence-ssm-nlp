"""Family C — hierarchical nesting (discourse structure, embedding-only).

The "elegant maybe-null" family (the analogue of surprisal-arc's arc-shape). Coherent writing is
organized at multiple scales: sentences -> paragraphs -> sections. We read that hierarchy directly
off the SSM by segmenting at multiple Foote-kernel widths and asking three things:
  - is there block structure at each scale? (block contrast: within- minus between-segment similarity)
  - is that structure *scale-invariant* / self-similar? (persistence of contrast across scales)
  - do coarse boundaries nest inside fine ones? (boundary containment)
plus a long-range-dependence exponent (how similarity decays with sentence distance).

Primary, embedding-only and reproducible; an RST-parser variant is kept separate for robustness.
"""
from __future__ import annotations

import numpy as np

from src.ssm.features import foote_novelty, peak_pick

FEATURES = ["hier_contrast", "hier_persistence", "boundary_nesting", "self_affinity"]


def _bounds(M: np.ndarray, half: int) -> list[int]:
    n = M.shape[0]
    if n < 2 * half + 1:
        return [0, n]
    peaks = peak_pick(foote_novelty(M, half))
    return [0] + peaks + [n]


def _block_contrast(M: np.ndarray, bounds: list[int]) -> float:
    """Mean within-segment similarity minus mean between-segment similarity (upper triangle)."""
    n = M.shape[0]
    seg = np.zeros(n, dtype=int)
    for s, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        seg[a:b] = s
    iu = np.triu_indices(n, k=1)
    same = seg[iu[0]] == seg[iu[1]]
    if same.sum() == 0 or (~same).sum() == 0:
        return 0.0
    return float(M[iu][same].mean() - M[iu][~same].mean())


def _boundary_nesting(coarse: list[int], fine: list[int], tol: int = 3) -> float:
    """Fraction of interior coarse boundaries that align (within tol) with a fine boundary."""
    c = [b for b in coarse if b not in (0,) and b != coarse[-1]]
    f = [b for b in fine if b not in (0,) and b != fine[-1]]
    if not c:
        return 0.0
    if not f:
        return 0.0
    hit = sum(1 for b in c if min(abs(b - g) for g in f) <= tol)
    return hit / len(c)


def hier_family(M: np.ndarray, foote_kernels=(4, 8, 16), max_lag_frac: float = 0.5) -> dict:
    """SSM M -> hierarchical-nesting features (family C)."""
    z = {k: 0.0 for k in FEATURES}
    n = M.shape[0]
    if n < 6:
        return z

    usable = [h for h in sorted(foote_kernels) if n >= 2 * h + 1]
    if usable:
        bounds_by_scale = {h: _bounds(M, h) for h in usable}
        contrasts = [_block_contrast(M, bounds_by_scale[h]) for h in usable]
        z["hier_contrast"] = float(np.mean(contrasts))
        mx = max(contrasts) if contrasts else 0.0
        # scale-invariance of block structure: 1 = structure equally strong at every scale (self-similar)
        z["hier_persistence"] = float(min(contrasts) / mx) if mx > 1e-8 else 0.0
        # nesting: do coarse boundaries sit inside the finer segmentation?
        nests = []
        for coarse_h, fine_h in zip(usable[1:], usable[:-1]):     # (larger half = coarser)
            nests.append(_boundary_nesting(bounds_by_scale[coarse_h], bounds_by_scale[fine_h]))
        if nests:
            z["boundary_nesting"] = float(np.mean(nests))

    # long-range dependence: log-log slope of mean similarity vs sentence distance
    max_lag = max(2, int(n * max_lag_frac))
    lags = np.arange(1, min(max_lag, n - 1) + 1)
    sims = np.array([float(np.mean(np.diagonal(M, offset=int(k)))) for k in lags])
    pos = sims > 1e-6
    if pos.sum() >= 3:
        z["self_affinity"] = float(np.polyfit(np.log(lags[pos]), np.log(sims[pos]), 1)[0])
    return z
