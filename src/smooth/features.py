"""Family A — trajectory smoothness (local coherence).

The sequence of sentence embeddings e_1..e_n is a path through semantic space. A coherent text
moves smoothly (small, consistent steps); an incoherent one lurches (abrupt topic jumps). These
are the geometric analogue of surprisal-arc's level/variance baselines, on the embedding path.

`adj_sim` (mean adjacent cosine) is also the classic embedding-coherence baseline, so it doubles
as a baseline; the geometric novelty here is curvature (2nd differences) and path (in)efficiency.
"""
from __future__ import annotations

import numpy as np

FEATURES = ["adj_sim", "adj_sim_min", "step_var", "curvature", "path_ineff"]


def smooth_family(E: np.ndarray) -> dict:
    """E: (n, d) unit-normalized sentence embeddings -> trajectory-smoothness features."""
    z = {k: 0.0 for k in FEATURES}
    if E is None or len(E) < 2:
        return z
    n = len(E)
    adj = np.sum(E[:-1] * E[1:], axis=1)            # cosine (unit-norm rows)
    adj = np.clip(adj, -1.0, 1.0)
    z["adj_sim"] = float(adj.mean())                # mean local continuity
    z["adj_sim_min"] = float(adj.min())             # worst single jump (sharpest topic break)
    z["step_var"] = float(np.var(1.0 - adj))        # jumpiness of step sizes

    steps = np.linalg.norm(E[1:] - E[:-1], axis=1)  # chord lengths along the path
    path_len = float(steps.sum())
    net = float(np.linalg.norm(E[-1] - E[0]))
    z["path_ineff"] = path_len / net if net > 1e-8 else float(n)  # >1 = wandering vs directed

    if n >= 3:
        accel = E[2:] - 2.0 * E[1:-1] + E[:-2]      # discrete 2nd derivative of the path
        z["curvature"] = float(np.mean(np.linalg.norm(accel, axis=1)))
    return z
