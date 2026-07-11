"""RQ2 — do human and LLM texts diverge on the self-similarity signatures?

HC3 (short) + MAGE (long, with a paraphrase/humanization attack). Per feature-group CV-AUC, plus
per-signal Cohen's d (human vs LLM) to read the *direction* of any gap — e.g. is machine text
over-coherent (too self-similar / too smooth)? — and whether the gap survives paraphrase, the
analogue of surprisal-arc's "does burstiness survive the attack?" robustness arm.
"""
from __future__ import annotations

import numpy as np

from src.data.load_data import load_hc3, load_mage_ood
from src.eval.common import cohens_d, group_aucs
from src.features import BASE_COLS, HIER_COLS, SELFSIM_COLS, SMOOTH_COLS, SSM_COLS, featurize

GROUPS = {"baseline": BASE_COLS, "smooth": SMOOTH_COLS, "ssm": SSM_COLS,
          "hier": HIER_COLS, "selfsim": SELFSIM_COLS, "all": BASE_COLS + SELFSIM_COLS}
D_SCALARS = ["adj_sim", "curvature", "recur_lag2plus", "offdiag_mean", "rqa_det",
             "hier_contrast", "self_affinity", "lexical_cohesion"]


def _d_scalars(df, y) -> dict:
    y = np.asarray(y)
    out = {}
    for c in D_SCALARS:
        if c in df.columns:
            out[c] = cohens_d(df[c].to_numpy(float)[y == 1], df[c].to_numpy(float)[y == 0])  # AI - human
    return out


def run_rq2(encoder, cfg) -> dict:
    import pandas as pd
    rc, folds, seed = cfg["rq2"], cfg["eval"]["cv_folds"], cfg["eval"]["seed"]
    res = {}

    # HC3 — human vs ChatGPT (reddit_eli5: multi-sentence answers)
    texts, labels = load_hc3(rc["hc3_config"], rc["hc3_n_per_class"], rc["min_words"], seed)
    df, _, kept = featurize(texts, encoder, cfg, "RQ2 hc3")
    y = np.array([labels[i] for i in kept])
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    if min(n0, n1) < folds:
        res["hc3"] = {"n": [n0, n1],
                      "note": "too few multi-sentence docs per class for this method (short-answer regime)"}
    else:
        res["hc3"] = {"n": [n0, n1], "auc": group_aucs(df, GROUPS, y, folds, seed),
                      "cohens_d_ai_minus_human": _d_scalars(df, y)}

    # MAGE — long-form, raw + paraphrase attack (human is the shared negative class)
    pools = load_mage_ood(rc["mage_min_words"], rc["mage_max_per_cell"], seed)
    dfh, _, _ = featurize(pools["human"], encoder, cfg, "RQ2 human")
    dfr, _, _ = featurize(pools["ai_raw"], encoder, cfg, "RQ2 raw")
    dfp, _, _ = featurize(pools["ai_para"], encoder, cfg, "RQ2 para")

    def cond(dfx):
        d = pd.concat([dfh, dfx], ignore_index=True)
        yy = np.array([0] * len(dfh) + [1] * len(dfx))
        return {"n": [len(dfh), len(dfx)], "auc": group_aucs(d, GROUPS, yy, folds, seed),
                "cohens_d_ai_minus_human": _d_scalars(d, yy)}

    res["mage_raw"] = cond(dfr)
    res["mage_para"] = cond(dfp)
    res["mage_domains"] = pools["domains"]
    return res
