"""Aggregate every family into one feature row per document.

doc_features(E, sentences) -> flat dict (smoothness + SSM + nesting + baselines + length).
featurize(texts, encoder) -> (DataFrame, [E per kept doc], kept_indices) so callers can align
labels/scores and reuse the embeddings for the discrimination task (permute rows, no re-embed).

Column groups let the eval test incremental value: do the self-similarity families add over baselines?
"""
from __future__ import annotations

import numpy as np

from src.baselines.features import FEATURES as BASE_FEATS
from src.baselines.features import baseline_family
from src.embed.encode import embed_doc
from src.hier.features import FEATURES as HIER_FEATS
from src.hier.features import hier_family
from src.smooth.features import FEATURES as SMOOTH_FEATS
from src.smooth.features import smooth_family
from src.ssm.features import FEATURES as SSM_FEATS
from src.ssm.features import build_ssm, ssm_family

SMOOTH_COLS = list(SMOOTH_FEATS)
SSM_COLS = list(SSM_FEATS)
HIER_COLS = list(HIER_FEATS)
BASE_COLS = list(BASE_FEATS)
SELFSIM_COLS = SMOOTH_COLS + SSM_COLS + HIER_COLS          # the paper's three families
LENGTH_COLS = ["n_sent", "n_words"]


def doc_features(E: np.ndarray, sentences: list[str], cfg: dict) -> dict:
    sc = cfg["ssm"]
    M = build_ssm(E)
    row: dict = {}
    row.update(smooth_family(E))
    row.update(ssm_family(M, sc["max_lag_frac"], sc["rqa_threshold"],
                          sc["rqa_min_line"], tuple(sc["foote_kernels"])))
    row.update(hier_family(M, tuple(sc["foote_kernels"]), sc["max_lag_frac"]))
    row.update(baseline_family(sentences))
    row["n_sent"] = float(len(sentences))
    row["n_words"] = float(sum(len(s.split()) for s in sentences))
    return row


def featurize(texts, encoder, cfg: dict, desc: str = ""):
    """texts -> (DataFrame of features for kept docs, list of E arrays, kept indices)."""
    import pandas as pd
    from tqdm import tqdm

    ec = cfg["embed"]
    rows, embs, kept = [], [], []
    for i, t in enumerate(tqdm(texts, ncols=70, desc=desc)):
        E, sents = embed_doc(t, encoder, ec["max_sentences"], ec["min_sentences"])
        if E is None:
            continue
        rows.append(doc_features(E, sents, cfg))
        embs.append(E)
        kept.append(i)
    return pd.DataFrame(rows), embs, kept
