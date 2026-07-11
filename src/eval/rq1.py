"""RQ1 — does the self-similarity geometry predict human coherence judgments?

Three evidence streams, weakest-assumption first:
  - discrimination (no labels): does each signal rank a coherent original above a sentence-shuffled
    version of itself? `offdiag_mean` is a permutation-invariant control (must land at strength 0).
  - ASAP proxy (human holistic scores): Spearman + incremental nested-F/ΔCV-R² of the self-similarity
    families over the baseline block — meanwhile, until GCDC access lands.
  - GCDC (human coherence ratings): the primary target; auto-runs when the data is present.
"""
from __future__ import annotations

import numpy as np

from src.baselines.features import _content_per_sentence
from src.data.load_data import load_asap, load_gcdc
from src.embed.encode import embed_doc
from src.eval.common import incremental_r2, spearman_cols
from src.features import BASE_COLS, LENGTH_COLS, SELFSIM_COLS, featurize
from src.hier.features import hier_family
from src.smooth.features import smooth_family
from src.ssm.features import build_ssm, ssm_family

KEY_SCALARS = ["adj_sim", "curvature", "recur_lag2plus", "hier_contrast",
               "lexical_cohesion", "offdiag_mean"]  # offdiag_mean = permutation-invariant control
RATING_SCALARS = ["adj_sim", "curvature", "recur_lag2plus", "lag_decay", "hier_contrast",
                  "hier_persistence", "self_affinity", "lexical_cohesion", "entity_graph_adj"]


def _scalars(E, content, cfg) -> dict:
    sc = cfg["ssm"]
    M = build_ssm(E)
    s = smooth_family(E)
    b = ssm_family(M, sc["max_lag_frac"], sc["rqa_threshold"], sc["rqa_min_line"],
                   tuple(sc["foote_kernels"]))
    h = hier_family(M, tuple(sc["foote_kernels"]), sc["max_lag_frac"])
    jac = []
    for a, c in zip(content[:-1], content[1:]):
        u = a | c
        jac.append(len(a & c) / len(u) if u else 0.0)
    return {"adj_sim": s["adj_sim"], "curvature": s["curvature"],
            "recur_lag2plus": b["recur_lag2plus"], "hier_contrast": h["hier_contrast"],
            "lexical_cohesion": float(np.mean(jac)) if jac else 0.0, "offdiag_mean": b["offdiag_mean"]}


def _embed_keep(texts, encoder, cfg, limit, seed):
    import random
    ec = cfg["embed"]
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    out = []
    for i in order:
        E, sents = embed_doc(texts[i], encoder, ec["max_sentences"], ec["min_sentences"])
        if E is not None:
            out.append((E, sents))
        if len(out) >= limit:
            break
    return out


def discrimination(docs, cfg) -> dict:
    """Per-scalar fraction(original ranked above a random permutation) + |strength| from 0.5."""
    rng = np.random.default_rng(cfg["rq1"]["seed"])
    P = cfg["rq1"]["discrimination_perms"]
    wins = {k: [] for k in KEY_SCALARS}
    for E, sents in docs:
        content = _content_per_sentence(sents)
        s0 = _scalars(E, content, cfg)
        n = len(E)
        for _ in range(P):
            perm = rng.permutation(n)
            sp = _scalars(E[perm], [content[k] for k in perm], cfg)
            for k in KEY_SCALARS:
                wins[k].append(1.0 if s0[k] > sp[k] else (0.5 if s0[k] == sp[k] else 0.0))
    out = {}
    for k in KEY_SCALARS:
        acc = float(np.mean(wins[k])) if wins[k] else 0.5
        out[k] = {"orig_gt_perm": round(acc, 3), "strength": round(abs(acc - 0.5), 3)}
    return out


def _proxy_block(df, target, cfg) -> dict:
    folds, seed = cfg["eval"]["cv_folds"], cfg["eval"]["seed"]
    return {"spearman": spearman_cols(df, RATING_SCALARS, target),
            "incremental_selfsim_over_baseline":
                incremental_r2(df, LENGTH_COLS + BASE_COLS, SELFSIM_COLS, target, folds, seed),
            "incremental_selfsim_over_length_only":
                incremental_r2(df, LENGTH_COLS, SELFSIM_COLS, target, folds, seed)}


def run_rq1(encoder, cfg) -> dict:
    res = {}
    rc = cfg["rq1"]
    asap = load_asap(tuple(rc["asap_sets"]), rc["asap_n_per_set"], rc["min_words"], rc["seed"])

    docs = _embed_keep(asap["text"].tolist(), encoder, cfg, limit=250, seed=rc["seed"])
    res["discrimination"] = {"n_docs": len(docs), "perms": rc["discrimination_perms"],
                             "scalars": discrimination(docs, cfg)}

    df, _, kept = featurize(asap["text"].tolist(), encoder, cfg, "RQ1 asap")
    sub = asap.iloc[kept].reset_index(drop=True)
    sub["score_z"] = sub.groupby("essay_set")["score"].transform(
        lambda x: (x - x.mean()) / (x.std() or 1.0))
    res["asap_proxy"] = {"n": int(len(df)), **_proxy_block(df, sub["score_z"].to_numpy(float), cfg)}

    g = load_gcdc(cfg["gcdc"]["dir"], tuple(cfg["gcdc"]["domains"]))
    if g is None:
        res["gcdc"] = "not_available (access request pending)"
    else:
        gdf, _, gkept = featurize(g["text"].tolist(), encoder, cfg, "RQ1 gcdc")
        gsub = g.iloc[gkept].reset_index(drop=True)
        block = {"n": int(len(gdf))}
        if gsub["rating"].notna().any():
            r = gsub["rating"].to_numpy(float)
            block["rating"] = _proxy_block(gdf, r, cfg)
        if gsub["label3"].notna().any():
            from src.eval.common import group_aucs
            y = (gsub["label3"].to_numpy(float) >= gsub["label3"].astype(float).median()).astype(int)
            block["highlow_auc"] = group_aucs(
                gdf, {"baseline": BASE_COLS, "selfsim": SELFSIM_COLS,
                      "all": BASE_COLS + SELFSIM_COLS}, y, cfg["eval"]["cv_folds"], cfg["eval"]["seed"])
        res["gcdc"] = block
    return res
