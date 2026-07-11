"""Loaders for external, independent benchmarks (no in-house data).

RQ2 (human vs LLM): HC3 (Guo et al. 2023) + MAGE (Li et al. 2024, incl. paraphrase attack).
RQ1 (human coherence): GCDC (Lai & Tetreault 2018, access-gated) primary; ASAP-AES holistic as a
meanwhile proxy; the permutation/discrimination task (built in src/eval/rq1.py) needs no labels.

HC3/MAGE/ASAP loaders are ported verbatim from the sister study surprisal-arc-nlp — "reuse the
tool, not the data."
"""
from __future__ import annotations

import glob
import json
import os
import random


# --------------------------------------------------------------------------- RQ2: human vs LLM
def load_hc3(config_name: str = "open_qa", n_per_class: int = 150,
             min_words: int = 40, seed: int = 42):
    """Return (texts, labels) with labels 0=human, 1=ChatGPT, balanced n_per_class each."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id="Hello-SimpleAI/HC3",
                           filename=f"{config_name}.jsonl", repo_type="dataset")
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)

    def ok(t) -> bool:
        return isinstance(t, str) and len(t.split()) >= min_words

    human: list[str] = []
    ai: list[str] = []
    for i in order:
        ex = rows[i]
        if len(human) < n_per_class:
            for a in (ex.get("human_answers") or []):
                if ok(a):
                    human.append(a.strip())
                    break
        if len(ai) < n_per_class:
            for a in (ex.get("chatgpt_answers") or []):
                if ok(a):
                    ai.append(a.strip())
                    break
        if len(human) >= n_per_class and len(ai) >= n_per_class:
            break

    texts = human + ai
    labels = [0] * len(human) + [1] * len(ai)
    return texts, labels


def load_mage_ood(min_words: int = 60, max_per_cell: int = 300, seed: int = 42):
    """MAGE GPT4 OOD pools for the paraphrase-attack arm (domain-matched, long-form).

    Returns {'human', 'ai_raw', 'ai_para', dom_*, 'domains'}. Uses only domains present in all
    three conditions so raw-vs-para is a clean controlled contrast.
    MAGE src = '<domain>_<source>' (e.g. cnn_human / cnn_gpt4 / cnn_gpt4_para).
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download

    pg = pd.read_csv(hf_hub_download("yaful/MAGE", "test_ood_set_gpt.csv", repo_type="dataset"))
    pp = pd.read_csv(hf_hub_download("yaful/MAGE", "test_ood_set_gpt_para.csv", repo_type="dataset"))

    def domain(s: str) -> str:
        return str(s).split("_")[0]

    human = pg[pg["src"].astype(str).str.endswith("_human")].copy()
    ai_raw = pg[pg["src"].astype(str).str.endswith("_gpt4")].copy()
    ai_para = pp[pp["src"].astype(str).str.endswith("_gpt4_para")].copy()
    for d in (human, ai_raw, ai_para):
        d["domain"] = d["src"].map(domain)

    doms = set(human["domain"]) & set(ai_raw["domain"]) & set(ai_para["domain"])

    def pick(df):
        sub = df[df["domain"].isin(doms)]
        rows = [(t, d) for t, d in zip(sub["text"].astype(str), sub["domain"])
                if len(t.split()) >= min_words]
        random.Random(seed).shuffle(rows)
        rows = rows[:max_per_cell]
        return [r[0] for r in rows], [r[1] for r in rows]

    h_t, h_d = pick(human)
    r_t, r_d = pick(ai_raw)
    p_t, p_d = pick(ai_para)
    return {"human": h_t, "ai_raw": r_t, "ai_para": p_t,
            "dom_human": h_d, "dom_ai_raw": r_d, "dom_ai_para": p_d,
            "domains": sorted(doms)}


# --------------------------------------------------------------------------- RQ1: coherence
def load_asap(sets=(1, 2, 8), n_per_set: int = 400, min_words: int = 120, seed: int = 42):
    """ASAP-AES essays with human holistic scores (RQ1 proxy until GCDC lands).

    Returns DataFrame [essay_set, text, score, wl]. Scales differ per set -> callers z-score
    within set. Holistic score is a weak coherence proxy (organization correlates with it).
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download

    p = hf_hub_download("TasfiaS/ASAP-AES", "training_set_rel3.tsv", repo_type="dataset")
    df = pd.read_csv(p, sep="\t", encoding="latin-1",
                     usecols=["essay_set", "essay", "domain1_score"])
    df = df.dropna(subset=["essay", "domain1_score"])
    df = df[df["essay_set"].isin(sets)].copy()
    df["text"] = df["essay"].astype(str)
    df["wl"] = df["text"].str.split().apply(len)
    df = df[df["wl"] >= min_words]

    parts = []
    for s in sets:
        sub = df[df["essay_set"] == s]
        if len(sub) > n_per_set:
            sub = sub.sample(n_per_set, random_state=seed)
        parts.append(sub)
    out = pd.concat(parts).rename(columns={"domain1_score": "score"})
    return out[["essay_set", "text", "score", "wl"]].reset_index(drop=True)


def load_gcdc(gcdc_dir: str = "data/raw/gcdc", domains=("Clinton", "Enron", "Yahoo", "Yelp")):
    """GCDC (Lai & Tetreault 2018) — PRIMARY human-coherence target, access-gated.

    Returns a DataFrame [domain, split, text, rating, label3] when the released CSVs are present
    in `gcdc_dir`, else None (so the pipeline runs on proxies until access is granted).

    Tolerant to column naming: text column among {text, sentence, document}; a continuous mean
    rating from {ratingA1..A3} or {expert*}; a 3-way label (1=low,2=med,3=high) from {labelA, label}.
    Drop the released files as {Domain}_train.csv / {Domain}_test.csv.
    """
    import numpy as np
    import pandas as pd

    files = sorted(glob.glob(os.path.join(gcdc_dir, "*.csv")))
    if not files:
        return None

    def col(df, *cands):
        low = {c.lower(): c for c in df.columns}
        for c in cands:
            if c in low:
                return low[c]
        return None

    frames = []
    for fp in files:
        base = os.path.basename(fp)
        dom = base.split("_")[0]
        if domains and dom not in domains:
            continue
        split = "test" if "test" in base.lower() else "train"
        df = pd.read_csv(fp)
        tcol = col(df, "text", "sentence", "document", "body")
        if tcol is None:
            continue
        rate_cols = [col(df, f"ratinga{i}") for i in (1, 2, 3)]
        rate_cols = [c for c in rate_cols if c]
        if rate_cols:
            rating = df[rate_cols].mean(axis=1)
        else:
            ec = col(df, "expert", "mean_rating", "rating")
            rating = df[ec] if ec else np.nan
        lcol = col(df, "labela", "label", "gold")
        label3 = df[lcol] if lcol else np.nan
        frames.append(pd.DataFrame({"domain": dom, "split": split,
                                    "text": df[tcol].astype(str),
                                    "rating": rating, "label3": label3}))
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    out["wl"] = out["text"].str.split().apply(len)
    return out
