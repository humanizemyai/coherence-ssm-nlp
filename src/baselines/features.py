"""Baseline coherence metrics to beat (RQ1).

- lexical cohesion: content-word overlap between adjacent sentences (classic lexical-chain proxy).
- entity graph (Guinaudeau & Strube 2013): sentences sharing entities -> projection-graph density.
- entity grid (Barzilay & Lapata 2008, simplified): entity presence/absence transition distribution
  (no syntactic S/O/X roles — a deliberately light, dependency-free approximation).

The paper's claim is incremental: do the self-similarity families add information *over* these?
Entities are noun tokens (Porter-stemmed, no extra downloads); POS via nltk's perceptron tagger.
"""
from __future__ import annotations

import numpy as np

FEATURES = ["lexical_cohesion", "entity_graph_adj", "entity_graph_density",
            "eg_pp", "eg_pa", "eg_ap", "eg_aa"]

_NLTK_READY = False


def _ensure_nltk() -> None:
    global _NLTK_READY
    if _NLTK_READY:
        return
    import nltk
    for path, pkg in [("tokenizers/punkt", "punkt"), ("tokenizers/punkt_tab", "punkt_tab"),
                      ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
                      ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng")]:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass
    _NLTK_READY = True


def _nouns_per_sentence(sentences: list[str]) -> list[set]:
    """Stemmed noun tokens per sentence (entities for the grid/graph baselines)."""
    from nltk import pos_tag, word_tokenize
    from nltk.stem import PorterStemmer
    _ensure_nltk()
    ps = PorterStemmer()
    out = []
    for s in sentences:
        try:
            tags = pos_tag(word_tokenize(s))
        except Exception:
            tags = [(w, "NN") for w in s.split()]
        nouns = {ps.stem(w.lower()) for w, t in tags if t.startswith("NN") and w.isalpha() and len(w) > 2}
        out.append(nouns)
    return out


def _content_per_sentence(sentences: list[str]) -> list[set]:
    from nltk import pos_tag, word_tokenize
    from nltk.stem import PorterStemmer
    _ensure_nltk()
    ps = PorterStemmer()
    out = []
    keep = ("NN", "VB", "JJ", "RB")
    for s in sentences:
        try:
            tags = pos_tag(word_tokenize(s))
        except Exception:
            tags = [(w, "NN") for w in s.split()]
        toks = {ps.stem(w.lower()) for w, t in tags if t[:2] in keep and w.isalpha() and len(w) > 2}
        out.append(toks)
    return out


def baseline_family(sentences: list[str]) -> dict:
    """Sentence list -> baseline coherence features."""
    z = {k: 0.0 for k in FEATURES}
    n = len(sentences)
    if n < 2:
        return z

    # lexical cohesion: mean Jaccard overlap of content words between adjacent sentences
    content = _content_per_sentence(sentences)
    jac = []
    for a, b in zip(content[:-1], content[1:]):
        u = a | b
        jac.append(len(a & b) / len(u) if u else 0.0)
    z["lexical_cohesion"] = float(np.mean(jac)) if jac else 0.0

    # entity graph (Guinaudeau & Strube): shared-entity counts across sentence pairs
    ents = _nouns_per_sentence(sentences)
    adj_shared = [len(a & b) for a, b in zip(ents[:-1], ents[1:])]
    z["entity_graph_adj"] = float(np.mean(adj_shared)) if adj_shared else 0.0
    all_shared = [len(ents[i] & ents[j]) for i in range(n) for j in range(i + 1, n)]
    z["entity_graph_density"] = float(np.mean(all_shared)) if all_shared else 0.0

    # entity grid (simplified): presence/absence transition distribution over adjacent sentences
    vocab = sorted(set().union(*ents)) if any(ents) else []
    if vocab:
        grid = np.array([[1 if e in ents[i] else 0 for e in vocab] for i in range(n)])
        trans = np.zeros(4)  # pp, pa, ap, aa
        for col in grid.T:
            for a, b in zip(col[:-1], col[1:]):
                trans[(0 if a else 2) + (0 if b else 1)] += 1
        tot = trans.sum()
        if tot:
            z["eg_pp"], z["eg_pa"], z["eg_ap"], z["eg_aa"] = (trans / tot).tolist()
    return z
