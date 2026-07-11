"""Sentence segmentation + sentence embeddings from an open encoder.

The semantic analogue of surprisal-arc's per-token surprisal extractor: there each text became a
1-D surprisal sequence; here each text becomes a sequence of unit-normalized sentence embeddings
e_1..e_n in R^d. Everything downstream (smoothness, SSM, nesting) is computed from that sequence.

Open encoders only (sentence-transformers) — reproducible, and deliberately separate from any
production embedding stack.
"""
from __future__ import annotations

import numpy as np

_NLTK_READY = False


def _ensure_nltk() -> None:
    global _NLTK_READY
    if _NLTK_READY:
        return
    import nltk
    for pkg in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass
    _NLTK_READY = True


def split_sentences(text: str) -> list[str]:
    """Punkt sentence segmentation, with a regex fallback if nltk is unavailable."""
    text = (text or "").strip()
    if not text:
        return []
    try:
        _ensure_nltk()
        from nltk.tokenize import sent_tokenize
        sents = sent_tokenize(text)
    except Exception:
        import re
        sents = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sents if s and s.strip()]


def pick_device(pref: str = "auto") -> str:
    import torch
    if pref and pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_encoder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 device: str = "auto"):
    """Return (encoder, device). Encoder is a sentence-transformers SentenceTransformer."""
    from sentence_transformers import SentenceTransformer
    dev = pick_device(device)
    enc = SentenceTransformer(model_name, device=dev)
    return enc, dev


def embed_doc(text: str, encoder, max_sentences: int = 200,
              min_sentences: int = 5) -> tuple[np.ndarray | None, list[str]]:
    """Text -> (E, sentences). E is (n, d) unit-normalized sentence embeddings.

    Returns (None, sentences) when the doc has fewer than `min_sentences` sentences (too short
    for trajectory / SSM statistics). Long docs are truncated to `max_sentences`.
    """
    sents = split_sentences(text)
    if len(sents) < min_sentences:
        return None, sents
    sents = sents[:max_sentences]
    E = encoder.encode(sents, normalize_embeddings=True, show_progress_bar=False,
                       convert_to_numpy=True)
    return np.asarray(E, dtype=np.float64), sents


def embed_sentences(sents: list[str], encoder) -> np.ndarray:
    """Embed an already-split sentence list -> (n, d) unit-normalized."""
    if not sents:
        return np.zeros((0, 1))
    E = encoder.encode(sents, normalize_embeddings=True, show_progress_bar=False,
                       convert_to_numpy=True)
    return np.asarray(E, dtype=np.float64)
