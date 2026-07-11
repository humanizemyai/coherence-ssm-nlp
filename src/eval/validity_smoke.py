"""Phase-1 validity gate (small, fast — run before trusting the full pipeline).

(1) Renders an SSM heatmap of a coherent document vs a sentence-shuffled copy -> figures/validity_ssm.png.
    A coherent text should show a brighter diagonal / block structure than its shuffle.
(2) Runs the discrimination task on a small ASAP sample and prints per-scalar strength.
    GATE: at least one order-sensitive signal beats the permutation-invariant control
    (offdiag_mean, which must sit at strength ~0), confirming the harness measures real structure.

Run: .venv/bin/python src/eval/validity_smoke.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.data.load_data import load_asap  # noqa: E402
from src.embed.encode import embed_doc, load_encoder  # noqa: E402
from src.eval.rq1 import _embed_keep, discrimination  # noqa: E402
from src.ssm.features import build_ssm  # noqa: E402


def _heatmap(E, seed, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(E))
    M0, M1 = build_ssm(E), build_ssm(E[perm])
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.3))
    for a, M, t in [(ax[0], M0, "coherent (original order)"), (ax[1], M1, "shuffled sentences")]:
        im = a.imshow(M, cmap="magma", vmin=-0.1, vmax=1.0)
        a.set_title(t)
        a.set_xlabel("sentence j")
        a.set_ylabel("sentence i")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="cosine self-similarity")
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    print("   heatmap ->", path)


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "config.yaml")))
    enc_name = os.environ.get("ENC", cfg["embed"]["encoders"][0])
    print(f"[1/3] loading encoder {enc_name} ...")
    encoder, dev = load_encoder(enc_name, cfg["embed"]["device"])
    print(f"      device = {dev}")

    print("[2/3] SSM heatmap (longest of a few ASAP essays) ...")
    asap = load_asap(tuple(cfg["rq1"]["asap_sets"]), 20, cfg["rq1"]["min_words"], cfg["rq1"]["seed"])
    best = None
    for t in asap["text"].tolist()[:20]:
        E, _ = embed_doc(t, encoder, cfg["embed"]["max_sentences"], cfg["embed"]["min_sentences"])
        if E is not None and (best is None or len(E) > len(best)):
            best = E
    if best is not None:
        _heatmap(best, cfg["rq1"]["seed"], os.path.join(ROOT, "figures", "validity_ssm.png"))

    print("[3/3] discrimination on 30 ASAP essays ...")
    docs = _embed_keep(asap["text"].tolist(), encoder, cfg, limit=30, seed=cfg["rq1"]["seed"])
    sc = discrimination(docs, cfg)
    for k, v in sc.items():
        print(f"      {k:16s} orig>perm={v['orig_gt_perm']:.3f}  strength={v['strength']:.3f}")

    ctrl = sc["offdiag_mean"]["strength"]
    best_sig = max(sc[k]["strength"] for k in sc if k != "offdiag_mean")
    ok = best_sig > 0.1 and ctrl < 0.05
    print(f"\n[GATE] best order-sensitive strength={best_sig:.3f}, control strength={ctrl:.3f} -> "
          f"{'PASS' if ok else 'CHECK'}")


if __name__ == "__main__":
    main()
