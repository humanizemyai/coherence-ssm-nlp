"""Publication figures from a results JSON (tables/results_<encoder>.json).

  fig_discrimination.png — per-signal discrimination strength (control highlighted)
  fig_rq2_auc.png        — feature-group ROC-AUC for HC3 / MAGE-raw / MAGE-para
  fig_rq2_cohensd.png    — Cohen's d (LLM − human) per signal; sign = over/under-coherent

Usage: .venv/bin/python src/viz/figures.py tables/results_sentence-transformers_all-MiniLM-L6-v2.json
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIGDIR = os.path.join(ROOT, "figures")

GREEN, MAGENTA, PURPLE, SKY, GRAY = "#1B9E4B", "#EC4899", "#A855F7", "#60A5FA", "#9CA3AF"
FAMILY_COLOR = {  # signal -> family color
    "adj_sim": SKY, "curvature": SKY, "step_var": SKY, "path_ineff": SKY, "adj_sim_min": SKY,
    "recur_lag2plus": PURPLE, "lag_decay": PURPLE, "rqa_det": PURPLE, "self_affinity": GREEN,
    "hier_contrast": GREEN, "lexical_cohesion": GRAY, "offdiag_mean": "#111111",
}


def fig_discrimination(res):
    sc = res["rq1"]["discrimination"]["scalars"]
    names = list(sc.keys())
    strengths = [sc[n]["strength"] for n in names]
    colors = [FAMILY_COLOR.get(n, GRAY) for n in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, strengths, color=colors)
    ax.set_ylabel("discrimination strength  |P(orig>perm) − 0.5|")
    ax.set_title("RQ1 — sentence-order discrimination (offdiag_mean = invariant control)")
    ax.tick_params(axis="x", rotation=25)
    ax.axhline(0, color="#888", lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig_discrimination.png"), dpi=140)
    print("   -> fig_discrimination.png")


def fig_rq2_auc(res):
    conds = [("HC3", res["rq2"].get("hc3")), ("MAGE raw", res["rq2"].get("mage_raw")),
             ("MAGE para", res["rq2"].get("mage_para"))]
    conds = [(n, c) for n, c in conds if c]
    groups = ["baseline", "smooth", "ssm", "hier", "selfsim", "all"]
    fig, ax = plt.subplots(figsize=(9, 4.3))
    w = 0.26
    x = np.arange(len(groups))
    for i, (name, c) in enumerate(conds):
        auc = c["auc"]
        vals = [auc.get(g, np.nan) for g in groups]
        ax.bar(x + (i - 1) * w, vals, w, label=name,
               color=[GREEN, MAGENTA, SKY][i % 3])
    ax.axhline(0.5, color="#888", lw=0.8, ls="--", label="chance")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("ROC-AUC (5-fold)")
    ax.set_title("RQ2 — human-vs-LLM separability by feature family")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig_rq2_auc.png"), dpi=140)
    print("   -> fig_rq2_auc.png")


def fig_rq2_cohensd(res):
    d = res["rq2"].get("hc3", {}).get("cohens_d_ai_minus_human", {})
    if not d:
        return
    names = list(d.keys())
    vals = [d[n] for n in names]
    colors = [MAGENTA if v > 0 else GREEN for v in vals]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(names, vals, color=colors)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("Cohen's d  (LLM − human)   →  magenta: higher in LLM")
    ax.set_title("RQ2 — directional gap per signal (HC3)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig_rq2_cohensd.png"), dpi=140)
    print("   -> fig_rq2_cohensd.png")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if not path:
        cands = [f for f in os.listdir(os.path.join(ROOT, "tables")) if f.startswith("results_")]
        path = os.path.join(ROOT, "tables", sorted(cands)[0])
    res = json.load(open(path))
    os.makedirs(FIGDIR, exist_ok=True)
    print("figures from", os.path.basename(path))
    fig_discrimination(res)
    fig_rq2_auc(res)
    fig_rq2_cohensd(res)


if __name__ == "__main__":
    main()
