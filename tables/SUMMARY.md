# Results ledger — Coherence as Self-Similarity

Primary encoder: `all-MiniLM-L6-v2` (mps). Robustness encoder: `thenlper/gte-base`.
Numbers are 5-fold unless noted. Source JSON: `tables/results_<encoder>.json`.

## TL;DR
- **Coherence has a measurable self-similarity geometry.** It encodes sentence order (discrimination),
  correlates with human essay quality via hierarchical block contrast, and adds a small significant
  increment over entity-grid/lexical baselines.
- **Machine text is OVER-coherent.** On human-vs-LLM it is *more* self-similar than human writing —
  higher motif recurrence, higher global similarity, smoother trajectory, lower curvature — and the
  self-similarity geometry separates human/LLM **better than the lexical/entity baselines**.
- **The signal survives paraphrase.** A humanization/paraphrase attack barely dents it (the coherence
  analogue of burstiness-robustness in the sister study *There Is No Aesthetic Surprisal Arc*).

## RQ1 — discrimination (250 ASAP essays, 20 perms/doc) [primary]
P(original ranked more coherent than a random permutation) and strength |P−0.5|:

| signal | P(orig>perm) | strength |
|---|---|---|
| adjacent similarity | 0.90 | 0.40 |
| curvature (coherent = lower) | 0.13 | 0.37 |
| hierarchical block contrast | 0.85 | 0.35 |
| lexical cohesion (baseline) | 0.80 | 0.30 |
| motif recurrence (lag≥2) | 0.29 | 0.21 |
| **off-diag mean (invariant CONTROL)** | **0.50** | **0.003** |

Control at 0.003 → harness measures real order structure, not an artifact.

## RQ1 — human quality (ASAP holistic, n=1186) [primary; GCDC pending]
- Spearman (top): hierarchical contrast **+0.255**, lag-decay +0.197, lexical cohesion −0.249,
  entity-graph −0.181, motif recurrence −0.177, curvature +0.101, adjacent sim −0.099.
- Self-similarity incremental over **length only**: ΔCV-R² **+0.0625**, F=6.95, p≈9e-18.
- Self-similarity incremental over **full baseline** (length+entity-grid+entity-graph+lexical):
  ΔCV-R² **+0.0042**, nested-F p=**0.012** (small but significant).

## RQ2 — human vs LLM, ROC-AUC by family [primary]

| family | HC3 reddit_eli5 (84 vs 130) | MAGE raw (254 vs 278) | MAGE para (254 vs 286) |
|---|---|---|---|
| baseline (entity grid+graph+lexical) | 0.892 | 0.758 | 0.736 |
| trajectory smoothness | 0.896 | 0.700 | 0.700 |
| **semantic self-similarity (SSM)** | **0.930** | **0.826** | **0.784** |
| hierarchical nesting | 0.658 | 0.706 | 0.663 |
| **all self-similarity** | **0.945** | **0.831** | **0.799** |
| everything | 0.942 | 0.868 | 0.843 |

Self-similarity > baseline on every source; paraphrase costs the self-similarity detector only
0.831→0.799 (MAGE) vs baseline 0.758→0.736.

## RQ2 — over-coherence direction (Cohen's d, LLM − human) [primary]

| signal | HC3 | MAGE raw |
|---|---|---|
| motif recurrence (lag≥2) | +1.86 | +0.80 |
| off-diagonal mean | +1.87 | +0.79 |
| adjacent similarity | +1.71 | +0.53 |
| RQA determinism | +1.28 | +0.59 |
| curvature | −1.52 | −0.42 |
| hierarchical contrast | −0.51 | −0.27 |

LLM text is uniformly *more* self-similar / smoother (positive recurrence+smoothness, negative curvature).

## Robustness — second encoder (`gte-base`, 768-d)
Every qualitative result reproduces:
- Discrimination control strength **0.003** (identical); adj_sim 0.41, hier_contrast 0.36.
- ASAP: hier_contrast ρ **+0.275**; self-similarity increment over full baseline ΔCV-R² **+0.005**, p=0.0001.
- RQ2 self-similarity vs baseline AUC: HC3 **0.947 vs 0.892**, MAGE raw **0.818 vs 0.758**, MAGE para **0.773 vs 0.736**.
- Over-coherence direction unchanged (MAGE recurrence d +0.64, curvature −0.28).
→ encoder-robust.

## Reproduce
```
ENC=sentence-transformers/all-MiniLM-L6-v2 .venv/bin/python src/run_all.py
ENC=thenlper/gte-base                       .venv/bin/python src/run_all.py
.venv/bin/python src/viz/figures.py tables/results_sentence-transformers_all-MiniLM-L6-v2.json
```
