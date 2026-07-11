# Coherence as Self-Similarity — computational-linguistics study

**Question.** Great music is often described as *harmony* — recurring motifs, smooth motion, nested
structure. Does written **coherence** work the same way, and can we measure it as **self-similarity**
in a text's semantic trajectory? We operationalize coherence as three geometric signals on the
sequence of sentence embeddings and test (RQ1) whether they predict **human coherence judgments**
better than existing metrics, and (RQ2) whether **human and LLM** text diverge on these signatures.

Research by **Fırat Mıhcı**. Independent public benchmarks only (no in-house data). Sister study to
[`surprisal-arc-nlp`](https://github.com/humanizemyai/surprisal-arc-nlp) — that paper tested the
*surprisal* curve's geometry (null); this one tests the *semantic* trajectory's self-similarity.
Full write-up in [`paper/paper.md`](paper/paper.md); results ledger in [`tables/SUMMARY.md`](tables/SUMMARY.md).

## What we measure (three families on sentence embeddings `e_1…e_n`)
- **(A) Trajectory smoothness** — `adj_sim`, step variance, **curvature** (2nd differences), path
  efficiency. Penalizes abrupt topic jumps (local coherence).
- **(B) Semantic self-similarity** — the SSM `M[i,j]=cos(e_i,e_j)`: off-diagonal recurrence at lag≥2
  (motif return), lag-autocorrelation decay, RQA (recurrence-rate / determinism / laminarity), and
  Foote-kernel novelty (segmentation).
- **(C) Hierarchical nesting** — multi-scale Foote segmentation (sentence→paragraph→section); how
  segments nest (self-affinity of the SSM). Embedding-only; an optional RST-parser variant for robustness.

## Data (external, independent)
- **GCDC** (Lai & Tetreault 2018) — human low/med/high coherence, 4 domains. *Access-gated; primary RQ1 target when granted.*
- **ASAP-AES** (Hewlett) — essays with human holistic scores (RQ1 proxy meanwhile).
- **Permutation / discrimination** — original vs shuffled sentence order (RQ1, no labels needed).
- **HC3** (Guo et al. 2023) + **MAGE** (Li et al. 2024, incl. paraphrase attack) — human vs LLM (RQ2).

## Reproduce
```bash
uv venv --python 3.12 && uv pip install -r requirements.txt
# canonical driver — all experiments for one sentence encoder:
ENC=sentence-transformers/all-MiniLM-L6-v2 .venv/bin/python src/run_all.py   # -> tables/results_*.json
ENC=thenlper/gte-base                       .venv/bin/python src/run_all.py   # robustness
# validity smoke (SSM heatmap + discrimination sanity gate):
.venv/bin/python src/eval/validity_smoke.py
```

## Layout
`config/` params · `src/{data,embed,smooth,ssm,hier,baselines,eval,run_all.py}` pipeline ·
`tables/` results + findings · `figures/` · `paper/` preprint
