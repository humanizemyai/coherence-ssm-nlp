# Coherence as Self-Similarity: The Semantic Trajectory of Text, Human Coherence Judgments, and an Over-Coherence Signature in Machine Writing

**Fırat Mıhcı**¹

¹ Independent researcher (computational linguistics). Correspondence: hello@humanizemy.ai

*Preprint — June 2026. Prepared for public dissemination via ResearchGate.*

---

## Abstract

A long-standing analogy treats good writing like good music — *harmony*: motion that is smooth rather
than jumpy, motifs that recur, structure that nests. We make that analogy measurable. Treating a
text as the sequence of its sentence embeddings, we read coherence off the geometry of that
trajectory and its **self-similarity matrix** (SSM; Foote 1999, ported from music-information
retrieval to text) with three families of signals — **trajectory smoothness**, **semantic
self-similarity / motif recurrence**, and **hierarchical nesting** — and ask two questions on
independent public data. **RQ1:** do these signals track human coherence judgments? Against a
sentence-order discrimination test and human-scored essays (ASAP-AES), the self-similarity families
separate a coherent text from its shuffle decisively (strength up to 0.40 over a permutation-invariant
control at 0.003) and add a small but statistically significant increment over entity-grid / lexical
baselines for predicting essay quality (ΔCV-R² +0.004, nested-*F* p = 0.012), with hierarchical block
contrast the strongest single positive correlate (ρ = +0.26). **RQ2:** do human and machine texts
diverge on these signatures? On MAGE (long-form, GPT-4), the self-similarity geometry separates human
from machine text **better than the lexical/entity baselines** (ROC-AUC 0.83 vs 0.76; combined 0.87),
and the gap is **directional**: machine text is *over-coherent* — higher motif recurrence
(Cohen's d = +0.80), higher global self-similarity (+0.79), smoother trajectories (+0.53), lower
curvature (−0.42). Critically, the signal **survives a paraphrase / humanization attack** (self-similarity
AUC 0.83 → 0.80, vs the baseline 0.76 → 0.74), the coherence analogue of the burstiness-robustness
reported for surprisal in our sister study. Machine text does not merely sound fluent locally; it is
*too* self-similar globally, and rewriting does not undo it. We release all code and a reproducible
pipeline.

**Keywords:** discourse coherence · self-similarity matrix · sentence embeddings · machine-generated
text detection · recurrence quantification · uniform information density · humanization · reproducible evaluation

---

## 1. Introduction

There is an old analogy between music and language: a good text, like a good piece of music, has
*harmony*. It moves smoothly rather than lurching between unrelated ideas; it returns to motifs it
introduced earlier; it is organized into nested parts. Each of these intuitions is, at bottom, a
statement about **self-similarity** — how the parts of a text resemble each other and how that
resemblance is arranged in time. This paper asks whether coherence, operationalized that way, is
measurable, whether it tracks human judgments, and whether it distinguishes human from machine writing.

We treat a text as a trajectory. Each sentence becomes a vector (a sentence embedding); a document of
*n* sentences becomes a path *e₁ … eₙ* through semantic space, and the matrix *M[i,j] = cos(eᵢ, eⱼ)*
— the **self-similarity matrix** (SSM), a tool from music-information retrieval (Foote 1999) — records
how every sentence resembes every other. From that single object we derive three families of signals,
mirroring three facets of the harmony analogy:

1. **Trajectory smoothness.** Does the text move in small, consistent steps, or lurch? (Adjacent
   similarity, step variance, the *curvature* of the path, its directedness.)
2. **Semantic self-similarity / motif recurrence.** Do themes recur after digressions — bright
   off-diagonal structure in the SSM — and how does similarity decay with sentence distance?
   (Lag-autocorrelation, recurrence quantification, Foote-kernel novelty.)
3. **Hierarchical nesting.** Is the text organized into blocks that themselves nest into larger blocks
   — structure that is *self-similar across scales*? (Multi-scale Foote segmentation and its persistence.)

We then ask two concrete questions on independent, public data:

- **RQ1 — Human coherence.** Do these signals predict human coherence judgments better than existing
  coherence metrics (entity grid, entity graph, lexical cohesion)? We test this with a label-free
  sentence-order **discrimination** task and with human-scored essays.
- **RQ2 — Human vs. machine.** Do human and LLM-generated texts diverge on these signatures, and does
  any divergence survive a paraphrase (humanization) attack designed to evade detectors?

This study is the **semantic sister** of a prior one. In *There Is No Aesthetic Surprisal Arc*
(Mıhcı 2026) we tested whether the *shape* of a text's token-**surprisal** curve carries signal, and
found a clean negative: the shape was at chance, while the level and variance of surprisal did the
work, with variance (burstiness) uniquely surviving a paraphrase attack. That study examined the
*information-density* curve; this one examines the *semantic* trajectory — a different signal entirely.
The question is whether semantic self-similarity carries the coherence load that surprisal shape did
not. Our answer is largely yes, and with a useful twist for detection: machine text is not
*incoherent* but *over*-coherent, and that over-coherence is harder to paraphrase away than the
perplexity tells everyone already uses.

We deliberately use only **independent, public, multi-author benchmarks**, compute everything with
**open sentence encoders**, replicate across **two encoders**, include an **adversarial paraphrase
regime** and a **permutation-invariant control**, and report effect sizes alongside classifier scores
— in the spirit of honest, reproducible evaluation.

## 2. Related work

**Discourse coherence and its measurement.** The entity grid (Barzilay & Lapata 2008) models local
coherence as patterns of entity (re)mention across sentences; the entity graph (Guinaudeau & Strube
2013) recasts it as a projection-graph density. Lexical cohesion and lexical chains (Halliday & Hasan
1976; Morris & Hirst 1991) track content-word continuity. More recent work scores coherence with
sentence embeddings and neural models (e.g. averaged adjacent-sentence similarity; unified neural
coherence models). The standard label-free evaluation is **discrimination** — ranking an original
document above a random permutation of its sentences (Barzilay & Lapata 2008) — and the standard
human-rated benchmark is **GCDC** (Lai & Tetreault 2018). We compare against the entity grid, entity
graph and lexical cohesion, and test whether self-similarity adds *over* them.

**Self-similarity in sequences.** The self-similarity matrix and a checkerboard-kernel **novelty**
function for segmenting it were introduced for audio/music structure analysis (Foote 1999, 2000).
Recurrence plots and **recurrence quantification analysis** (RQA; Eckmann et al. 1987; Marwan et al.
2007) quantify how a dynamical system revisits its states — recurrence rate, determinism, laminarity.
We bring both to the sentence-embedding trajectory: a coherent text is a system whose "states"
(topics) recur and persist in structured ways.

**Discourse structure.** Rhetorical Structure Theory (Mann & Thompson 1988) models text as a nested
tree of rhetorical relations. RST parsers exist but are domain-limited and noisy; we therefore derive
hierarchy *from the SSM itself* (multi-scale segmentation) as the primary signal and treat an
RST-parser variant as robustness only.

**Machine-text detection and humanization.** Zero-shot detectors lean on mean log-probability
(perplexity) and its variation (burstiness); shared benchmarks — HC3 (Guo et al. 2023), MAGE (Li et al.
2024), RAID (Dugan et al. 2024) — show they are brittle under paraphrase. Our sister study (Mıhcı
2026) found burstiness to be the attack-robust *surprisal* statistic. Here we ask the parallel
question for *coherence*: is machine text distinguishable by its self-similarity geometry, in which
direction, and does that survive paraphrase?

## 3. Method

**From text to trajectory.** Each document is segmented into sentences (Punkt) and each sentence is
embedded with an open sentence encoder (primary: `all-MiniLM-L6-v2`; robustness: a second encoder),
unit-normalized, giving *E = [e₁ … eₙ] ∈ ℝⁿˣᵈ*. Documents with fewer than five sentences are dropped
(too short for trajectory/SSM statistics); long documents are capped. The self-similarity matrix is
*M = E Eᵀ* (cosine, since rows are unit-norm).

**Family A — trajectory smoothness.** Mean adjacent cosine (`adj_sim`) and its worst single value;
the variance of step sizes; the **curvature** of the path (mean norm of second differences
*e_{i+1} − 2e_i + e_{i−1}*, penalizing abrupt direction changes); and path inefficiency (path length
÷ net displacement). `adj_sim` is also the classic embedding-coherence baseline; the geometric
contribution is curvature and (in)efficiency.

**Family B — semantic self-similarity.** From *M*: mean off-diagonal similarity beyond adjacency
(lag ≥ 2 — motif return after digression); the slope of mean similarity vs. sentence distance
(lag-autocorrelation decay); overall off-diagonal mean/spread; **RQA** on the thresholded recurrence
plot (recurrence rate, determinism, laminarity); and **Foote novelty** (checkerboard-kernel
segmentation strength and segment count).

**Family C — hierarchical nesting.** We run Foote segmentation at several kernel widths
(sentence → paragraph → section scales) and measure: block **contrast** (within- minus
between-segment similarity) averaged over scales; **persistence** of that contrast across scales (1 =
structure equally strong at every scale, i.e. self-similar/fractal); boundary **nesting** (do coarse
boundaries sit inside the finer segmentation?); and a long-range-dependence exponent (log-log slope
of similarity vs. distance). This is embedding-only and reproducible; an RST-parser variant is kept
for robustness.

**Composite and incremental value.** We report each family on its own and a composite. Following the
sister study, the key question is *incremental*: over a baseline block (length + entity grid + entity
graph + lexical cohesion), does adding the self-similarity families improve prediction? We test this
with a nested-*F* test and the change in 5-fold cross-validated R² (regression) or ROC-AUC
(classification).

**Evaluations.**
- *Discrimination (RQ1, no labels).* For each coherent document we score it and 20 random sentence
  permutations; we report, per signal, the fraction of permutations the original is scored *more
  coherent* than, and its strength |fraction − 0.5|. Because some SSM statistics are
  permutation-invariant by construction, `offdiag_mean` serves as a **control** that must land at
  strength ≈ 0.
- *Human scores (RQ1).* Spearman correlations and the incremental test above on ASAP-AES holistic
  scores (a proxy; GCDC human coherence ratings are the primary target — see §7).
- *Human vs. machine (RQ2).* Per-family CV-AUC and per-signal Cohen's d (machine − human) on HC3 and
  MAGE, with a raw vs. **paraphrased** contrast on MAGE.
- *Robustness.* Every result is recomputed with a second sentence encoder.

## 4. Data

All data are public and multi-author; no in-house corpus is used.

- **ASAP-AES** (Hewlett Foundation) — student essays with human holistic scores; long sets 1/2/8.
  Used for the RQ1 discrimination task (coherent originals) and the human-score proxy.
- **GCDC** (Lai & Tetreault 2018) — human low/medium/high coherence ratings across four domains. The
  *primary* RQ1 target; access-gated and **in progress** at the time of this preprint (§7).
- **HC3** (Guo et al. 2023) — human vs. ChatGPT answers; we use the multi-sentence `reddit_eli5`
  config (short-answer `open_qa` lacks the sentence count this method requires).
- **MAGE** (Li et al. 2024) — long-form human vs. GPT-4 "in the wild," four domains (CNN, DialogSum,
  IMDB, PubMed), in **raw** and **paraphrased** conditions (the humanization attack).

## 5. Results

### 5.1 RQ1 — the signals encode sentence order (discrimination)

On 250 ASAP essays (20 permutations each), the self-similarity signals separate a coherent original
from its shuffle decisively, while the permutation-invariant control sits at chance — confirming the
measurement is real, not an artifact (Table 1, Figures 1–2).

| signal | P(original ranked more coherent) | strength |
|---|---|---|
| adjacent similarity | 0.90 | 0.40 |
| curvature (lower = coherent) | 0.13 | 0.37 |
| hierarchical block contrast | 0.85 | 0.35 |
| lexical cohesion (baseline) | 0.80 | 0.30 |
| motif recurrence (lag ≥ 2) | 0.29 | 0.21 |
| **off-diagonal mean (invariant control)** | **0.50** | **0.003** |

*Table 1 — RQ1 discrimination (primary encoder). The control lands at 0.003.*

![Figure 1](figures/validity_ssm.png)
*Figure 1 — Self-similarity matrix of a coherent essay (left) vs. the same sentences shuffled (right):
the diagonal band and off-diagonal theme blocks of coherent text dissolve into scatter under permutation.*

![Figure 2](figures/fig_discrimination.png)
*Figure 2 — Per-signal discrimination strength |P(original > permutation) − 0.5|. The permutation-invariant
control (off-diagonal mean) sits at zero; the order-sensitive signals do not.*

Two points. First, coherent text has *higher* adjacent similarity, *lower* curvature, and *higher*
hierarchical contrast — and *lower* long-range recurrence (the original is ranked higher only 29 % of
the time on motif recurrence), i.e. in coherent prose, distant sentences are *less* alike; shuffling
raises long-range similarity by interleaving topics. Second, the embedding signals match or beat the
lexical-cohesion baseline on this task.

### 5.2 RQ1 — predicting human-judged quality (ASAP proxy)

Among human essays (n = 1186), hierarchical block contrast is the strongest single coherence
correlate of the holistic score (Spearman ρ = +0.26), ahead of lag-decay (+0.20); lexical cohesion
and adjacent similarity correlate *negatively* (−0.25, −0.10) — more repetitive, locally "samey"
essays score *lower*, echoing the sister study's finding that more uniform writing is not better
writing. Over a baseline block of length + entity grid + entity graph + lexical cohesion, adding the
self-similarity families gives a small but statistically significant increment: ΔCV-R² = **+0.004**,
nested-*F* p = **0.012**. The effect is modest and we report it as such; the discrimination result
(§5.1) is the stronger RQ1 evidence, and GCDC (§7) is the decisive test still to come.

### 5.3 RQ2 — human vs. machine, and the over-coherence signature (MAGE)

On long-form MAGE text the self-similarity geometry separates human from GPT-4 writing **better than
the lexical/entity baselines**, and combining them is better still (Table 2).

| feature family | ROC-AUC (raw) | ROC-AUC (paraphrased) |
|---|---|---|
| baseline (entity grid + graph + lexical) | 0.758 | 0.736 |
| trajectory smoothness | 0.700 | 0.700 |
| **semantic self-similarity (SSM)** | **0.826** | **0.784** |
| hierarchical nesting | 0.706 | 0.663 |
| **all self-similarity families** | **0.831** | **0.799** |
| everything | 0.868 | 0.843 |

*Table 2 — RQ2 detection by feature family (primary encoder).*

![Figure 3](figures/fig_rq2_auc.png)
*Figure 3 — Human-vs-LLM ROC-AUC by feature family across HC3, MAGE raw and MAGE paraphrased.
Self-similarity beats the lexical/entity baseline on every source and stays high under the paraphrase attack.*

The gap is **directional**. Machine text scores *higher* on every recurrence/smoothness signal
(Cohen's d, machine − human): motif recurrence +0.80, global self-similarity +0.79, RQA determinism
+0.59, adjacent similarity +0.53, long-range dependence +0.46, and *lower* curvature (−0.42) and
hierarchical contrast (−0.27). In words: **machine text is over-coherent** — it stays on-topic more
uniformly, returns to the same semantic neighborhood more, and moves more smoothly than human writing,
which digresses, spikes, and reaches further. This is the semantic counterpart of the sister study's
"machine text overshoots uniform information density."

![Figure 4](figures/fig_rq2_cohensd.png)
*Figure 4 — Directional gap (Cohen's d, LLM − human) on HC3: machine text scores higher on every
recurrence / smoothness signal and lower on curvature — the over-coherence signature.*

### 5.4 RQ2 — the signal survives a paraphrase attack

The most practically useful result is the raw-vs-paraphrased comparison in Table 2. A paraphrase
attack — the standard humanization move — barely dents the self-similarity signal (all-families AUC
0.831 → 0.799; SSM 0.826 → 0.784), and the combined detector stays at 0.843. Rewriting sentence by
sentence restores local fluency but does not undo a text's *global* over-self-similarity: the themes
still recur too regularly and the trajectory is still too smooth. This mirrors — on a completely
different signal — the burstiness-robustness finding of the sister study.

### 5.5 HC3 (second human-vs-machine source)

A second, independent human-vs-machine source — HC3 `reddit_eli5` (84 human vs. 130 ChatGPT
multi-sentence answers) — sharpens the picture. Self-similarity reaches ROC-AUC **0.945** (SSM family
0.930) against the lexical/entity baseline's 0.892, and the over-coherence gap is large: model answers
score far higher on motif recurrence (Cohen's d = +1.86), global self-similarity (+1.87) and adjacent
similarity (+1.71), and far lower on curvature (−1.52). A model's ELI5 answers are dramatically more
self-similar than a person's.

### 5.6 Robustness — second encoder

Repeating the entire study with a second, larger sentence encoder (`gte-base`, 768-d) reproduces every
qualitative result. The discrimination control stays at chance (strength 0.003, identical), with
adjacent similarity 0.41 and hierarchical contrast 0.36. On human quality, hierarchical contrast is
again the strongest correlate (ρ = +0.28) and the self-similarity increment over the full baseline is
again significant (ΔCV-R² = +0.005, p = 0.0001). On RQ2, self-similarity again beats the baseline on
every source (HC3 0.947 vs. 0.892; MAGE raw 0.818 vs. 0.758; MAGE paraphrased 0.773 vs. 0.736), again
survives the paraphrase attack, and the over-coherence direction is unchanged (MAGE recurrence
d = +0.64, curvature −0.28). The findings are encoder-robust.

## 6. Discussion

**Coherence is, in part, measurable as self-similarity.** The geometry of the sentence-embedding
trajectory encodes sentence order (it ranks originals above shuffles), correlates with human quality
through hierarchical block contrast, and adds a small significant increment over entity-grid and
lexical baselines. It is not a wholesale replacement for those metrics — the increment on human
quality is modest — but it captures something they do not: the *global* arrangement of recurrence and
nesting, not just local entity continuity.

**Machine text is over-coherent, and that is the detection-relevant news.** The clearest, largest
effect in the study is RQ2's directional gap. Where naive intuition might expect machine text to be
*less* coherent, it is measurably *more* self-similar than human writing — smoother, more recurrent,
flatter in its topic decay. Human writing is "rougher" at the discourse level: it digresses and
returns less regularly. This complements the perplexity/burstiness picture: machine text overshoots
not only information-density uniformity but *semantic* uniformity.

**Why it matters that the signal survives paraphrase.** Humanization tools mostly operate
sentence-locally. They can restore a human-like perplexity level and even a human-like local rhythm,
but the *global* self-similarity of a text — its pattern of thematic recurrence and nesting across the
whole document — is not something a sentence-by-sentence rewrite reorganizes. That is why the SSM
signal degrades far less under paraphrase than perplexity-level features do, and why it is a useful,
complementary axis for both detection research and the study of humanization.

## 7. Limitations

The primary human-coherence benchmark, **GCDC**, is access-gated and was still in progress at the time
of this preprint; RQ1's human-rating evidence therefore rests on a sentence-order discrimination task
and the ASAP holistic-score proxy, and will be strengthened to direct human coherence ratings in a
revision. Sentence embeddings are computed with modest open encoders, not the generators themselves;
we replicate across two encoders but a stronger encoder could shift absolute numbers. Coherence
signals correlate with length, which we include as a baseline covariate and control for in the
incremental tests, but very short texts (< 5 sentences) are out of scope for this method by
construction — which is why short-answer HC3 (`open_qa`) is unsuitable and we use `reddit_eli5`. MAGE's
paraphrase is one attack; a broader suite (RAID) would sharpen the robustness map. The hierarchical
family is derived from the SSM, not from a syntactic discourse parse; an RST-parser comparison is
left to the robustness appendix.

## 8. Conclusion

Tested on independent public benchmarks with open encoders, the harmony analogy turns out to be partly
right and usefully so. Coherence has a measurable self-similarity geometry: it encodes sentence order,
tracks human quality through hierarchical structure, and adds to classic coherence metrics. And it
draws a sharp, directional line between human and machine writing — machine text is *over*-coherent,
more self-similar across the whole document than people are — a line that, unlike perplexity, largely
survives a paraphrase attack. We release the full pipeline so the result can be checked and extended.

## Reproducibility

Code, configuration and result tables: `github.com/humanizemyai/coherence-ssm-nlp`. All datasets are
public (ASAP-AES, HC3, MAGE; GCDC on request). `ENC=<encoder> src/run_all.py` reproduces every number
on either encoder; `src/eval/validity_smoke.py` reproduces the SSM heatmap and discrimination control.

## References

Barzilay & Lapata (2008); Dugan et al. (2024, RAID); Eckmann et al. (1987); Foote (1999, 2000);
Guinaudeau & Strube (2013); Guo et al. (2023, HC3); Halliday & Hasan (1976); Lai & Tetreault (2018,
GCDC); Li et al. (2024, MAGE); Mann & Thompson (1988, RST); Marwan et al. (2007, RQA); Mıhcı (2026,
*There Is No Aesthetic Surprisal Arc*); Morris & Hirst (1991).
