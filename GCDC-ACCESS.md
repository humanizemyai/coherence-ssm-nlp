# GCDC access — owner action

RQ1's **primary** human-coherence target is the **Grammarly Corpus of Discourse Coherence (GCDC)**
— Lai & Tetreault, *Discourse Coherence in the Wild: A Dataset, Evaluation and Methods*, SIGDIAL 2018.
It is **access-gated** (underlying Clinton/Enron/Yahoo/Yelp text), granted to researchers on request.

## Steps
1. Open the canonical repo: **https://github.com/aylai/GCDC-corpus** — read its README for the current
   data-use agreement + contact (the authors distribute the text on request, not in the repo).
2. Send the request below (or fill their form, if one is linked).
3. When granted, drop the released CSVs into `data/raw/gcdc/` as `Clinton_*.csv`, `Enron_*.csv`,
   `Yahoo_*.csv`, `Yelp_*.csv`. The loader (`src/data/load_data.py::load_gcdc`) auto-activates — it is
   tolerant to the exact column names (text + ratingA1..A3 / labelA). Re-run `src/run_all.py`; the
   `rq1.gcdc` block fills in automatically.

Until then the pipeline runs RQ1 on the **discrimination task** (no labels) + the **ASAP holistic
proxy**, so nothing is blocked — GCDC upgrades RQ1 from proxy to primary.

## Ready-to-send email

> **Subject:** GCDC corpus access request — academic coherence-metrics research
>
> Dear Dr. Lai and Dr. Tetreault,
>
> I am Fırat Mıhcı, an independent computational-linguistics researcher (ResearchGate:
> https://www.researchgate.net/profile/Firat-Mihci). I am preparing a study that operationalizes
> textual coherence as *self-similarity* in the sentence-embedding trajectory, and I would like to
> validate the metric against human coherence judgments. Your GCDC corpus (SIGDIAL 2018) is the
> ideal benchmark for this.
>
> I am writing to request access to the corpus for **non-commercial academic research**. I agree to
> the data-use terms: I will not redistribute the underlying text, will use it solely for this study,
> and will cite Lai & Tetreault (2018) in the resulting preprint. I am happy to complete any form or
> agreement you require.
>
> Thank you for making this resource available.
>
> Best regards,
> Fırat Mıhcı · hello@humanizemy.ai
