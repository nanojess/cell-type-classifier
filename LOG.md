# Cell Type Classifier — Experiment log

Reverse-chronological log of experiments for **nanojess**. Pre-register the hypothesis **before** running `poe train`, then come back and record the outcome and interpretation. One entry per experiment; newest first.

Each entry should answer:

- **What's the hypothesis?** What did you expect to see, and why?
- **What did you change?** Link to the `experiments/NNN_<slug>.yaml`.
- **What happened?** Link to the `results/NNN_<slug>/` directory and call out the headline numbers from `metrics.json`.
- **What's next?** Follow-up experiments, open questions, decisions for review.

---

## 001_baseline — 2026-06-18 — logistic-regression baseline

**Hypothesis.** A plain logistic regression on the 20 most-variable genes
separates TCGA-BRCA tumor from normal well above chance — this is the
end-to-end shakedown of the train → report → summarize loop on real data, not
a tuned model.

**Change.** `experiments/001_baseline.yaml` — first experiment; no prior
baseline to diff against. `logistic_regression` (`C=1.0`, `max_iter=1000`) on a
stratified 80/20 split, `seed=42`.

**Result.** `results/001_baseline/` ([report.md](results/001_baseline/report.md)) —
accuracy 0.913, ROC AUC 0.972, log-loss 0.342 on the 46-sample held-out set
(180 train). Clean separation, as expected on the balanced 113/113 draw.

**Interpretation / next steps.** Loop works; headline numbers are strong but on
a small balanced sample, so treat them as a sanity check, not a performance
claim. Next: sweep gene count / `C`, and validate on the full imbalanced cohort
where ROC AUC is the metric that matters.

---

## NNN_<slug> — YYYY-MM-DD — short title

**Hypothesis.** _(pre-registered)_

**Change.** `experiments/NNN_<slug>.yaml` — describe the diff against the previous baseline.

**Result.** `results/NNN_<slug>/` — paste headline metrics here; link to `report.md` for the full write-up.

**Interpretation / next steps.**

---

_(Add new entries above this line. Keep the divider so the most recent run is always at the top.)_
