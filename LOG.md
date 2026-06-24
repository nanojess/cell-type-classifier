# Cell Type Classifier — Experiment log

Reverse-chronological log of experiments for **nanojess**. Pre-register the hypothesis **before** running `poe train`, then come back and record the outcome and interpretation. One entry per experiment; newest first.

Each entry should answer:

- **What's the hypothesis?** What did you expect to see, and why?
- **What did you change?** Link to the `experiments/NNN_<slug>.yaml`.
- **What happened?** Link to the `results/NNN_<slug>/` directory and call out the headline numbers from `metrics.json`.
- **What's next?** Follow-up experiments, open questions, decisions for review.

---

## 015–016_rf_vs_lr — 2026-06-24 — does a nonlinear model beat LR?

**Hypothesis.** Every result so far is from logistic regression — a linear model.
This adds the second estimator (random_forest, #27) to ask whether the 20 genes
carry **nonlinear** tumor/normal signal LR can't see. Run on the full cohort at
**20 genes** deliberately: at 100 genes LR already saturates to ~1.0 (exp011/013),
leaving no headroom, whereas at 20 genes LR has clear room (exp006: recall_0 0.84,
log-loss 0.09). My expectation is that RF will **roughly match, not beat** LR — the
exp004/006 evidence (scaling/regularization being second-order, clean linear
separation) suggests the signal is largely linear, so a nonlinear model mostly
adds variance, not signal. RF could edge ahead on minority recall (trees handle
imbalance and interactions differently) but I'd bet log-loss is *worse* for RF
(less calibrated than LR's probabilities).

**Change.** Two experiments, identical (full cohort, `input_full.csv` 20 genes,
3 seeds 4/18/11) except the estimator: `015_full_lr` (logistic_regression, scaled,
`C=0.1` — LR's best) vs `016_full_rf` (random_forest, `n_estimators=300`, no
scaling since trees are scale-invariant). `model.name` isn't a sweep axis, hence
two experiments rather than one.

**Result.** `results/015_full_lr/`, `016_full_rf/` — 3 seeds, full cohort, 20
genes. Mean ± sd (class 0 = minority normal):

| model | ROC AUC | pr_auc_0 | log-loss | accuracy | recall_0 | precision_0 | f1_0 |
|---|---|---|---|---|---|---|---|
| LR (scaled, C=0.1) | 0.988 ± 0.008 | 0.921 ± 0.030 | 0.091 ± 0.010 | 0.977 ± 0.004 | 0.841 ± 0.041 | 0.906 ± 0.004 | 0.872 ± 0.024 |
| RandomForest (300) | 0.993 ± 0.004 | 0.952 ± 0.020 | 0.077 ± 0.009 | 0.971 ± 0.006 | 0.768 ± 0.089 | 0.922 ± 0.059 | 0.832 ± 0.042 |

**Interpretation / next steps.** A genuinely split decision. RF **wins every
threshold-free metric** — ROC AUC (+0.005), minority PR-AUC (+0.031), and log-loss
(0.077 vs 0.091) — so there is *some* nonlinear/interaction signal in the 20 genes
that LR can't capture, and (contra my hypothesis) RF's 300-tree-averaged
probabilities are *better* calibrated here, not worse. But LR **wins every
default-threshold metric** — accuracy, minority recall (0.841 vs 0.768), f1_0 —
because at the 0.5 cutoff RF is more conservative about calling the minority class.
That recall gap is a *threshold* artifact, not a ranking one: RF's higher pr_auc_0
means a tuned threshold should recover (and beat) LR's minority recall. So the
honest read is **RF has a modest real edge on ranking/probability quality, LR is
better out-of-the-box at the default threshold**, and the gaps are small (ROC AUC
within ~1 sd). The signal is *mostly* linear with a thin nonlinear layer RF
exploits.

Caveats: 20 genes and ~23 test normals, so the +0.031 PR-AUC edge is suggestive,
not definitive; RF was untuned beyond `n_estimators=300`. Worth-it follow-ups if
this thread continues: tune RF's threshold/depth, and re-run at the headroom edge
across more seeds for tighter CIs. But the practical takeaway stands — the linear
baseline was not leaving much on the table.

---

## pool-leakage quantification — 2026-06-24 — analysis (no train run)

**Question.** exp009-014 carried a standing caveat: the candidate gene pool was
variance-selected over the *whole* cohort (in `download`), so pool membership
isn't leakage-safe even though the `n_features` top-k pick is. After a design
pass (options: train-time selection from the raw 60,660-gene matrix; a large
committed pool; or quantify-and-document), the chosen route was to **measure**
the pool leakage rather than re-architect the train path around a 132 MB
gitignored raw matrix — disproportionate for a demo repo.

**Method.** `scripts/measure_pool_leakage.py` (out-of-band; reads the gitignored
raw matrix, not part of `poe train`/`check-all`). For each seed (4/18/11) it
builds the full cohort across *all* 60,660 genes, makes the same stratified
split, and compares two top-k picks: **clean** (top-k by train-split variance
over all genes — fully leakage-free) vs **pipeline** (whole-cohort top-`pool`
first, then top-k by train variance — what exp009-014 did). Reports gene-set
overlap and the held-out metric gap (pipeline − clean).

**Result.** Leakage is **immaterial**:

| pool | k | gene overlap | ΔAUC | Δlog-loss | Δpr_auc_0 |
|---|---|---|---|---|---|
| 100 | 20  | 100.0% | +0.0000 | +0.0000 | +0.0000 |
| 100 | 50  | 100.0% | +0.0000 | +0.0000 | +0.0000 |
| 100 | 100 | 97.7%  | +0.0002 | −0.0032 | +0.0024 |
| 200 | 20/50/100 | 100.0% | +0.0000 | +0.0000 | +0.0000 |

**Interpretation.** For the 200-gene pool (exp012-014) the whole-cohort pool
picked **exactly** the genes leakage-free train-only selection would have, at
every k — identical gene sets, zero metric gap. For the 100-gene pool
(exp009-011) the only daylight is the degenerate k==pool case (k=100 *is* the
whole pool), where ~2 genes differ and the metric impact is sub-0.01 and not
even systematically in the leaky direction. So the top tumor/normal genes are so
dominant and stable that train-only ranking recovers them regardless of the
pool — **the pool-selection caveat is resolved: exp009-014's results are not
inflated by it.** What remains is the *separate, unfixable-without-more-data*
caveat that the 1.000 endpoints rest on ~23 test normals (small-sample
optimism), not leakage. Net: gene-count conclusions stand. No further pool work
warranted; option A (raw-matrix train path) would add real complexity for a
confirmed-negligible effect.

---

## 012–014_gene_count_wide — 2026-06-24 — plateau / overfitting sweep

**Hypothesis.** exp009-011 saturated every metric by 100 genes (drawn from a
100-gene pool), with log-loss *still falling* at 100 — so the curve hadn't
clearly turned over. This widens the candidate pool to 200 genes and tests
`n_features` ∈ {50, 100, 200} on it. I expect: (1) 50 and 100 to roughly
reproduce exp010/011 (≈0.99 / ≈1.00 ROC AUC, low log-loss) — a sanity check that
drawing from a wider pool doesn't change the top genes much; (2) going to 200 to
**stop helping and likely start to overfit** — with `C=0.1` fixed and ~975 train
rows, 200 features is a much richer model, so I'd expect log-loss to flatten or
*rise* at 200 even as ROC AUC stays pinned near 1.0. If 200 is still strictly
better, the signal is more distributed across genes than I think.

**Change.** New 200-gene full-cohort candidate frame `input_full_wide200.csv`
(+ MANIFEST, gitignore negation). Three experiments — `012_gene_count_50w`,
`013_gene_count_100w`, `014_gene_count_200w` — identical (full cohort, scaled,
`C=0.1`, 3 seeds) except `n_features` ∈ {50, 100, 200}, leakage-safe top-N on the
train split. Same whole-cohort-pool-selection caveat as exp009-011.

**Result.** `results/012_gene_count_50w/`, `013_gene_count_100w/`,
`014_gene_count_200w/` — 3 seeds each, 200-gene pool. Mean ± sd:

| n_features | ROC AUC | pr_auc_0 | log-loss | recall_0 | precision_0 | f1_0 |
|---|---|---|---|---|---|---|
| 50  | 0.998 ± 0.002 | 0.989 ± 0.011 | 0.043 ± 0.006 | 0.957 ± 0.036 | 0.943 ± 0.021 | 0.949 ± 0.027 |
| 100 | 1.000 ± 0.000 | 0.999 ± 0.002 | 0.023 ± 0.006 | 0.986 ± 0.020 | 0.946 ± 0.039 | 0.965 ± 0.026 |
| 200 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.018 ± 0.001 | 0.986 ± 0.020 | 0.973 ± 0.038 | 0.979 ± 0.017 |

The 50- and 100-gene rows match exp010/011 (the 100-pool runs) to within noise —
drawing from a 200-pool picks the same top genes at a given `n_features`.

**Interpretation / next steps.** Prediction (1) held — the wider pool reproduces
exp010/011, a clean robustness check that top-variance gene picks are stable.
Prediction (2) was **wrong**: 200 features does *not* overfit. Log-loss keeps
falling (0.043 → 0.023 → 0.018), precision_0 even rises (0.943 → 0.973), and ROC
AUC / pr_auc_0 stay pinned at 1.000 — `C=0.1` regularization absorbs 200 features
on ~975 train rows without a penalty. So the picture is a **soft plateau**: the
ranking metrics (AUC, PR-AUC) saturate at ~1.000 by 100 genes (they can't exceed
1), while log-loss still inches down past 100 — more genes keep adding
confidence/calibration value, just with diminishing returns and no overfitting
cliff in [50, 200]. Practical takeaway: ~100 genes captures essentially all the
discriminative signal here; beyond that is marginal polish.

The standing caveat is now the load-bearing one: every 1.000 rests on a
whole-cohort-variance-selected pool **and** ~23 test normals, so the absolute
saturation is near-certainly optimistic — the *relative* trends (stability across
pool width, no overfitting) are the trustworthy part. The honest next thread is
the leakage-clean pool: select candidate genes on the train split only (not the
whole cohort), which needs either an all-genes frame or train-time selection from
the raw matrix — a real toolkit change, worth its own design pass.

---

## 009–011_gene_count — 2026-06-23 — gene-count sweep (leakage-safe)

**Hypothesis.** exp001's open thread: does adding genes beyond the ~20 we've used
help? Now testable cleanly with leakage-safe selection (PR #23) — top-N by
variance on the *train split only*, from a shared 100-gene candidate pool. exp005
already hit ROC AUC ≈ 0.99 with 20 genes, so I expect ROC AUC near its ceiling
with little headroom from more genes. The more interesting axis is the **minority
class**, now visible via `pr_auc_0` (PR #22): extra genes might carry
normal-tissue signal that lifts minority PR-AUC even if overall AUC is saturated.
Risk: with `C=0.1` regularization fixed, 100 features on ~975 training rows could
start to overfit (rising log-loss). Honestly expect a plateau — 20 genes may
already capture most of the separable signal.

**Change.** New 100-gene full-cohort candidate frame `input_full_wide.csv`
(+ MANIFEST, gitignore negation). Three experiments — `009_gene_count_20`,
`010_gene_count_50`, `011_gene_count_100` — identical (full cohort, scaled,
`C=0.1`, 3 seeds) except `n_features` ∈ {20, 50, 100}. `n_features` is top-level,
not a sweep axis, hence three experiments. Caveat: the 100-gene pool was itself
variance-selected over the whole cohort, so pool membership carries mild leakage;
only the within-pool top-N pick is train-safe.

**Result.** `results/009_gene_count_20/`, `010_gene_count_50/`,
`011_gene_count_100/` — 3 seeds each. Mean ± sd (class 0 = minority normal):

| n_genes | ROC AUC | pr_auc_0 (minority) | log-loss | recall_0 | precision_0 | f1_0 |
|---|---|---|---|---|---|---|
| 20  | 0.987 ± 0.009 | 0.923 ± 0.033 | 0.090 ± 0.011 | 0.841 ± 0.054 | 0.921 ± 0.021 | 0.878 ± 0.031 |
| 50  | 0.998 ± 0.002 | 0.989 ± 0.011 | 0.043 ± 0.006 | 0.957 ± 0.036 | 0.943 ± 0.021 | 0.949 ± 0.027 |
| 100 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.022 ± 0.003 | 1.000 ± 0.000 | 0.959 ± 0.033 | 0.979 ± 0.017 |

(`pr_auc_1`, majority-tumor-positive, is a trivial ~0.999–1.000 at every gene
count — `pr_auc_0` is the metric that discriminates, vindicating PR #22.)

**Interpretation / next steps.** Hypothesis was wrong — there's no plateau:
**every metric improves monotonically and substantially with gene count.** Log-loss
drops 4× (0.090 → 0.022), ROC AUC saturates to 1.000, and — the real story —
the **minority class improves on every axis at once**: minority PR-AUC
(`pr_auc_0`) 0.92 → 1.00, normal recall 0.84 → 1.00 *and* precision 0.92 → 0.96,
lifting f1_0 0.88 → 0.98. That's categorically
different from exp006's `class_weight` lever, which bought recall only by
trading away precision (a threshold shift); here more genes give genuinely
**better separation**, not a re-balanced threshold. No overfitting at 100
features (`C=0.1` holds; log-loss keeps falling). Net reframing of the whole
arc: `C`, scaling, class weighting, and calibration were all second-order
polish — **gene count was the first-order lever all along**, and the 20-gene
baseline was leaving real minority-class signal on the table.

Caveats: (1) the 100-gene pool was variance-selected over the whole cohort, so
pool membership carries mild leakage — the AUC=1.000 / pr_auc_0=1.000 endpoint is
likely a touch optimistic, though the monotonic trend is unambiguous; (2) the
1.000 endpoints rest on ~23 normals in the test split, so they're "caught them
all" on small minority numbers. Next: push the pool wider (200+ genes) to find
where it actually plateaus, and ideally a leakage-clean pool (select candidates
on train only, not the whole cohort).

---

## 008_calibration_isotonic — 2026-06-23 — isotonic calibration on the full cohort

**Hypothesis.** The exp007 twin with isotonic instead of sigmoid calibration.
Isotonic fits a free-form monotonic mapping, so it's more flexible than sigmoid's
two-parameter curve — but it overfits small calibration sets, and with only ~113
normals split across CV folds the calibration data is thin. So I expect isotonic
to help log-loss *less reliably* than sigmoid here, possibly with higher
seed-to-seed variance, and it could even underperform the uncalibrated baseline.
ROC AUC ~unchanged (calibration is a monotonic transform of scores, so ranking,
hence AUC, is invariant).

**Change.** `experiments/008_calibration_isotonic.yaml` — identical to 007 with
`calibration: isotonic`. Baseline is exp006's `class_weight-None` leaves
(uncalibrated: log-loss 0.091 ± 0.010, ROC AUC 0.988).

**Result.** `results/008_calibration_isotonic/` — 3 leaves. Three-way on
identical splits/seeds (mean ± sd):

| calibration | log-loss | ROC AUC |
|---|---|---|
| none (exp006)     | 0.0911 ± 0.0096 | 0.9876 ± 0.0085 |
| sigmoid (exp007)  | **0.0839 ± 0.0112** | 0.9875 ± 0.0081 |
| isotonic (exp008) | 0.1192 ± 0.0721 | 0.9829 ± 0.0136 |

**Interpretation / next steps.** Hypothesis held: isotonic **overfits the thin
calibration set** — it's *worse* than doing nothing (log-loss 0.119 vs 0.091) and
its variance explodes (sd 0.072, ~7× sigmoid's), exactly the small-calibration-set
failure expected with only ~113 normals spread across CV folds. Sigmoid is the
modest winner (0.084). Net of the whole calibration thread: **sigmoid is a small,
safe improvement; isotonic is counterproductive here; the base model was already
fairly well-calibrated, so this was a polish, not a fix.** Minor surprise — isotonic
nudged ROC AUC down (0.9876 → 0.9829), which calibration "shouldn't" do; it's the
CalibratedClassifierCV fold-ensemble averaging a piecewise-constant (tie-making)
mapping, which can perturb ranking. Takeaway: default to `calibration: sigmoid`
(or none) on data this size; revisit isotonic only with far more minority samples.
Open threads: exp001's gene-count sweep, and minority-positive PR-AUC.

---

## 007_calibration_sigmoid — 2026-06-23 — sigmoid calibration on the full cohort

**Hypothesis.** First use of the `calibration` block. exp005/006 already showed
uncalibrated log-loss is low (~0.091) on the full cohort, so the probabilities
may already be decently calibrated and sigmoid (Platt) has little room to help —
maybe a small log-loss improvement, maybe none. ROC AUC must stay ~unchanged:
calibration is a monotonic transform of the scores, so it can't change ranking.
The honest possibility is that calibration is a no-op (or slightly harmful via CV
fold variance) when the base model is already well-calibrated.

**Change.** `experiments/007_calibration_sigmoid.yaml` — exp006's
`class_weight=none` config (full cohort, scaled, `C=0.1`, seeds 4/18/11) plus
`calibration: sigmoid`. Baseline is exp006's `class_weight-None` leaves
(uncalibrated: log-loss 0.091 ± 0.010, ROC AUC 0.988).

**Result.** `results/007_calibration_sigmoid/` — 3 leaves. Mean ± sd over seeds:
log-loss **0.0839 ± 0.0112** vs uncalibrated baseline 0.0911 ± 0.0096; ROC AUC
0.9875 ± 0.0081 (baseline 0.9876).

**Interpretation / next steps.** As expected: sigmoid shaves log-loss ~8%
(0.091 → 0.084) — a small but consistent improvement — and leaves ROC AUC
untouched to the fourth decimal, confirming calibration is a pure monotonic
rescaling of the scores. So the base model was already fairly well-calibrated and
Platt scaling tightens it modestly rather than transformatively. Isotonic next
(008) to see if the more flexible mapping does better or overfits the thin
calibration set.

---

## 006_class_weight_recall — 2026-06-23 — minority recall on the full cohort

**Hypothesis.** exp005 left a question open: `class_weight=balanced` barely moved
ROC AUC (it's threshold-free), but its *intended* job is to recover the minority
normal class — which we couldn't see without per-class metrics (now added in
PR #18). This re-runs the same sweep to read `recall_0` (normal recall) directly.
I expect: (1) `recall_0` to rise materially under `balanced` — inverse-frequency
weighting pushes the decision threshold toward the 9%-minority class; (2)
`precision_0` to fall in exchange (more normals flagged, more false positives);
(3) ROC AUC and `pr_auc` to stay ~flat (both ranking-based, threshold-free), so
the whole effect is a threshold shift, not better separation. Open question:
whether `recall_0` was already high unweighted — if the classes are this
separable, weighting may add little.

**Change.** `experiments/006_class_weight_recall.yaml` — config identical to
`005_full_cohort` (full cohort, scaled, `C=0.1`, `class_weight` ∈ {none,
balanced} × 3 seeds, 6 leaves). The only difference from 005 is that the toolkit
now emits per-class precision/recall/f1 + `pr_auc`.

**Result.** `results/006_class_weight_recall/` — 6 leaves. Mean ± sd over 3 seeds
(class 0 = normal, the ~9% minority; class 1 = tumor):

| class_weight | recall_0 | precision_0 | f1_0 | recall_1 | ROC AUC | pr_auc |
|---|---|---|---|---|---|---|
| none     | 0.841 ± 0.041 | 0.906 ± 0.004 | 0.872 ± 0.024 | 0.991 ± 0.000 | 0.988 | 0.999 |
| balanced | 0.986 ± 0.020 | 0.546 ± 0.028 | 0.702 ± 0.019 | 0.914 ± 0.011 | 0.987 | 0.999 |

**Interpretation / next steps.** Question answered, all three predictions held.
`balanced` lifts **normal recall 0.84 → 0.99** (1), but **normal precision
collapses 0.91 → 0.55** (2) — so it catches nearly every normal at the cost of
flagging far more tumors as normal (`recall_1` drops 0.99 → 0.91). Net `f1_0`
actually *falls* (0.87 → 0.70), so weighting is **not a free win**. ROC AUC and
PR-AUC are unchanged (0.99 / 0.999), confirming it's a pure **threshold shift**,
not better separation (3) — you'd get the same trade-off curve by tuning the
decision threshold instead of reweighting. Whether `balanced` is worth it depends
on the cost asymmetry (a missed normal vs a false normal flag), which is a
domain call, not a metric one.

One caveat the metrics exposed: `pr_auc` is 0.999 because it's computed with the
**majority** (tumor) as the positive class, so it's near-trivial here and says
little about minority detection — a more honest imbalance metric would put normal
as positive. Follow-ups: (a) emit PR-AUC for the minority class too; (b) the open
threads — calibration (#2, now on realistic data) and exp001's gene-count sweep.

---

## 005_full_cohort — 2026-06-23 — full imbalanced cohort

**Hypothesis.** Everything in 001–004 ran on the balanced 113/113 toy draw; this
is the first run on the real cohort — the full 1106 tumor / 113 normal frame
(`cellclf download --no-balanced`). At ~91% tumor prevalence, **accuracy is
misleading** (predict-all-tumor scores 0.91), so ROC AUC (positive class =
tumor) is the headline and accuracy is reported only as a foil. I expect: (1)
ROC AUC to stay high — the genes separated the classes cleanly when balanced, and
that ranking signal shouldn't vanish; (2) `class_weight=balanced` to barely move
ROC AUC (it's threshold-free) but to shift the decision threshold toward the
minority normal class — its real effect would show in per-class recall, which we
don't yet emit; (3) unweighted log-loss to look deceptively low by leaning on the
majority class. Genuinely unsure whether 20 genes chosen for variance carry
enough minority-class signal once normals are only 9% of the data.

**Change.** Needs the `--no-balanced` download flag (separate PR). New committed
input `data/processed/input_full.csv` (+ MANIFEST entry). `experiments/005_full_cohort.yaml`
carries the best settings so far (scaled, `C=0.1`) and sweeps `class_weight`
∈ {none, balanced} across 3 seeds — 6 leaves. Features are the full cohort's own
top-20 most-variable genes, so this is the realistic setting, **not** a
same-features A/B against 001–004.

**Result.** `results/005_full_cohort/` — 6 leaves, 244-sample test set (~91%
tumor; predict-all-tumor accuracy baseline = 0.907). Mean ± sd over 3 seeds:

| class_weight | ROC AUC | accuracy | log-loss |
|---|---|---|---|
| none     | 0.988 ± 0.009 | 0.977 ± 0.004 | 0.091 ± 0.010 |
| balanced | 0.988 ± 0.008 | 0.921 ± 0.008 | 0.178 ± 0.006 |

**Interpretation / next steps.** The headline holds: **ROC AUC ≈ 0.99 on the real
imbalanced cohort** — the model is not an artifact of the balanced toy sample, and
20 variance-selected genes carry strong tumor-vs-normal ranking signal even at 9%
minority (prediction 1). `class_weight` barely touches ROC AUC (0.9876 vs 0.9875)
exactly as expected — it's threshold-free, so reweighting can't change the ranking
(prediction 2). The weighting *does* swing accuracy (0.977 → 0.921) and log-loss
(0.091 → 0.178): unweighted leans on the 91%-majority for a deceptively low
log-loss and an accuracy only modestly above the all-tumor baseline (prediction 3).

The honest gap: ROC AUC being identical means `class_weight=balanced`'s *intended*
benefit — catching more of the minority normal class — is invisible here, because
we only emit accuracy / log-loss / ROC AUC, none of which is per-class recall. So
this run shows the model generalizes, but **cannot yet show whether weighting helps
the minority class** — that's the clear next step: emit per-class
precision/recall/F1 (and probably PR-AUC, which is more informative than ROC AUC
under heavy imbalance). After that: the gene-count sweep (exp001's open thread)
and calibration (#2) now that we're on realistic data.

---

## 004_scaling — 2026-06-22 — scaled seed × C sweep

**Hypothesis.** exp003 showed that on *unscaled* log2 counts the held-out
log-loss balloons (and grows erratic) as `C` rises — the fingerprint of a few
large-magnitude genes dominating a lightly-penalized fit. Standardizing every
feature to zero mean / unit variance should remove that magnitude advantage, so
I expect: (1) the steep log-loss-vs-`C` gradient to flatten dramatically — the
high-`C` blow-up (mean 0.71 ± 0.55 at `C=10`) should shrink toward the
low-`C` values; (2) AUC/accuracy to stay broadly similar (the genes were
already separable), possibly nudging up at high `C`; (3) the best-`C` choice to
become far less consequential once scaling does the regularizing.

**Change.** New `scale_features` config flag (StandardScaler→estimator pipeline,
fit inside train/calibration folds only — leakage-safe). `experiments/004_scaling.yaml`
is identical to `003_seed_sweep` (same genes, split, 6 seeds, 4 `C` values) with
`scale_features: true`, giving a direct scaled-vs-unscaled A/B over 24 leaves.

**Result.** `results/004_scaling/` — 24 leaves. Mean across the 6 seeds, scaled
(004) vs unscaled (003):

| C | AUC unsc → scaled | log-loss unsc → scaled (sd) |
|---|---|---|
| 0.01 | 0.985 → 0.986 | 0.168 ± 0.07 → 0.299 ± 0.04 |
| 0.1  | 0.971 → 0.986 | 0.204 ± 0.14 → 0.176 ± 0.06 |
| 1.0  | 0.962 → 0.974 | 0.357 ± 0.31 → 0.185 ± 0.11 |
| 10.0 | 0.959 → 0.964 | 0.711 ± 0.55 → 0.300 ± 0.26 |

**Interpretation / next steps.** The main prediction held: scaling **flattens the
log-loss-vs-`C` curve** and kills the high-`C` blow-up — `C=10` log-loss more
than halves (0.71 → 0.30) and its spread drops (sd 0.55 → 0.26). Scaled log-loss
is a shallow basin (0.18–0.30 across the whole range) instead of unscaled's
monotonic climb, so the `C` choice barely matters once features are standardized
(prediction 3 confirmed). AUC nudged up slightly everywhere (prediction 2).

The twist I didn't predict: at `C=0.01` scaling made log-loss *worse*
(0.17 → 0.30). That's coherent — standardizing shrinks the feature magnitudes
that the penalty acts on, so a given `C` regularizes *harder*; `C=0.01` now
underfits. Scaling shifts the sweet spot up to `C≈0.1–1.0`. Net: the *best*
achievable log-loss is about the same scaled (0.176 at `C=0.1`) as unscaled
(0.168 at `C=0.01`) — scaling didn't beat well-tuned regularization, it made the
model **robust to `C`** and removed the catastrophic tail. Takeaway: scale +
`C≈0.1` is the safe default. Next: the full imbalanced cohort, where ROC AUC is
the metric that matters and scaling should help more.

---

## 003_seed_sweep — 2026-06-22 — seed × C sweep

**Hypothesis.** exp002 found regularization helping monotonically (`C=0.01`
best), but on a *single* 46-sample split (`seed=42`), so the gaps could be
split-luck. Here I resample: 6 seeds × 4 `C` values = 24 runs. I expect the
**log-loss** ordering to be robust — heavier regularization curbs the
overconfidence that unscaled log2 counts induce regardless of split, so mean
log-loss should still fall with smaller `C`. I'm less sure about **accuracy /
ROC AUC**: those gaps were small in exp002 and may reorder between adjacent `C`
values across seeds, i.e. overlap once I look at the spread, not just the mean.

**Change.** `experiments/003_seed_sweep.yaml` — identical genes/split to
001/002; `seed` is now a list `[4, 18, 11, 5, 28, 21]` and `C` stays the
exp002 list, expanding to a 24-leaf Cartesian sweep. Seeds drawn from the
preferred set, deliberately not 42.

**Result.** `results/003_seed_sweep/` — 24 leaves. Mean ± sd across the 6 seeds:

| C | accuracy | ROC AUC | log-loss |
|---|---|---|---|
| 0.01 | 0.949 ± 0.021 | 0.985 ± 0.015 | 0.168 ± 0.067 |
| 0.1  | 0.949 ± 0.045 | 0.971 ± 0.024 | 0.204 ± 0.142 |
| 1.0  | 0.938 ± 0.048 | 0.963 ± 0.032 | 0.357 ± 0.314 |
| 10.0 | 0.924 ± 0.053 | 0.959 ± 0.036 | 0.711 ± 0.552 |

Per-seed best-AUC `C`: `C=0.01` wins 4/6 seeds, but `C=0.1` wins on seed 5 and
`C=10.0` wins on seed 28 (AUC 1.000).

**Interpretation / next steps.** Both halves of the hypothesis held. **Log-loss**
is the robust signal: mean rises monotonically with `C` and so does its spread
(sd 0.067 → 0.552), so light regularization doesn't just fit worse on average,
it fits *erratically* — the overconfidence fingerprint of unscaled log2 counts,
now confirmed across splits, not just `seed=42`. **AUC/accuracy** behave as
guessed: `C=0.01` is best on average but the gaps are within one sd and the
per-seed winner reorders, so exp002's clean monotonic AUC ranking was partly
split-luck. Takeaway: `C≈0.01` is the safe default here, but its accuracy/AUC
edge is not significant on 46 test samples — log-loss is what actually
discriminates. Next: feature **scaling** (the real fix for the overconfidence,
which should shrink the high-`C` log-loss blow-up), then the full imbalanced
cohort.

---

## 002_c_sweep — 2026-06-22 — regularization sweep on C

**Hypothesis.** The 001 baseline already hits ROC AUC 0.972 on the easy
balanced 113/113 draw, so the 20 genes are near-linearly separable and `C` is
not where the signal is. I expect AUC to stay high and roughly flat across
`C ∈ {0.01, 0.1, 1.0, 10.0}`, with at most a small dip at the heavily
regularized end (`C=0.01`). If even `C=0.01` barely moves the metrics, tuning
regularization on this sample is not worthwhile and effort belongs on the full
imbalanced cohort instead.

**Change.** `experiments/002_c_sweep.yaml` — identical to `001_baseline` (same
20 genes, `test_size=0.2`, `seed=42`) except `model.params.C` is a list, which
expands to a 4-run Cartesian sweep. `C=1.0` reproduces 001 exactly and serves
as a regression check on the sweep machinery.

**Result.** `results/002_c_sweep/` — four leaves (`C-{0.01,0.1,1.0,10.0}`).
The `C=1.0` leaf reproduces `001_baseline` bit-for-bit (acc 0.913, AUC 0.972,
log-loss 0.342), confirming the sweep machinery. Across the axis, **stronger
regularization helped monotonically** on the 46-sample held-out set:

| C | accuracy | ROC AUC | log-loss |
|---|---|---|---|
| 0.01 | 0.9348 | 0.9905 | 0.1477 |
| 0.1  | 0.9348 | 0.9849 | 0.1759 |
| 1.0  | 0.9130 | 0.9716 | 0.3418 |
| 10.0 | 0.8913 | 0.9641 | 0.7423 |

**Interpretation / next steps.** Hypothesis was wrong: `C` was not flat, and the
direction was backwards from what I guessed — heavier regularization (`C=0.01`)
gave the *best* AUC and a 2.3× lower log-loss than the baseline, while
near-unpenalized `C=10.0` was worst. This is the expected fingerprint of
**unscaled** log2 counts: large-magnitude genes dominate a lightly-penalized fit
and it overfits, so the penalty is doing real work. Two honest caveats before
reading too much in: (1) it's a single 46-sample split, so these gaps are within
noise — repeat across `seed` to see if the ordering holds; (2) tuning C on the
same held-out set we report is informal selection, not a clean protocol. Bigger
lever is still scaling the features and moving to the full imbalanced cohort.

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
