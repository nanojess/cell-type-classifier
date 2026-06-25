# %% [markdown]
# # Quantify the candidate-pool leakage in the gene-count experiments
#
# The gene-count sweeps (exp009-014) pick their features in two stages: a
# candidate **pool** is chosen by variance over the *whole* cohort (in
# ``cellclf download``), then ``n_features`` keeps the top-N by variance on the
# *train split only*. The second stage is leakage-safe; the first is not — the
# pool was ranked using test rows too. This script bounds how much that matters.
#
# For each seed it builds the full imbalanced cohort across *all* 60k genes,
# makes the same stratified split ``train`` uses, and compares two feature picks:
#
# * **clean** — top-k by variance on the train split, drawn from all genes
#   (fully leakage-free).
# * **pipeline** — top-k by train-split variance, but restricted to the
#   whole-cohort top-``pool`` first (what exp009-014 actually did).
#
# It reports (a) the gene-set overlap between the two picks — if the pool never
# excludes a gene the clean pick would have chosen, the leakage is immaterial by
# construction — and (b) the held-out metric gap (ROC AUC, log-loss, minority
# PR-AUC) between fitting on each pick.
#
# Requires the raw matrix at ``data/raw/`` — run ``cellclf download`` first. This
# is an out-of-band analysis: it reads the gitignored raw matrix and is not part
# of ``poe train`` or ``check-all``.
#
# Runs end-to-end as a script (``uv run python scripts/measure_pool_leakage.py``)
# or cell-by-cell — the ``# %%`` markers split it into runnable blocks for an
# interactive kernel (VS Code, Jupyter via jupytext, PyCharm, Spyder).

# %%
from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cellclf import seeding
from cellclf.cli.download import _MATRIX_PATH, _label_for

SEEDS = (4, 18, 11)
POOLS = (100, 200)
KS = (20, 50, 100)
TEST_SIZE = 0.2


# %% [markdown]
# ## Helpers


# %%
def _load_full_cohort() -> tuple[pd.DataFrame, pd.Series]:
    """Load the full imbalanced cohort across all genes as (features, labels)."""
    counts = pd.read_csv(_MATRIX_PATH, sep="\t", index_col="Ensembl_ID")
    labels = {str(c): _label_for(str(c)) for c in counts.columns}
    kept = [c for c, lab in labels.items() if lab is not None]
    x = counts[kept].transpose()
    y = pd.Series({c: labels[c] for c in kept}, name="tumor_normal").loc[x.index]
    return x, y.astype(int)


def _top_by_variance(frame: pd.DataFrame, k: int) -> list[str]:
    """Return the ``k`` highest-variance columns of ``frame`` (stable, sorted)."""
    ranked = frame.var().sort_values(ascending=False, kind="stable")
    return sorted(ranked.head(k).index)


def _fit_eval(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    genes: list[str],
    model_seed: int,
) -> dict[str, float]:
    """Fit scaled LR (C=0.1) on the chosen genes, return held-out metrics."""
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, max_iter=1000, random_state=model_seed)),
        ]
    )
    pipe.fit(x_train[genes], y_train)
    proba = pipe.predict_proba(x_test[genes])
    return {
        "roc_auc": float(roc_auc_score(y_test, proba[:, 1])),
        "log_loss": float(log_loss(y_test, proba, labels=[0, 1])),
        "pr_auc_0": float(average_precision_score(y_test, proba[:, 0], pos_label=0)),
    }


# %% [markdown]
# ## Load the full cohort

# %%
if not _MATRIX_PATH.is_file():
    raise SystemExit(f"raw matrix missing at {_MATRIX_PATH}; run `cellclf download` first")

x, y = _load_full_cohort()
print(f"full cohort: {x.shape[0]} samples x {x.shape[1]} genes\n")


# %% [markdown]
# ## Fit and evaluate across seeds, pools, and k

# %%
rows: list[tuple[int, int, float, float, float, float]] = []
for pool in POOLS:
    for k in KS:
        if k > pool:
            continue
        overlaps: list[float] = []
        gaps: dict[str, list[float]] = {"roc_auc": [], "log_loss": [], "pr_auc_0": []}
        for seed in SEEDS:
            split_seed = seeding.derive(seed, "split")
            model_seed = seeding.derive(seed, "model")
            x_tr, x_te, y_tr, y_te = train_test_split(
                x, y, test_size=TEST_SIZE, random_state=split_seed, stratify=y
            )
            # clean: top-k by train variance over ALL genes.
            clean = _top_by_variance(x_tr, k)
            # pipeline: whole-cohort top-`pool`, then top-k by train variance.
            pool_genes = _top_by_variance(x, pool)
            pipeline = _top_by_variance(x_tr[pool_genes], k)
            overlaps.append(len(set(clean) & set(pipeline)) / k)
            m_clean = _fit_eval(x_tr, x_te, y_tr, y_te, clean, model_seed)
            m_pipe = _fit_eval(x_tr, x_te, y_tr, y_te, pipeline, model_seed)
            for metric in gaps:
                gaps[metric].append(m_pipe[metric] - m_clean[metric])
        mean = lambda v: sum(v) / len(v)  # noqa: E731
        rows.append(
            (
                pool,
                k,
                mean(overlaps),
                mean(gaps["roc_auc"]),
                mean(gaps["log_loss"]),
                mean(gaps["pr_auc_0"]),
            )
        )


# %% [markdown]
# ## Results table
#
# Gaps are pipeline - clean (held-out, mean over seeds). ~0 => pool leakage immaterial.

# %%
hdr = f"{'pool':>5} {'k':>4} {'gene overlap':>13} {'dAUC':>9} {'dlogloss':>10} {'dpr_auc_0':>10}"
print(hdr)
print("-" * len(hdr))
for pool, k, ov, da, dll, dpr in rows:
    print(f"{pool:>5} {k:>4} {ov:>12.1%} {da:>+9.4f} {dll:>+10.4f} {dpr:>+10.4f}")
print("\nGaps are pipeline - clean (held-out, mean over seeds). ~0 => pool leakage immaterial.")


# %% [markdown]
# ## Figure: where the pool starts dropping genes
#
# Gene overlap by k, one line per pool. Overlap < 100% means the whole-cohort
# pool excluded a gene the clean train-only pick would have kept — i.e. where
# pool leakage could bite. The line stays at 1.0 until k approaches the pool size.

# %%
import matplotlib.pyplot as plt  # noqa: E402  (kept local — inline figure cell)

fig, ax = plt.subplots(figsize=(6, 4))
width = 0.8 / len(POOLS)
for i, pool in enumerate(POOLS):
    pts = {k: ov for p, k, ov, *_ in rows if p == pool}
    xs = range(len(KS))
    offset = (i - (len(POOLS) - 1) / 2) * width
    ax.bar(
        [xi + offset for xi in xs],
        [pts.get(k, 0.0) for k in KS],
        width=width,
        label=f"pool={pool}",
    )
ax.set(xlabel="k (features kept)", ylabel="gene overlap (clean ∩ pipeline)", ylim=(0, 1.02))
ax.set_xticks(range(len(KS)), [str(k) for k in KS])
ax.legend()
fig.tight_layout()
plt.show()
