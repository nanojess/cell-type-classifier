# Cell Type Classifier

Classify cell types from RNAseq counts

A self-contained statistical-modeling analysis repository for **nanojess**. The repo itself is the unit of work and reproducibility — every experiment is recoverable from this directory alone.

## Quick start

```bash
uv sync --locked
uv run poe train experiments/001_baseline.yaml
uv run poe report results/001_baseline/
```

`poe train` writes results to `results/<run-id>/` (manifest, resolved config, metrics, figures, run log, intermediate cache). `poe report` re-renders `report.md` from those artifacts without retraining — iterate on the report freely.

Run `uv run poe check-all` before any commit: format, lint, types, tests, schema, and data-manifest integrity.

## Repository layout

```
cell-type-classifier/
├── README.md                   # this file
├── CLAUDE.md                   # guidance for Claude Code
├── LOG.md                      # pre-registered hypotheses, reverse-chronological
├── pyproject.toml
├── uv.lock
├── data/
│   ├── MANIFEST.yaml           # every committed input with sha256 + provenance (always committed)
│   ├── raw/                    # downloaded source data; gitignored except .gitkeep
│   ├── ref/                    # committed reference data listed in MANIFEST
│   └── processed/              # committed derived inputs the toolkit reads (input.csv), listed in MANIFEST
├── experiments/
│   ├── _defaults.yaml          # baseline values; deep-merged into each experiment
│   └── 001_baseline.yaml       # one YAML per experiment
├── results/
│   ├── INDEX.md                # auto-generated cross-run index
│   ├── results.csv             # auto-generated; one row per run
│   └── 001_baseline/
│       ├── manifest.json       # git sha, config hash, uv_lock_sha, timing
│       ├── config.resolved.yaml
│       ├── metrics.json
│       ├── run.log
│       ├── figures/
│       ├── intermediate/       # gitignored
│       └── report.md
├── cellclf/  # the toolkit at the project root (no `src/`)
└── tests/
```

## Workflow

1. **Pre-register a hypothesis in [LOG.md](LOG.md).** Reverse-chronological; one entry per planned experiment, recorded before the run.
2. **Copy `experiments/001_baseline.yaml` to `experiments/NNN_<slug>.yaml`** and edit. Lists on `seed` or any leaf under `model.params` expand to a Cartesian-product sweep at run time; lists elsewhere (e.g. `features:`) are taken literally.
3. **`uv run poe train experiments/NNN_<slug>.yaml`** — bails by default if the working tree has modified, staged, or untracked files (use `--allow-dirty` to override; the manifest records the dirty bit). If `results/NNN_<slug>/` exists, it gets clobbered — keep both runs by using a fresh slug.
4. **`uv run poe report results/NNN_<slug>/`** — renders `report.md` from `metrics.json` and `figures/`. Never retrains; iterate on the template fast.
5. **`uv run poe summarize`** — refreshes `results/INDEX.md` and `results.csv` across every run.
6. **Record the outcome in [LOG.md](LOG.md)** — interpretation, follow-ups, anything reviewers will need.

## Continuous integration

`.github/workflows/checks.yml` runs `uv run poe check-all` on every pull request and on every push to `main`, across Python 3.12, 3.13, and 3.14. It is the same gate you run locally before each commit. All third-party actions are pinned by commit SHA.

`.github/workflows/reproduce.yml` is a second, **optional** workflow (off by default) that re-runs `001_baseline.yaml` end-to-end and asserts a stable subset of its output — the full `metrics.json` plus the config hash and seed from `manifest.json` — matches a committed reference. Enable it per engagement when bit-stable reproducibility is contractually relevant:

```bash
# 1. Generate the reference once and commit it.
uv run poe train experiments/001_baseline.yaml
uv run python scripts/check_reproducibility.py --update
git add tests/reproduce_baseline.json && git commit -m "chore: pin baseline reproducibility reference"
# 2. Set the repository variable ENABLE_REPRODUCE=true
#    (Settings -> Secrets and variables -> Actions -> Variables).
```

Regenerate the reference (`--update`) and commit it whenever an intended change to the baseline result lands.

## Data

`poe train` reads its input frame from `data/processed/input.csv`. A small **TCGA-BRCA tumor/normal sample** ships there (and is registered in the manifest) so the quickstart above runs on a fresh clone — replace it with your real input frame as soon as the data lands.

The `data/` layout splits by provenance, not transformation: `data/raw/` holds **downloaded source data** and stays fully gitignored (reproduced via each manifest entry's `fetch:` command); `data/processed/` holds the **committed, derived inputs the toolkit reads**; `data/ref/` holds committed reference data. Every committed input is registered in [data/MANIFEST.yaml](data/MANIFEST.yaml) with its sha256, size, source, and an optional `fetch:` command. `poe check-all` validates the manifest's *shape* against the JSON Schema emitted from `cellclf/data_manifest.py`, and `poe check-data` verifies the listed files' *hashes* against the manifest.
