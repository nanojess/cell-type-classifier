"""``download`` subcommand — fetch TCGA-BRCA counts and build the sample frame.

``cellclf download`` downloads the UCSC Xena GDC-hub STAR-counts matrix for
TCGA-BRCA (a gene x sample matrix of ``log2(count+1)`` values, Ensembl gene IDs
in rows, TCGA sample barcodes in columns) into ``data/raw/`` and builds the
small, balanced tumor/normal classification frame the toolkit trains on at
``data/processed/input.csv``.

The tumor/normal label is read off each barcode's sample-type code — ``-01``
(primary solid tumor) -> 1 vs ``-11`` (solid tissue normal) -> 0 — so no
separate phenotype file is needed. ROC AUC's positive class is therefore ``1``
(tumor); the toolkit's PredictionFrame carries these integer class indices.

The build is deterministic: a fixed ``seed`` picks the balanced tumor subset and
the output rows/columns are sorted, so the **default** invocation reproduces the
committed ``data/processed/input.csv`` byte-for-byte. The downloaded matrix is
cached under ``data/raw/`` (gitignored) and reused on subsequent runs unless
``--force`` is passed.
"""

from __future__ import annotations

import logging
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

from cellclf.manifest import sha256_file

logger = logging.getLogger(__name__)

#: Project root, anchored to the package location (the toolkit lives at the
#: project root, no ``src/`` wrapper), so the command is independent of the
#: process working directory.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Source matrix on the UCSC Xena GDC hub and its cached location under
#: ``data/raw/`` (gitignored — reproducible via this command).
_MATRIX_URL = "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-BRCA.star_counts.tsv.gz"
_MATRIX_PATH = _PROJECT_ROOT / "data" / "raw" / "TCGA-BRCA.star_counts.tsv.gz"

#: Default committed output the toolkit reads.
_DEFAULT_OUTPUT = Path("data") / "processed" / "input.csv"

#: Sample-type codes (barcode block 4, first two digits) we keep, mapped to the
#: model-space label: 1 = tumor (01, primary solid tumor), 0 = normal (11, solid
#: tissue normal). Everything else (metastatic, control, ...) is dropped so the
#: example is a clean two-class task.
_LABEL_BY_CODE = {"01": 1, "11": 0}

#: Decimal places retained per value — keeps the committed CSV compact and
#: byte-stable across platforms.
_PRECISION = 6


def _label_for(barcode: str) -> int | None:
    """Return the tumor/normal label (1/0) for a TCGA barcode, or None to drop it."""
    parts = barcode.split("-")
    if len(parts) < 4:
        return None
    return _LABEL_BY_CODE.get(parts[3][:2])


def _download(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest`` (parents created). Side-effect-only."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("downloading %s", url)
    with urllib.request.urlopen(url) as response, dest.open("wb") as out:
        shutil.copyfileobj(response, out)


def _fetch_matrix(*, force: bool) -> None:
    """Ensure the Xena counts matrix is present under ``data/raw/``.

    Reuses an existing download unless ``force`` is set. Side-effect-only.

    Args:
        force: Re-download even when the cached matrix already exists.
    """
    if _MATRIX_PATH.is_file() and not force:
        logger.info("reusing cached matrix at %s", _MATRIX_PATH)
        return
    _download(_MATRIX_URL, _MATRIX_PATH)


def _build_frame(source: Path, *, n_genes: int, seed: int, balanced: bool = True) -> pd.DataFrame:
    """Build the tumor/normal frame from the full counts matrix.

    Keeps every solid-tissue-normal sample plus primary tumors — balanced to an
    equal count via a ``seed``-fixed draw (the default), or all of them when
    ``balanced`` is false — then the ``n_genes`` most-variable genes across the
    kept samples (tie-broken on gene id). The result is transposed to sample
    rows x gene-feature columns with a leading ``tumor_normal`` label and sorted
    on both axes, so a given ``(source, n_genes, seed, balanced)`` always
    produces the same frame.

    Args:
        source: The full Xena STAR-counts matrix (gene x sample).
        n_genes: Number of most-variable genes to retain as features.
        seed: Seed for the balanced tumor down-sample (ignored when
            ``balanced`` is false).
        balanced: When true (default), down-sample tumors to the normal count
            for a balanced two-class frame; when false, keep every tumor —
            yielding the full, heavily tumor-skewed cohort.

    Returns:
        The sample x (``tumor_normal`` + genes) frame, indexed by sample barcode.

    Raises:
        FileNotFoundError: If ``source`` is missing.
    """
    counts = pd.read_csv(source, sep="\t", index_col="Ensembl_ID")

    labels: dict[str, int | None] = {str(col): _label_for(str(col)) for col in counts.columns}
    normals = sorted(c for c, lab in labels.items() if lab == 0)
    tumors = sorted(c for c, lab in labels.items() if lab == 1)

    # Balance: keep every normal, down-sample tumors to the same count — unless
    # `balanced` is false, in which case keep every tumor (the full imbalanced
    # cohort). Raw `random_state=seed` is intentional here: CLAUDE.md's
    # `seeding.derive`-only rule is scoped to the train run-loop; this is a
    # standalone data-prep CLI with its own `seed` arg and no ResolvedConfig.
    chosen_tumors: list[str] = (
        pd.Series(tumors).sample(n=len(normals), random_state=seed).tolist()
        if balanced and len(tumors) > len(normals)
        else tumors
    )
    samples = sorted(normals + chosen_tumors)

    sub = counts[samples]
    variance = sub.var(axis=1)
    genes = sorted(variance.sort_values(ascending=False, kind="stable").head(n_genes).index)

    frame = sub.loc[genes].transpose().round(_PRECISION)
    frame.insert(0, "tumor_normal", [labels[str(s)] for s in frame.index])
    frame.index.name = "sample"
    return frame


def _update_manifest_entry(output: Path, project_root: Path) -> None:
    """Refresh the ``sha256``/``size`` of ``output``'s entry in data/MANIFEST.yaml.

    Edits only the two value lines of the matching ``- path:`` block via a
    targeted text replacement, leaving the manifest's documented header comments
    intact (a PyYAML round-trip would strip them). Logs a warning and does
    nothing if no entry matches. Side-effect-only.

    Args:
        output: The built frame whose hash/size to record.
        project_root: Root the manifest's ``path`` values are relative to.
    """
    manifest_path = project_root / "data" / "MANIFEST.yaml"
    rel = output.resolve().relative_to(project_root).as_posix()
    sha = sha256_file(output)
    size = output.stat().st_size

    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    in_entry = False
    updated = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("- path:"):
            in_entry = stripped.split(":", 1)[1].strip() == rel
            continue
        if in_entry and stripped.startswith("sha256:"):
            lines[i] = line[: line.index("sha256:")] + f"sha256: {sha}"
            updated = True
        elif in_entry and stripped.startswith("size:"):
            lines[i] = line[: line.index("size:")] + f"size: {size}"
            updated = True

    if not updated:
        logger.warning("no MANIFEST.yaml entry for %s; skipping --update-manifest", rel)
        return
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("updated MANIFEST.yaml entry for %s (sha256=%s, size=%d)", rel, sha[:12], size)


def download(
    *,
    n_genes: int = 20,
    seed: int = 42,
    output: Path = _DEFAULT_OUTPUT,
    force: bool = False,
    update_manifest: bool = False,
    balanced: bool = True,
) -> None:
    """Download TCGA-BRCA counts and build the sample tumor/normal input frame.

    Fetches the Xena STAR-counts matrix into ``data/raw/`` (reusing a cached
    download unless ``--force``), then writes a tumor/normal frame to
    ``output``. The defaults reproduce the committed
    ``data/processed/input.csv`` byte-for-byte; pass ``--no-balanced`` to build
    the full, heavily tumor-skewed cohort instead.

    Args:
        n_genes: Number of most-variable genes to retain as features.
        seed: Seed for the balanced tumor down-sample.
        output: Destination CSV (sample rows, gene-feature columns + label).
            Relative paths resolve against the project root.
        force: Re-download the counts matrix even if it is already cached.
        update_manifest: After writing ``output``, refresh its ``sha256``/
            ``size`` in ``data/MANIFEST.yaml`` so ``poe check-data`` stays green.
        balanced: When true (default), balance the two classes by down-sampling
            tumors; when false, keep every tumor for the full imbalanced cohort.
    """
    out_path = output if output.is_absolute() else _PROJECT_ROOT / output
    _fetch_matrix(force=force)
    frame = _build_frame(_MATRIX_PATH, n_genes=n_genes, seed=seed, balanced=balanced)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path)
    logger.info("wrote %s: %d samples x %d genes", out_path, len(frame), len(frame.columns) - 1)
    if update_manifest:
        _update_manifest_entry(out_path, _PROJECT_ROOT)
