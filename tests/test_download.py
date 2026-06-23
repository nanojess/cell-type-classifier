"""Tests for ``cellclf.cli.download`` — fetch + build the sample frame.

Each test runs network-free: ``_build_frame`` and the ``download`` integration
read a tiny synthetic counts matrix written to ``tmp_path``, and the fetch path
is exercised through its reuse/force branches with the actual HTTP call
monkeypatched out.
"""

from __future__ import annotations

import gzip
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest

import cellclf.cli.download as dl
from cellclf.cli.download import (
    _build_frame,
    _fetch_matrix,
    _label_for,
    _update_manifest_entry,
    download,
)
from cellclf.manifest import sha256_file

# Synthetic gene x sample matrix: 4 normals (-11A) + 6 tumors (-01A), 5 genes.
# `ENSG_const` has zero variance (dropped by top-variance selection); the rest
# have variance increasing with their multiplier so the ordering is unambiguous.
_NORMALS = [f"TCGA-N{i}-0001-11A" for i in range(4)]
_TUMORS = [f"TCGA-T{i}-0001-01A" for i in range(6)]
_SAMPLES = _NORMALS + _TUMORS
_GENES = ["ENSG_const", "ENSG_a", "ENSG_b", "ENSG_c", "ENSG_d"]
_MULTIPLIER = {"ENSG_const": 0.0, "ENSG_a": 1.0, "ENSG_b": 2.0, "ENSG_c": 3.0, "ENSG_d": 4.0}


def _write_matrix(dest: Path, samples: Sequence[str] = _SAMPLES) -> None:
    """Write a deterministic synthetic gene x sample counts matrix to ``dest`` (gzipped tsv)."""
    header = "Ensembl_ID\t" + "\t".join(samples)
    rows = [header]
    for gene in _GENES:
        m = _MULTIPLIER[gene]
        values = [10.0 if gene == "ENSG_const" else m * (si + 1) for si in range(len(samples))]
        rows.append(gene + "\t" + "\t".join(f"{v:.6f}" for v in values))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wt", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")


# ---------------------------------------------------------------------
# _label_for — barcode sample-type parsing.
# ---------------------------------------------------------------------


def test_label_for_tumor_and_normal() -> None:
    """`-01` primary tumor maps to 1, `-11` solid normal to 0."""
    assert _label_for("TCGA-D8-A146-01A") == 1
    assert _label_for("TCGA-BH-A18L-11A") == 0


def test_label_for_drops_other_sample_types_and_malformed() -> None:
    """Metastatic/control codes and short barcodes are dropped (None)."""
    assert _label_for("TCGA-XX-YYYY-06A") is None
    assert _label_for("not-a-barcode") is None


# ---------------------------------------------------------------------
# _build_frame — subset + balance + top-variance selection.
# ---------------------------------------------------------------------


def test_build_frame_shape_balance_and_label(tmp_path: Path) -> None:
    """The built frame is balanced, has ``n_genes`` feature columns + the label."""
    source = tmp_path / "matrix.tsv.gz"
    _write_matrix(source)
    frame = _build_frame(source, n_genes=3, seed=42)

    assert next(iter(frame.columns)) == "tumor_normal"
    assert len(frame.columns) == 1 + 3  # label + n_genes
    # Balanced: every normal (4) plus an equal-size tumor draw (4).
    assert frame["tumor_normal"].tolist().count(0) == 4
    assert frame["tumor_normal"].tolist().count(1) == 4
    assert frame.index.name == "sample"


def test_build_frame_unbalanced_keeps_all_tumors(tmp_path: Path) -> None:
    """``balanced=False`` keeps every tumor — the full imbalanced cohort."""
    source = tmp_path / "matrix.tsv.gz"
    _write_matrix(source)
    frame = _build_frame(source, n_genes=3, seed=42, balanced=False)

    labels = frame["tumor_normal"].tolist()
    # Every normal (4) and every tumor (6) — no down-sampling.
    assert labels.count(0) == 4
    assert labels.count(1) == 6


def test_build_frame_drops_zero_variance_gene(tmp_path: Path) -> None:
    """Top-variance selection keeps the high-variance genes, drops the constant one."""
    source = tmp_path / "matrix.tsv.gz"
    _write_matrix(source)
    frame = _build_frame(source, n_genes=3, seed=42)
    gene_cols = [c for c in frame.columns if c != "tumor_normal"]
    assert "ENSG_const" not in gene_cols  # zero variance
    assert "ENSG_d" in gene_cols  # highest variance


def test_build_frame_is_deterministic(tmp_path: Path) -> None:
    """A given (source, n_genes, seed) always yields the identical frame."""
    source = tmp_path / "matrix.tsv.gz"
    _write_matrix(source)
    first = _build_frame(source, n_genes=3, seed=42)
    second = _build_frame(source, n_genes=3, seed=42)
    pd.testing.assert_frame_equal(first, second)


def test_build_frame_missing_source_raises(tmp_path: Path) -> None:
    """A missing counts matrix surfaces as FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        _build_frame(tmp_path / "absent.tsv.gz", n_genes=3, seed=42)


# ---------------------------------------------------------------------
# _fetch_matrix — reuse vs force, with the HTTP call stubbed out.
# ---------------------------------------------------------------------


def test_fetch_matrix_reuses_cached_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing cached matrix is reused — no download attempted."""
    cached = tmp_path / "data" / "raw" / "matrix.tsv.gz"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"cached")
    monkeypatch.setattr(dl, "_MATRIX_PATH", cached)

    def _boom(url: str, dest: Path) -> None:
        raise AssertionError("download must not run when the matrix is cached")

    monkeypatch.setattr(dl, "_download", _boom)
    _fetch_matrix(force=False)  # does not raise
    assert cached.read_bytes() == b"cached"


def test_fetch_matrix_force_redownloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`force=True` downloads even when the cached matrix already exists."""
    cached = tmp_path / "data" / "raw" / "matrix.tsv.gz"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"stale")
    monkeypatch.setattr(dl, "_MATRIX_PATH", cached)

    calls: list[Path] = []

    def _fake(url: str, dest: Path) -> None:
        calls.append(dest)
        dest.write_bytes(b"fresh")

    monkeypatch.setattr(dl, "_download", _fake)
    _fetch_matrix(force=True)
    assert calls == [cached]
    assert cached.read_bytes() == b"fresh"


# ---------------------------------------------------------------------
# _update_manifest_entry — targeted sha/size edit, comments preserved.
# ---------------------------------------------------------------------

_MANIFEST_TEMPLATE = """\
# Authoritative inventory — this header comment must survive an update.
files:
  - path: data/processed/input.csv
    sha256: 0000000000000000000000000000000000000000000000000000000000000000
    size: 1
    source: "synthetic"
"""


def _project_with_manifest(root: Path, content: bytes = b"hello\n") -> Path:
    """Lay down a project root with a MANIFEST.yaml + the output it references."""
    (root / "data").mkdir(parents=True)
    (root / "data" / "MANIFEST.yaml").write_text(_MANIFEST_TEMPLATE, encoding="utf-8")
    output = root / "data" / "processed" / "input.csv"
    output.parent.mkdir(parents=True)
    output.write_bytes(content)
    return output


def test_update_manifest_entry_rewrites_hash_and_size(tmp_path: Path) -> None:
    """The matching entry's sha256/size are refreshed; header comments stay."""
    output = _project_with_manifest(tmp_path)
    _update_manifest_entry(output, tmp_path)
    text = (tmp_path / "data" / "MANIFEST.yaml").read_text(encoding="utf-8")
    assert f"sha256: {sha256_file(output)}" in text
    assert f"size: {output.stat().st_size}" in text
    assert "# Authoritative inventory" in text  # comment preserved


def test_update_manifest_entry_no_match_leaves_file_untouched(tmp_path: Path) -> None:
    """An output with no manifest entry is a no-op (warns, does not rewrite)."""
    _project_with_manifest(tmp_path)
    other = tmp_path / "data" / "processed" / "other.csv"
    other.write_bytes(b"x")
    before = (tmp_path / "data" / "MANIFEST.yaml").read_text(encoding="utf-8")
    _update_manifest_entry(other, tmp_path)
    after = (tmp_path / "data" / "MANIFEST.yaml").read_text(encoding="utf-8")
    assert before == after


# ---------------------------------------------------------------------
# download — orchestration, network-free via a cached synthetic matrix.
# ---------------------------------------------------------------------


def test_download_builds_output_from_cached_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`download` reuses the cached matrix and writes the built frame to `output`."""
    matrix = tmp_path / "data" / "raw" / "matrix.tsv.gz"
    _write_matrix(matrix)
    monkeypatch.setattr(dl, "_MATRIX_PATH", matrix)

    def _boom(url: str, dest: Path) -> None:
        raise AssertionError("download must not run when the matrix is cached")

    monkeypatch.setattr(dl, "_download", _boom)

    output = tmp_path / "out" / "input.csv"
    download(n_genes=2, seed=42, output=output)

    assert output.is_file()
    frame = pd.read_csv(output, index_col="sample")
    assert next(iter(frame.columns)) == "tumor_normal"
    assert len(frame.columns) == 1 + 2
