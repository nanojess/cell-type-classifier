"""Tests for ``cellclf.cli.summarize`` — cross-run aggregation.

Imports the real toolkit function in-process and exercises it against
synthetic ``results/`` trees built per-test.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

from cellclf.cli.summarize import (
    CSV_FILE,
    INDEX_FILE,
    summarize,
)


def _write_run(
    run_dir: Path,
    *,
    metrics: dict[str, object] | None = None,
    seed: int = 42,
    started_at: str = "2026-01-01T12:00:00+00:00",
    run_id: str | None = None,
    git_dirty: bool = False,
    model_name: str = "logistic_regression",
) -> None:
    """Write a minimal-but-valid leaf-run tree under ``run_dir``."""
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": run_id if run_id is not None else run_dir.name,
        "started_at": started_at,
        "finished_at": "2026-01-01T12:00:42+00:00",
        "duration_s": 42.0,
        "git": {
            "sha": "0123456789abcdef0123456789abcdef01234567",
            "branch": "main",
            "dirty": git_dirty,
        },
        "uv_lock_sha256": "deadbeef" * 8,
        "python": "3.13.0",
        "platform": "linux-x86_64",
        "toolkit": {"name": "cellclf", "version": "0.1.0"},
        "seed": seed,
        "config_path": "experiments/001_baseline.yaml",
        "config_sha256": "cafebabe" * 8,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    config = {
        "name": "baseline",
        "description": "",
        "model_family": "classification",
        "label": "target",
        "features": ["x1", "x2"],
        "split": {"test_size": 0.2},
        "model": {"name": model_name, "params": {}},
        "seed": seed,
        "calibration": None,
    }
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    if metrics is None:
        metrics = {"accuracy": 0.87, "roc_auc": 0.93}
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_summarize_on_empty_results_dir_writes_placeholder_index(tmp_path: Path) -> None:
    """Zero runs → INDEX.md with a placeholder note and no CSV."""
    results_dir = tmp_path / "results"
    summarize(results_dir)

    index = results_dir / INDEX_FILE
    assert index.is_file()
    text = index.read_text(encoding="utf-8")
    assert "No runs yet" in text
    assert not (results_dir / CSV_FILE).exists()


def test_summarize_writes_results_csv(tmp_path: Path) -> None:
    """A discovered run lands as a row in ``results.csv``."""
    results_dir = tmp_path / "results"
    _write_run(results_dir / "001_baseline")
    summarize(results_dir)

    csv_path = results_dir / CSV_FILE
    assert csv_path.is_file()
    rows = _read_csv(csv_path)
    assert len(rows) == 1
    assert rows[0]["run_id"] == "001_baseline"
    assert rows[0]["model_name"] == "logistic_regression"


def test_summarize_walks_into_sweep_subdirectories(tmp_path: Path) -> None:
    """Nested leaf runs (sweep expansion in #30) are discovered recursively."""
    results_dir = tmp_path / "results"
    _write_run(
        results_dir / "001_baseline" / "seed-1",
        seed=1,
        run_id="001_baseline/seed-1",
    )
    _write_run(
        results_dir / "001_baseline" / "seed-2",
        seed=2,
        run_id="001_baseline/seed-2",
    )
    summarize(results_dir)

    rows = _read_csv(results_dir / CSV_FILE)
    paths = sorted(r["run_path"] for r in rows)
    assert paths == ["001_baseline/seed-1", "001_baseline/seed-2"]


def test_summarize_writes_homogeneous_columns(tmp_path: Path) -> None:
    """All rows share the same column set; a missing metric is an empty cell."""
    results_dir = tmp_path / "results"
    _write_run(results_dir / "001_run", metrics={"accuracy": 0.7})
    _write_run(results_dir / "002_run", metrics={"accuracy": 0.8, "roc_auc": 0.9})
    summarize(results_dir)

    with (results_dir / CSV_FILE).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert reader.fieldnames is not None
        assert "accuracy" in reader.fieldnames
        assert "roc_auc" in reader.fieldnames
    # Row missing roc_auc still has an empty value, not a missing key.
    by_id = {r["run_id"]: r for r in rows}
    assert by_id["001_run"]["roc_auc"] == ""
    assert by_id["002_run"]["roc_auc"] != ""


def test_summarize_skips_runs_missing_artefacts(tmp_path: Path) -> None:
    """A run dir missing ``metrics.json`` is skipped, not fatal."""
    results_dir = tmp_path / "results"
    _write_run(results_dir / "001_complete")

    half_dir = results_dir / "002_half"
    half_dir.mkdir(parents=True)
    (half_dir / "manifest.json").write_text("{}", encoding="utf-8")

    summarize(results_dir)

    rows = _read_csv(results_dir / CSV_FILE)
    assert [r["run_id"] for r in rows] == ["001_complete"]


def test_summarize_ignores_manifestless_run_dir(tmp_path: Path) -> None:
    """A run dir with no ``manifest.json`` produces no row and doesn't crash.

    The most common ``train``-interrupted shape — a directory created
    before the manifest landed — is invisible to the ``manifest.json``
    walk, so it produces no CSV row while the valid runs alongside it
    are still summarized.
    """
    results_dir = tmp_path / "results"
    _write_run(results_dir / "001_complete")
    (results_dir / "002_incomplete" / "figures").mkdir(parents=True)

    summarize(results_dir)

    rows = _read_csv(results_dir / CSV_FILE)
    assert [r["run_id"] for r in rows] == ["001_complete"]


def test_summarize_csv_rows_are_sorted_by_path(tmp_path: Path) -> None:
    """CSV rows sort by ``run_path`` so two summaries diff cleanly."""
    results_dir = tmp_path / "results"
    _write_run(results_dir / "003_third")
    _write_run(results_dir / "001_first")
    _write_run(results_dir / "002_second")
    summarize(results_dir)

    rows = _read_csv(results_dir / CSV_FILE)
    assert [r["run_path"] for r in rows] == ["001_first", "002_second", "003_third"]


def test_summarize_marks_dirty_runs_in_index(tmp_path: Path) -> None:
    """Dirty git state surfaces as a ``(dirty)`` badge in INDEX.md."""
    results_dir = tmp_path / "results"
    _write_run(results_dir / "001_dirty", git_dirty=True)
    summarize(results_dir)

    text = (results_dir / INDEX_FILE).read_text(encoding="utf-8")
    assert "(dirty)" in text


def test_summarize_creates_results_dir_if_missing(tmp_path: Path) -> None:
    """A nonexistent ``results_dir`` is created so the CLI is bare-friendly."""
    results_dir = tmp_path / "fresh-project" / "results"
    assert not results_dir.exists()

    summarize(results_dir)

    assert results_dir.is_dir()
    assert (results_dir / INDEX_FILE).is_file()


@pytest.mark.parametrize(
    "broken,content",
    [
        ("metrics.json", "not-json"),
        ("config.resolved.yaml", "- a\n- b\n"),
    ],
)
def test_summarize_surfaces_parse_errors(tmp_path: Path, broken: str, content: str) -> None:
    """Malformed artefacts raise — silent corruption is worse than crashing."""
    results_dir = tmp_path / "results"
    _write_run(results_dir / "001_broken")
    (results_dir / "001_broken" / broken).write_text(content, encoding="utf-8")

    with pytest.raises((ValueError, json.JSONDecodeError)):
        summarize(results_dir)


def test_summarize_is_idempotent_across_added_runs(tmp_path: Path) -> None:
    """Re-running summarize after a new run lands picks up both rows.

    The canonical workflow is "train, summarize, train more,
    summarize again." A second invocation must clobber and rewrite,
    not append — otherwise an outdated row from the first pass would
    shadow refreshed data.
    """
    results_dir = tmp_path / "results"
    _write_run(results_dir / "001_first")
    summarize(results_dir)

    csv_path = results_dir / CSV_FILE
    first_rows = _read_csv(csv_path)
    assert [r["run_id"] for r in first_rows] == ["001_first"]

    _write_run(results_dir / "002_second")
    summarize(results_dir)

    second_rows = _read_csv(csv_path)
    assert sorted(r["run_id"] for r in second_rows) == ["001_first", "002_second"]
    index_text = (results_dir / INDEX_FILE).read_text(encoding="utf-8")
    assert "001_first" in index_text
    assert "002_second" in index_text
