"""Tests for ``cellclf.reports`` — Markdown report rendering.

Imports the real toolkit module in-process and renders against a
synthetic run directory built per-test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from cellclf.reports import (
    REPORT_TEMPLATE_NAME,
    TEMPLATES_DIR,
    render_report,
)

#: Model family this project was instantiated for. Drives the
#: family-specific default metrics shape below.
_MODEL_FAMILY = "classification"


def _write_run_dir(
    run_dir: Path,
    *,
    metrics: dict[str, object] | None = None,
    figures: tuple[str, ...] = (),
    config_overrides: dict[str, object] | None = None,
) -> None:
    """Populate ``run_dir`` with a minimal, valid set of artefacts.

    Imports the toolkit directly and builds the fixture run directory
    in ``tmp_path``.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": run_dir.name,
        "started_at": "2026-01-01T12:00:00+00:00",
        "finished_at": "2026-01-01T12:00:42+00:00",
        "duration_s": 42.0,
        "git": {
            "sha": "0123456789abcdef0123456789abcdef01234567",
            "branch": "main",
            "dirty": False,
        },
        "uv_lock_sha256": "deadbeef" * 8,
        "python": "3.13.0",
        "platform": "linux-x86_64",
        "toolkit": {"name": "cellclf", "version": "0.1.0"},
        "seed": 42,
        "config_path": "experiments/001_baseline.yaml",
        "config_sha256": "cafebabe" * 8,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    config: dict[str, object] = {
        "name": "baseline",
        "description": "Smoke-test baseline used by the report test.",
        "model_family": _MODEL_FAMILY,
        "label": "target",
        "features": ["x1", "x2"],
        "split": {"test_size": 0.2},
        "model": {
            "name": "" if _MODEL_FAMILY == "none" else "logistic_regression",
            "params": {},
        },
        "seed": 42,
        "calibration": None,
    }
    if config_overrides is not None:
        config.update(config_overrides)
    (run_dir / "config.resolved.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    default_metrics: dict[str, object]
    if _MODEL_FAMILY == "none":
        default_metrics = {"mean": 1.23, "std": 0.45}
    elif _MODEL_FAMILY == "classification":
        default_metrics = {"accuracy": 0.87, "roc_auc": 0.93}
    else:
        default_metrics = {"r2": 0.71, "mse": 0.15}
    chosen_metrics = metrics if metrics is not None else default_metrics
    (run_dir / "metrics.json").write_text(json.dumps(chosen_metrics, indent=2), encoding="utf-8")

    if figures:
        figures_dir = run_dir / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        for name in figures:
            (figures_dir / name).write_bytes(b"")


def test_templates_dir_resolves_inside_toolkit_package() -> None:
    """``TEMPLATES_DIR`` lives next to ``reports.py`` and holds the report Jinja."""
    assert TEMPLATES_DIR.is_dir()
    assert (TEMPLATES_DIR / REPORT_TEMPLATE_NAME).is_file()


def test_render_report_writes_report_md(tmp_path: Path) -> None:
    """``render_report`` writes ``report.md`` populated with the run's facts."""
    run_dir = tmp_path / "results" / "001_baseline"
    _write_run_dir(run_dir, figures=("label_distribution.png",))

    render_report(run_dir)

    report_md = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "001_baseline" in report_md
    assert _MODEL_FAMILY in report_md
    assert "label_distribution" in report_md.lower()
    assert "0123456789ab" in report_md


def test_render_report_lists_each_figure_in_filename_order(tmp_path: Path) -> None:
    """Figures render in sorted order so the report is deterministic."""
    run_dir = tmp_path / "results" / "002_figures"
    _write_run_dir(run_dir, figures=("zeta.png", "alpha.png", "mu.png"))

    render_report(run_dir)

    report_md = (run_dir / "report.md").read_text(encoding="utf-8")
    alpha = report_md.index("alpha.png")
    mu = report_md.index("mu.png")
    zeta = report_md.index("zeta.png")
    assert alpha < mu < zeta


def test_render_report_orders_metric_rows_by_key(tmp_path: Path) -> None:
    """Metric rows render in sorted-key order — pins the template's ``| sort``.

    Counterpart to :func:`test_render_report_lists_each_figure_in_filename_order`.
    Feeds metrics in inverse-alphabetical order so a future template
    edit that drops ``metrics.items() | sort`` shows up as an
    inverted assertion.
    """
    run_dir = tmp_path / "results" / "002b_metric_order"
    _write_run_dir(run_dir, metrics={"zeta": 0.1, "alpha": 0.2, "mu": 0.3})

    render_report(run_dir)

    report_md = (run_dir / "report.md").read_text(encoding="utf-8")
    alpha = report_md.index("`alpha`")
    mu = report_md.index("`mu`")
    zeta = report_md.index("`zeta`")
    assert alpha < mu < zeta


def test_render_report_metrics_table_has_no_blank_row(tmp_path: Path) -> None:
    """The first metric row immediately follows the header separator.

    Regression: a Jinja comment between the ``|---|---|`` separator and
    the row loop left a blank line, which Markdown reads as the end of
    the table — splitting it into a one-row table plus loose text.
    """
    run_dir = tmp_path / "results" / "005_metric_table"
    _write_run_dir(run_dir, metrics={"accuracy": 0.87})

    render_report(run_dir)

    report_md = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "|---|---|\n| `accuracy`" in report_md


def test_render_report_handles_zero_figures(tmp_path: Path) -> None:
    """A run dir without a ``figures/`` subdir renders an empty-figures notice."""
    run_dir = tmp_path / "results" / "003_no_figs"
    _write_run_dir(run_dir, figures=())

    render_report(run_dir)

    report_md = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "No figures recorded" in report_md


@pytest.mark.parametrize("missing", ["manifest.json", "metrics.json", "config.resolved.yaml"])
def test_render_report_raises_on_missing_required_file(tmp_path: Path, missing: str) -> None:
    """Each required artefact triggers ``FileNotFoundError`` if absent."""
    run_dir = tmp_path / "results" / "004_missing"
    _write_run_dir(run_dir)
    (run_dir / missing).unlink()

    with pytest.raises(FileNotFoundError, match=missing):
        render_report(run_dir)


def test_render_report_is_safe_to_rerun(tmp_path: Path) -> None:
    """Re-running overwrites ``report.md`` and never touches ``intermediate/``.

    CLAUDE.md load-bearing decision: *"`poe report` reads from
    ``results/NNN/``; it never retrains."* The structural guard is
    that ``reports.py`` does not import ``sklearn``; this is the
    behavioural guard that an ``intermediate/`` cache on disk survives
    a report re-render.
    """
    run_dir = tmp_path / "results" / "006_rerun"
    _write_run_dir(run_dir, figures=("histogram.png",))
    sentinel = run_dir / "intermediate" / "model.joblib"
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_bytes(b"untouched")

    render_report(run_dir)
    first = (run_dir / "report.md").read_text(encoding="utf-8")
    render_report(run_dir)
    second = (run_dir / "report.md").read_text(encoding="utf-8")

    assert first == second
    assert sentinel.read_bytes() == b"untouched"


def test_render_report_rejects_non_mapping_metrics(tmp_path: Path) -> None:
    """``metrics.json`` must be a JSON object — a top-level list is a misconfig."""
    run_dir = tmp_path / "results" / "007_bad_metrics"
    _write_run_dir(run_dir)
    (run_dir / "metrics.json").write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        render_report(run_dir)


def test_render_report_rejects_non_mapping_config(tmp_path: Path) -> None:
    """``config.resolved.yaml`` must be a YAML mapping at top level."""
    run_dir = tmp_path / "results" / "008_bad_config"
    _write_run_dir(run_dir)
    (run_dir / "config.resolved.yaml").write_text("- a\n- b\n", encoding="utf-8")

    with pytest.raises(ValueError, match="YAML mapping"):
        render_report(run_dir)


def test_render_report_rejects_empty_config(tmp_path: Path) -> None:
    """An empty ``config.resolved.yaml`` mapping (``{}``) is rejected.

    A resolved config always defines at least ``model_family``; accepting
    an empty mapping would render a half-empty report that looks like a
    successful run. Counterpart to the non-mapping check above.
    """
    run_dir = tmp_path / "results" / "008b_empty_config"
    _write_run_dir(run_dir)
    (run_dir / "config.resolved.yaml").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="empty mapping"):
        render_report(run_dir)


def test_render_report_handles_dirty_git_state(tmp_path: Path) -> None:
    """A dirty manifest renders a *(dirty)* badge next to the SHA."""
    run_dir = tmp_path / "results" / "009_dirty"
    _write_run_dir(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["git"]["dirty"] = True
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    render_report(run_dir)

    report_md = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "*(dirty)*" in report_md
