"""``summarize`` subcommand — cross-run aggregation.

``poe summarize`` walks every leaf run under ``results/`` and produces a
single ``results.csv`` plus a ``results/INDEX.md`` linking each row to
its run directory. The output is fully derived from on-disk artefacts
(``manifest.json``, ``metrics.json``, ``config.resolved.yaml``) — never
re-trains.

A "leaf run" is any directory under ``results_dir`` that contains
all three required artefacts. Sweep expansion produces nested
leaves like ``results/001_baseline/seed-1/C-0.01/`` — the recursive
walk picks them up automatically; parent directories that only hold
nested leaves are skipped.

Per CLAUDE.md ("Functions have either returns or side effects, not
both") :func:`summarize` is side-effect-only and returns ``None``.
"""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# Per-run artefact filenames a leaf run must have to be summarized.
_MANIFEST_FILE = "manifest.json"
_METRICS_FILE = "metrics.json"
_CONFIG_FILE = "config.resolved.yaml"

# Cross-run output filenames.
INDEX_FILE = "INDEX.md"
CSV_FILE = "results.csv"

#: Metadata columns emitted in every CSV before the metric columns.
#: Order is stable across runs so a diff between two summaries
#: highlights only real changes.
_METADATA_COLUMNS: tuple[str, ...] = (
    "run_id",
    "run_path",
    "model_name",
    "seed",
    "started_at",
    "duration_s",
    "git_sha",
    "git_dirty",
    "config_path",
)


@dataclass(frozen=True)
class LeafRun:
    """A single leaf run discovered under ``results_dir``.

    Attributes:
        run_dir: Absolute path to the run directory.
        rel_path: Path relative to ``results_dir`` (used in the
            INDEX.md hyperlink and the ``run_path`` CSV column).
        manifest: Parsed contents of ``manifest.json``.
        metrics: Parsed contents of ``metrics.json``.
        config: Parsed contents of ``config.resolved.yaml``.
    """

    run_dir: Path
    rel_path: Path
    manifest: Mapping[str, Any]
    metrics: Mapping[str, Any]
    config: Mapping[str, Any]


def _read_json(path: Path) -> Mapping[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object at top level.")
    return data


def _read_yaml(path: Path) -> Mapping[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at top level.")
    return data


def _iter_leaf_runs(results_dir: Path) -> Iterator[LeafRun]:
    """Yield every leaf run discovered under ``results_dir``.

    A leaf is any subdirectory containing all three required
    artefact files. The walk descends through ``results_dir/*`` and
    further down (covering sweep nesting like
    ``results/001_baseline/seed-1/``); parent directories that hold
    only nested leaves are skipped, since they have no artefacts of
    their own.

    Partial-run handling:

    * A run dir that has ``manifest.json`` but is missing one of
      ``metrics.json`` / ``config.resolved.yaml`` logs a warning and
      is skipped. A run dir with no ``manifest.json`` at all (a
      ``train`` interrupted before the manifest landed) simply
      produces no row — there is nothing to read.
    * A malformed JSON / YAML payload raises and aborts the run —
      silent corruption is worse than a fatal stop.
    """
    for manifest_path in sorted(results_dir.rglob(_MANIFEST_FILE)):
        run_dir = manifest_path.parent
        metrics_path = run_dir / _METRICS_FILE
        config_path = run_dir / _CONFIG_FILE
        if not (metrics_path.is_file() and config_path.is_file()):
            logger.warning(
                "skipping %s: missing %s or %s",
                run_dir,
                _METRICS_FILE,
                _CONFIG_FILE,
            )
            continue
        yield LeafRun(
            run_dir=run_dir,
            rel_path=run_dir.relative_to(results_dir),
            manifest=_read_json(manifest_path),
            metrics=_read_json(metrics_path),
            config=_read_yaml(config_path),
        )


def _metric_keys(runs: Iterable[LeafRun]) -> list[str]:
    """Sorted union of every metric key across ``runs``."""
    keys: set[str] = set()
    for run in runs:
        keys.update(run.metrics)
    return sorted(keys)


def _format_value(value: object) -> str:
    """Render ``value`` for a CSV cell — stable across runs, no locale leak."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _row_for_run(run: LeafRun, metric_keys: Iterable[str]) -> dict[str, str]:
    """Build the CSV row for ``run`` with stable ordering across metric keys."""
    git = run.manifest.get("git", {}) or {}
    model = run.config.get("model", {}) or {}
    row: dict[str, str] = {
        "run_id": str(run.manifest.get("run_id", run.run_dir.name)),
        "run_path": run.rel_path.as_posix(),
        "model_name": _format_value(model.get("name")),
        "seed": _format_value(run.manifest.get("seed")),
        "started_at": _format_value(run.manifest.get("started_at")),
        "duration_s": _format_value(run.manifest.get("duration_s")),
        "git_sha": _format_value(git.get("sha")),
        "git_dirty": _format_value(git.get("dirty")),
        "config_path": _format_value(run.manifest.get("config_path")),
    }
    for key in metric_keys:
        row[key] = _format_value(run.metrics.get(key))
    return row


def _write_csv(results_dir: Path, runs: list[LeafRun]) -> Path:
    """Write ``results.csv`` and return its path.

    Columns are :data:`_METADATA_COLUMNS` followed by the sorted union
    of metric keys across all runs. Rows are sorted by ``run_path`` for
    stability across re-runs (so a diff between two summaries highlights
    only real changes).
    """
    metric_keys = _metric_keys(runs)
    columns = list(_METADATA_COLUMNS) + metric_keys
    rows = sorted(
        (_row_for_run(r, metric_keys) for r in runs),
        key=lambda r: r["run_path"],
    )
    out = results_dir / CSV_FILE
    with out.open("w", encoding="utf-8", newline="") as f:
        # `extrasaction` left at its default `"raise"` so a future
        # refactor that adds a column to `_row_for_run` without
        # updating `_METADATA_COLUMNS` (or the metric-keys union)
        # surfaces loudly instead of silently dropping the cell.
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out


def _render_index(results_dir: Path, runs: list[LeafRun]) -> Path:
    """Write ``results/INDEX.md`` as a single run table and return its path.

    Empty input renders an INDEX.md with a placeholder note rather
    than crashing.
    """
    lines: list[str] = ["# Results index", ""]
    if not runs:
        lines.append(
            "*No runs yet — `poe train experiments/NNN_<slug>.yaml` produces the first row.*"
        )
        lines.append("")
    else:
        ordered = sorted(runs, key=lambda r: r.rel_path.as_posix())
        lines.append(f"[{CSV_FILE}]({CSV_FILE}) — {len(ordered)} run(s).")
        lines.append("")
        # Unit lives in the column header so a missing `duration_s`
        # field renders as an empty cell rather than a dangling `s`.
        lines.append("| Run | Started | Duration (s) | Seed | Git | Config |")
        lines.append("|---|---|---|---|---|---|")
        for run in ordered:
            git = run.manifest.get("git", {}) or {}
            sha = _format_value(git.get("sha"))
            sha_short = sha[:12] if sha else ""
            dirty_marker = " (dirty)" if git.get("dirty") else ""
            duration = _format_value(run.manifest.get("duration_s"))
            seed = _format_value(run.manifest.get("seed"))
            started = _format_value(run.manifest.get("started_at"))
            config_path = _format_value(run.manifest.get("config_path"))
            rel = run.rel_path.as_posix()
            lines.append(
                f"| [`{rel}`]({rel}/) | {started} | {duration} | "
                f"{seed} | `{sha_short}`{dirty_marker} | `{config_path}` |"
            )
        lines.append("")
    out = results_dir / INDEX_FILE
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def summarize(results_dir: Path = Path("results")) -> None:
    """Refresh the cross-run summary under ``results_dir``.

    Walks every leaf run under ``results_dir`` (recursively, so sweep
    sub-runs are picked up) and writes ``results.csv`` plus a flat
    ``INDEX.md``. Side-effect-only — returns ``None``.

    Behaviour at the empty edge: an empty / nonexistent ``results_dir``
    produces only an ``INDEX.md`` with a placeholder note, no CSV, no
    crash. A run dir missing one of the required artefacts logs a
    warning and is skipped — since a `train` interrupted mid-run leaves
    a half-populated directory.

    Args:
        results_dir: Path to the project's ``results/`` directory.
            Defaults to ``Path("results")`` so the bare CLI
            invocation ``poe summarize`` "does the right thing" from
            the project root. **Created on demand if missing** —
            handy before any run lands, but be aware
            that ``poe summarize /tmp/typo`` will happily materialise
            ``/tmp/typo/INDEX.md`` rather than erroring.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    runs = list(_iter_leaf_runs(results_dir))

    if runs:
        _write_csv(results_dir, runs)
    _render_index(results_dir, runs)
    logger.info("summarize: %d run(s)", len(runs))
