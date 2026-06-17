"""``report`` subcommand — Markdown report from a results directory.

``poe report results/NNN/`` renders ``report.md`` from the on-disk
artefacts written by a prior ``train`` run, without ever re-invoking
training. The body is a one-line delegation to
:func:`cellclf.reports.render_report` so the
read-only / never-retrains property is structurally enforced — this
module imports neither ``train`` nor any model-fitting library.
"""

from __future__ import annotations

from pathlib import Path

from cellclf.reports import render_report


def report(run_dir: Path) -> None:
    """Render ``run_dir/report.md`` from a previously completed run.

    Reads ``manifest.json``, ``metrics.json``, ``config.resolved.yaml``,
    and ``figures/`` from ``run_dir`` and writes ``report.md`` next to
    them. Never invokes training; safe to re-run while iterating on
    the Markdown template.

    Args:
        run_dir: Path to a ``results/NNN_<slug>/`` directory written
            by a prior ``train`` invocation.

    Raises:
        FileNotFoundError: If ``run_dir`` is missing any of the
            required train-time artefacts.
    """
    render_report(run_dir)
