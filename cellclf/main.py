"""Defopt CLI entry point + root logging configuration.

``main.py`` dispatches via ``defopt.run({"train": train, ...})`` — an
explicit registry, no auto-discovery. The registry below names every
subcommand the toolkit ships; adding a new one is a one-line edit here
plus a new ``cli/<name>.py``.

Logging convention: ``INFO+`` to stdout, ``DEBUG+`` to
``results/NNN/run.log`` when a run directory is active, falling back to
stderr for ``cli()``-only invocations (e.g. ``--help`` or a subcommand
that exits before opening a results dir). The ``train`` subcommand
reconfigures logging once it knows the run directory by re-calling
:func:`setup_logging` with a path — :func:`setup_logging` is idempotent
and replaces any handlers it previously installed.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import defopt

from cellclf.cli.download import download
from cellclf.cli.report import report
from cellclf.cli.summarize import summarize
from cellclf.cli.train import train

#: Timestamped format shared by every handler so a tail of ``run.log``
#: lines up with the on-stdout INFO stream.
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def setup_logging(run_log: Path | None = None) -> None:
    """Configure root logging for the toolkit.

    INFO and above go to stdout. DEBUG and above go to ``run_log`` when
    a path is supplied (parents created on demand) or to stderr
    otherwise — so a ``cli()`` invocation without an active run
    directory still surfaces debug output instead of dropping it.

    Idempotent: every existing handler on the root logger is removed
    before the configured handlers are installed, so repeated calls
    (notably the ``train`` subcommand's "switch DEBUG to run.log once
    we know the path" handoff) do not accumulate duplicate output.

    Args:
        run_log: Optional path to the per-run log file. Typically
            ``results/NNN/run.log``. Parent directories are created
            if missing.
    """
    formatter = logging.Formatter(LOG_FORMAT)
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.setLevel(logging.DEBUG)

    stdout = logging.StreamHandler(sys.stdout)
    stdout.setLevel(logging.INFO)
    stdout.setFormatter(formatter)
    root.addHandler(stdout)

    debug_handler: logging.Handler
    if run_log is None:
        debug_handler = logging.StreamHandler(sys.stderr)
    else:
        run_log.parent.mkdir(parents=True, exist_ok=True)
        debug_handler = logging.FileHandler(run_log, encoding="utf-8")
    debug_handler.setLevel(logging.DEBUG)
    debug_handler.setFormatter(formatter)
    root.addHandler(debug_handler)


def cli() -> None:
    """Dispatch to a ``cellclf`` subcommand via defopt.

    The registry is explicit and lives in this file — defopt does not
    auto-discover subcommands. Logging is configured up front so any
    output produced before the subcommand opens its own run directory
    (validation errors, ``--help`` messages routed through ``logging``)
    is captured under the standard format.
    """
    setup_logging()
    defopt.run(
        {
            "download": download,
            "train": train,
            "report": report,
            "summarize": summarize,
        }
    )


if __name__ == "__main__":
    cli()
