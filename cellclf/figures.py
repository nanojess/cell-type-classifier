"""Figure-rendering conventions for the toolkit.

Figures are PNGs in ``results/NNN/figures/``, rendered with
**matplotlib + seaborn**. This module owns the conventions — theme,
DPI, figure size, deterministic colours, and byte-stable saves — so
callers in ``train`` / ``report`` don't have to repeat them.

Two surfaces:

* :func:`set_defaults` — apply the seaborn theme + matplotlib rcParams.
* :func:`save_figure` — byte-stable PNG writer. Strips the matplotlib
  ``"Software"`` PNG-text chunk so two runs at the same commit hash
  produce identical bytes.

The ``Agg`` matplotlib backend is selected up front so the module
imports cleanly under CI's headless environment — selecting it after
``pyplot`` has already initialised a non-Agg backend would silently
no-op. Importing this module is therefore a one-way switch: tests
that need an interactive backend must not import it.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

# `matplotlib.use("Agg")` must run before the first `pyplot` import.
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure

#: Default palette name. ``"deep"`` is seaborn's recommended
#: qualitative palette and is colour-blind friendly.
_PALETTE_NAME = "deep"

#: Default seaborn style. ``"whitegrid"`` reads well in print.
_STYLE_NAME = "whitegrid"


def set_defaults() -> None:
    """Apply the toolkit's figure conventions (sizes a Markdown report at 300 DPI).

    Side-effect-only — mutates the matplotlib rcParams and seaborn
    theme. Safe to call repeatedly; each call replaces the previous
    settings rather than accumulating them.
    """
    sns.set_theme(style=_STYLE_NAME, palette=_PALETTE_NAME, context="notebook")
    plt.rcParams["figure.figsize"] = (7.0, 4.5)
    plt.rcParams["savefig.dpi"] = 300


def save_figure(fig: Figure, name: str, run_dir: Path) -> None:
    """Save ``fig`` to ``run_dir/figures/<name>.png`` and close it.

    Side-effect-only. Writes at the DPI configured by the active
    variant (see :func:`set_defaults`), with ``bbox_inches="tight"``
    so the figure crops to its actual content. Sets
    ``metadata={"Software": None}`` so matplotlib's default PNG-text
    chunk (which encodes its own version number) is stripped — two
    runs at the same commit hash then produce byte-identical PNGs.

    Closes ``fig`` after writing so a long run doesn't leak figure
    handles. Callers that want to inspect the figure should do so
    before calling.

    Args:
        fig: The matplotlib :class:`Figure` to save.
        name: File-stem under ``run_dir/figures/``. The ``.png``
            extension is appended; callers pass e.g. ``"roc_curve"``,
            not ``"roc_curve.png"``.
        run_dir: Path to a ``results/NNN_<slug>/`` directory. The
            ``figures/`` subdirectory is created if missing.
    """
    figures_dir = run_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    out = figures_dir / f"{name}.png"
    fig.savefig(out, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
