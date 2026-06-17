"""Tests for ``cellclf.figures``."""

from __future__ import annotations

from pathlib import Path

# Importing `figures` selects the `Agg` backend; do it before any other
# matplotlib import to avoid surprising the test runner.
from cellclf import figures


def test_set_defaults_sets_figure_size_and_dpi() -> None:
    """``set_defaults`` applies the documented 7x4.5 / 300 DPI numbers."""
    import matplotlib

    figures.set_defaults()
    assert tuple(matplotlib.rcParams["figure.figsize"]) == (7.0, 4.5)
    assert matplotlib.rcParams["savefig.dpi"] == 300


def test_set_defaults_uses_agg_backend() -> None:
    """The module selects the ``Agg`` backend so figures render headless in CI."""
    import matplotlib

    figures.set_defaults()
    assert matplotlib.get_backend().lower() == "agg"


def test_set_defaults_is_idempotent() -> None:
    """Re-calling ``set_defaults`` replaces the previous settings cleanly."""
    import matplotlib

    figures.set_defaults()
    assert tuple(matplotlib.rcParams["figure.figsize"]) == (7.0, 4.5)
    figures.set_defaults()
    assert tuple(matplotlib.rcParams["figure.figsize"]) == (7.0, 4.5)


def test_save_figure_writes_png_at_expected_path(tmp_path: Path) -> None:
    """``save_figure`` writes a PNG and creates the ``figures/`` subdirectory."""
    import matplotlib.pyplot as plt

    figures.set_defaults()
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 4])
    run_dir = tmp_path / "results" / "001_baseline"
    figures.save_figure(fig, "scatter", run_dir)
    out = run_dir / "figures" / "scatter.png"
    assert out.is_file()
    assert out.stat().st_size > 0


def test_save_figure_closes_figure(tmp_path: Path) -> None:
    """The figure handle is closed after writing so long runs don't leak."""
    import matplotlib.pyplot as plt

    figures.set_defaults()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    figures.save_figure(fig, "fig", tmp_path)
    assert not plt.fignum_exists(fig.number)


#: Every PNG-info key ``save_figure`` is permitted to emit. ``dpi``
#: covers the configured save DPI. Anything else — matplotlib's
#: ``Software`` chunk, a future ``parameters`` chunk, ``tIME``, etc. —
#: would break byte-stable saves, so the test below asserts the *full*
#: key set rather than just the absence of ``Software``.
_ALLOWED_PNG_INFO_KEYS: frozenset[str] = frozenset({"dpi"})


def test_save_figure_strips_extra_png_metadata(tmp_path: Path) -> None:
    """The PNG's text chunks contain only the documented allowlist.

    Byte-stable saves are what ``reproduce.yml`` will compare. The
    ``Software`` chunk encodes the matplotlib version,
    and matplotlib has historically grown other text chunks
    (``parameters``, ``tIME``) — pin the full key set so any new
    upstream chunk fails this test instead of slipping into the bytes
    a downstream reproducibility job compares.
    """
    import matplotlib.pyplot as plt
    from PIL import Image

    figures.set_defaults()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    figures.save_figure(fig, "fig", tmp_path)
    with Image.open(tmp_path / "figures" / "fig.png") as img:
        info_keys = set(img.info.keys())
    extra = info_keys - _ALLOWED_PNG_INFO_KEYS
    assert not extra, f"unexpected PNG info chunks: {extra}"


def test_save_figure_writes_at_configured_dpi(tmp_path: Path) -> None:
    """The saved PNG carries the configured DPI in its DPI metadata."""
    import matplotlib.pyplot as plt
    from PIL import Image

    figures.set_defaults()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    figures.save_figure(fig, "fig", tmp_path)
    with Image.open(tmp_path / "figures" / "fig.png") as img:
        dpi = img.info.get("dpi")
    assert dpi is not None
    assert round(dpi[0]) == 300
    assert round(dpi[1]) == 300


def test_module_exposes_documented_public_surface() -> None:
    """``figures`` ships ``set_defaults`` and ``save_figure``."""
    assert callable(figures.set_defaults)
    assert callable(figures.save_figure)
