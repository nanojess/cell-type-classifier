"""Render ``report.md`` from on-disk per-run artefacts.

A report is produced from ``results/NNN/`` — ``manifest.json``,
``metrics.json``, ``config.resolved.yaml``, and ``figures/*.png``.
``poe report`` reads from ``results/NNN/`` and never retrains: this
module reads from disk only — no sklearn import, no clobber of
``intermediate/`` — so iterating on a template runs in milliseconds.

The template lives next to this module under ``templates/`` and is
resolved relative to this file so the lookup is independent of the
working directory.

:func:`render_report` is side-effect-only and returns ``None`` — the
caller already knows the ``run_dir`` it passed in.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, FileSystemLoader

#: Templates directory bundled into the toolkit package. Resolved
#: relative to this file so the lookup is independent of the working
#: directory.
TEMPLATES_DIR = Path(__file__).parent / "templates"

#: Filename of the Markdown report template under :data:`TEMPLATES_DIR`.
REPORT_TEMPLATE_NAME = "report.md.j2"

#: Filenames :func:`_build_context` reads from a run directory. Figures
#: are listed separately because the ``figures/`` directory is optional
#: (classification draws several; a future family may draw zero).
_MANIFEST_FILE = "manifest.json"
_METRICS_FILE = "metrics.json"
_CONFIG_FILE = "config.resolved.yaml"
_REPORT_FILE = "report.md"
_FIGURES_DIR = "figures"


def _read_json(path: Path) -> dict[str, Any]:
    """Parse ``path`` as JSON and return its top-level mapping."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(
            f"{path} must contain a JSON object at top level, got {type(data).__name__}."
        )
    return data


def _read_yaml(path: Path) -> dict[str, Any]:
    """Parse ``path`` as YAML and return its top-level mapping.

    Rejects ``None`` (empty file), non-mapping payloads, and the empty
    mapping ``{}`` — a valid resolved config always has at least
    ``model_family``, so silently accepting an empty config would let a
    half-empty report look like a successful render.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(
            f"{path} must contain a YAML mapping at top level, got {type(data).__name__}."
        )
    if not data:
        raise ValueError(
            f"{path} is an empty mapping; a resolved config must define at least `model_family`."
        )
    return data


def _list_figures(run_dir: Path) -> list[str]:
    """Return sorted ``figures/*.png`` filenames inside ``run_dir``.

    Names are relative to ``run_dir/figures/`` (no parent path
    components) so a template can embed them as ``figures/<name>``
    without further path manipulation. Returns an empty list when the
    directory is missing.
    """
    figures_dir = run_dir / _FIGURES_DIR
    if not figures_dir.is_dir():
        return []
    return sorted(p.name for p in figures_dir.glob("*.png"))


def _build_context(run_dir: Path) -> dict[str, Any]:
    """Read and validate a run directory into a template context.

    Loads ``manifest.json``, ``metrics.json``, ``config.resolved.yaml``,
    and the ``figures/`` listing from ``run_dir``. Reads from disk only;
    never invokes training and never touches ``run_dir/intermediate/``.

    Args:
        run_dir: Path to a ``results/NNN_<slug>/`` directory written by
            a prior ``train`` invocation. Must contain ``manifest.json``,
            ``metrics.json``, and ``config.resolved.yaml``. ``figures/``
            is optional.

    Returns:
        A mapping with keys ``run_id``, ``manifest``, ``metrics``,
        ``config``, and ``figures`` ready to splat into a Jinja
        ``template.render(**context)`` call.

    Raises:
        FileNotFoundError: If ``run_dir`` is missing any of the three
            required files. The diagnostic names the specific file so
            the consultant can recover (e.g. by re-running ``train``).
    """
    manifest_path = run_dir / _MANIFEST_FILE
    metrics_path = run_dir / _METRICS_FILE
    config_path = run_dir / _CONFIG_FILE
    for required in (manifest_path, metrics_path, config_path):
        if not required.is_file():
            raise FileNotFoundError(
                f"{required} not found; cannot render report. "
                f"Re-run `poe train` against the experiment YAML for this run."
            )

    manifest = _read_json(manifest_path)
    return {
        "run_id": manifest.get("run_id", run_dir.name),
        "manifest": manifest,
        "metrics": _read_json(metrics_path),
        "config": _read_yaml(config_path),
        "figures": _list_figures(run_dir),
    }


def _make_env() -> Environment:
    """Build the Jinja environment used to render the report template.

    ``autoescape=False`` is deliberate: the output is Markdown, not HTML,
    so escaping ``<`` / ``>`` would corrupt the document. Inputs are local
    on-disk artefacts written by ``train``, never untrusted remote
    content. ``keep_trailing_newline=True`` keeps rendered files ending in
    ``\\n`` per POSIX text-file convention.
    """
    return Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=False,
        keep_trailing_newline=True,
    )


def render_report(run_dir: Path) -> None:
    """Render ``run_dir/report.md`` from the run's on-disk artefacts.

    Reads ``manifest.json``, ``metrics.json``, ``config.resolved.yaml``,
    and the contents of ``figures/`` from ``run_dir`` (via
    :func:`_build_context`) and applies the Jinja template at
    ``templates/report.md.j2``. The rendered Markdown is written to
    ``run_dir/report.md``.

    Side-effect-only — returns ``None``. Never invokes training and
    never touches ``run_dir/intermediate/``; safe to call repeatedly
    while iterating on the template.

    Args:
        run_dir: Path to a ``results/NNN_<slug>/`` directory written by
            a prior ``train`` invocation.

    Raises:
        FileNotFoundError: If ``run_dir`` is missing any of the three
            required files.
    """
    context = _build_context(run_dir)
    template = _make_env().get_template(REPORT_TEMPLATE_NAME)
    (run_dir / _REPORT_FILE).write_text(template.render(**context), encoding="utf-8")
