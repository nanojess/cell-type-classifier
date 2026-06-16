"""Emit / verify the project's committed JSON Schemas.

Two Pydantic models are the single source of truth for the YAML the
generated project validates statically:

* ``cellclf.config.ResolvedConfig`` → ``schemas/experiment-config.json``,
  validated against ``experiments/_defaults.yaml`` by ``check-jsonschema``.
* ``cellclf.data_manifest.DataManifest`` → ``schemas/data-manifest.json``,
  validated against ``data/MANIFEST.yaml``.

This script re-emits both committed schema files from those models so
``check-jsonschema`` can validate at the YAML layer — closing the gap
between "the YAML loads cleanly" and "the YAML is shaped the way the
runtime expects" without duplicating the schema definition by hand.

Two modes:

* ``python scripts/emit_schema.py`` (default) — overwrite every committed
  ``schemas/*.json`` with the current models' output. Wired up as
  ``poe regenerate-schema``.
* ``python scripts/emit_schema.py --verify`` — emit each schema in-memory
  and compare against the committed file; exit 1 if any differ. Wired up
  as the ``_verify-schema-current`` step inside ``poe check-all`` so CI
  fails when a model change forgets to re-emit the JSON.

Output is ``json.dumps(..., indent=2, sort_keys=True) + "\\n"`` so the
on-disk bytes are platform-stable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pydantic import BaseModel

# Python adds the script's directory to ``sys.path[0]`` when invoked as
# ``python scripts/emit_schema.py``, not the cwd. Insert the project root
# explicitly so ``from cellclf.config import ResolvedConfig`` resolves against
# the local toolkit package even when this script is run directly (outside the
# installed console entry point).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from cellclf.config import ResolvedConfig  # noqa: E402
from cellclf.data_manifest import DataManifest  # noqa: E402

SCHEMA_DIR = _PROJECT_ROOT / "schemas"

#: The committed schema files and the Pydantic model each is emitted from.
#: Adding a new statically-validated YAML surface means adding one entry
#: here plus a ``check-jsonschema`` step in ``pyproject.toml``.
SCHEMAS: dict[str, type[BaseModel]] = {
    "experiment-config.json": ResolvedConfig,
    "data-manifest.json": DataManifest,
}


def emit_text(model: type[BaseModel]) -> str:
    """Return the on-disk JSON-Schema text for a Pydantic model.

    Sorted keys + 2-space indent + trailing newline. Deterministic so
    the on-disk bytes don't drift between platforms — what ``--verify``
    and the ``_verify-schema-current`` poe step compare against.

    Args:
        model: The Pydantic model class whose schema to serialize.

    Returns:
        The serialized JSON-Schema bytes as a ``str``.
    """
    schema = model.model_json_schema()
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def write_schemas() -> None:
    """Overwrite every committed ``schemas/*.json`` with current model output.

    Side-effect-only — creates ``schemas/`` if missing and returns
    ``None``. Callers (the ``poe regenerate-schema`` task) already know
    the directory.
    """
    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, model in SCHEMAS.items():
        (SCHEMA_DIR / filename).write_text(emit_text(model), encoding="utf-8")


def verify_schemas() -> int:
    """Compare every committed schema against the current emission.

    Returns:
        ``0`` if every file is current, ``1`` if any is missing or stale.
        Mirrors a process-exit-code contract so the caller (``poe`` or CI)
        can wire the result straight into ``sys.exit``.
    """
    stale = False
    for filename, model in SCHEMAS.items():
        path = SCHEMA_DIR / filename
        if not path.exists():
            print(f"{path} is missing; run `poe regenerate-schema`", file=sys.stderr)
            stale = True
            continue
        if emit_text(model) != path.read_text(encoding="utf-8"):
            print(
                f"{path} is stale (out of sync with its Pydantic model). "
                "Run `poe regenerate-schema` and commit the result.",
                file=sys.stderr,
            )
            stale = True
    return 1 if stale else 0


def main(argv: list[str]) -> int:
    """Dispatch on ``argv``.

    Args:
        argv: Process arguments minus the script name (e.g. ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    if argv == ["--verify"]:
        return verify_schemas()
    if not argv:
        write_schemas()
        return 0
    print(
        f"usage: {Path(__file__).name} [--verify]",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
