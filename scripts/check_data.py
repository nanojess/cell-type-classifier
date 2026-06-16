"""Verify ``data/MANIFEST.yaml`` against on-disk file hashes.

Every committed input under ``data/processed/`` or ``data/ref/`` is tracked in
``data/MANIFEST.yaml`` with a SHA-256, size, and provenance. This
script walks the manifest and asserts every declared file:

  * exists at the declared ``path``;
  * has a SHA-256 matching the declared ``sha256``.

Exits 0 when everything matches (with a one-line stdout summary), or
1 with a stderr report of every entry that failed. Wired up as
``poe check-data`` and called by ``poe check-all`` so a divergence
between the committed manifest and on-disk data fails CI before it
poisons a training run.

The first commit ships a manifest with an empty ``files: []`` list —
every check passes with "0 entries OK" until the first real input is
added.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import yaml

# Python puts the script's directory on ``sys.path[0]`` — not the cwd —
# when invoked as ``python scripts/check_data.py``. Resolve the project
# root from the file location so the script works under both
# ``poe check-data`` (invoked from the project root) and arbitrary
# invocations (e.g. ``python /path/to/scripts/check_data.py``).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_PATH = _PROJECT_ROOT / "data" / "MANIFEST.yaml"


def sha256_file(path: Path) -> str:
    """Return the lowercase hex SHA-256 of ``path``.

    Mirrors the helper in ``cellclf/manifest.py`` — duplicated rather
    than imported so the script stays self-contained and runnable
    without the toolkit package on ``sys.path``.

    Args:
        path: File to hash.

    Returns:
        The lowercase hex digest.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_entries(entries: list[dict[str, Any]], project_root: Path) -> list[str]:
    """Validate each manifest entry and return a list of error messages.

    Args:
        entries: The parsed ``files:`` list from ``data/MANIFEST.yaml``.
        project_root: Root the entries' ``path`` values are resolved
            relative to (the directory containing ``data/``).

    Returns:
        A list of error messages — empty when every entry matches its
        on-disk file.
    """
    errors: list[str] = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"entry #{i}: expected mapping, got {type(entry).__name__}")
            continue
        path_str = entry.get("path")
        expected_sha = entry.get("sha256")
        if not path_str or not isinstance(path_str, str):
            errors.append(f"entry #{i}: missing or non-string `path`")
            continue
        if not expected_sha or not isinstance(expected_sha, str):
            errors.append(f"{path_str}: missing or non-string `sha256`")
            continue
        file_path = project_root / path_str
        if not file_path.is_file():
            errors.append(
                f"{path_str}: file missing on disk (manifest expects sha256={expected_sha})"
            )
            continue
        actual_sha = sha256_file(file_path)
        # Normalise both sides: hashlib emits lowercase, but pasted
        # hashes come from a range of tools that may upper-case the
        # digest (Windows `certutil`, some web checksum widgets) or
        # leave trailing whitespace from a copy-paste. The hex content
        # is what counts, not its presentation.
        if actual_sha.lower() != expected_sha.strip().lower():
            errors.append(
                f"{path_str}: sha256 mismatch (expected {expected_sha}, got {actual_sha})"
            )
    return errors


def check_manifest(manifest_path: Path = MANIFEST_PATH) -> int:
    """Run the full ``data/MANIFEST.yaml`` check and return a process exit code.

    Args:
        manifest_path: Path to ``data/MANIFEST.yaml``. Defaults to the
            project-root-relative path resolved at module load.

    Returns:
        ``0`` if every entry matches; ``1`` on any failure (missing
        manifest, malformed structure, missing file, sha mismatch).
    """
    if not manifest_path.is_file():
        print(f"{manifest_path}: not found", file=sys.stderr)
        return 1

    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        print(
            f"{manifest_path}: top level must be a mapping with a `files:` key",
            file=sys.stderr,
        )
        return 1

    entries_raw = raw.get("files") or []
    if not isinstance(entries_raw, list):
        print(
            f"{manifest_path}: `files:` must be a list, got {type(entries_raw).__name__}",
            file=sys.stderr,
        )
        return 1

    errors = check_entries(entries_raw, manifest_path.parent.parent)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        print(
            f"check-data: {len(errors)} of {len(entries_raw)} entries failed",
            file=sys.stderr,
        )
        return 1
    print(f"check-data: {len(entries_raw)} entries OK")
    return 0


if __name__ == "__main__":
    sys.exit(check_manifest())
