"""Assert bit-stable reproducibility of the baseline run.

Drives the optional ``.github/workflows/reproduce.yml`` gate: after
``poe train experiments/001_baseline.yaml`` writes ``results/001_baseline/``,
this script extracts the *stable* subset of that run and compares it to a
committed reference at ``tests/reproduce_baseline.json``.

The stable subset is the full ``metrics.json`` (the fitted result) plus the
``config_sha256`` and ``seed`` from ``manifest.json`` — the inputs that
determine the result. The volatile manifest fields (timing, git sha/branch/
dirty, host, python, platform) are excluded: they change every run and say
nothing about whether the result reproduced.

Two modes (mirroring ``emit_schema.py``'s argv-dispatch + exit-code
contract):

* ``python scripts/check_reproducibility.py`` (default) — compare the latest
  baseline run against the committed reference. Exit 0 on a match, 1 on a
  divergence or a missing run/reference (with a clear stderr message).
* ``python scripts/check_reproducibility.py --update`` — (re)write the
  reference from the latest baseline run. Run this once when enabling the
  workflow, and again whenever an intended change to the baseline result
  lands; commit the updated ``tests/reproduce_baseline.json``. If no baseline
  run exists yet, it exits 1 with the same "train first" guidance the default
  mode gives rather than raising.

Self-contained — no toolkit import — so ``python scripts/...`` runs without
the toolkit package on ``sys.path`` (the generated project is not installed
as a distribution).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Python adds the script's directory to ``sys.path[0]`` when invoked as
# ``python scripts/check_reproducibility.py``, not the cwd. Resolve the
# project root from the file location so the script works from any cwd.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: The baseline run directory a fresh `poe train experiments/001_baseline.yaml`
#: writes (no sweep axes, so it lands directly in `results/001_baseline/`).
RUN_DIR = _PROJECT_ROOT / "results" / "001_baseline"

#: Committed reference the run is compared against. Lives under `tests/` so it
#: travels with the suite; it is committed (not gitignored) — it *is* the
#: reproducibility contract.
REFERENCE_PATH = _PROJECT_ROOT / "tests" / "reproduce_baseline.json"

#: Manifest fields that are stable across re-runs of the same config + lock.
#: Everything else in the manifest (timing, git, host, python, platform) is
#: run-specific and excluded from the reproducibility assertion.
_STABLE_MANIFEST_FIELDS = ("config_sha256", "seed")


def extract_stable_subset(run_dir: Path = RUN_DIR) -> dict[str, Any]:
    """Return the reproducibility-relevant subset of a run directory.

    Args:
        run_dir: A ``results/NNN/`` directory containing ``metrics.json``
            and ``manifest.json``.

    Returns:
        A mapping with the full ``metrics`` and the stable manifest fields
        (``config_sha256``, ``seed``) that were present.

    Raises:
        FileNotFoundError: If ``metrics.json`` or ``manifest.json`` is
            absent from ``run_dir``.
    """
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    subset: dict[str, Any] = {"metrics": metrics}
    for field in _STABLE_MANIFEST_FIELDS:
        if field in manifest:
            subset[field] = manifest[field]
    return subset


def canonical(subset: dict[str, Any]) -> str:
    """Serialize ``subset`` to deterministic JSON (sorted keys, trailing newline).

    Args:
        subset: The stable subset from :func:`extract_stable_subset`.

    Returns:
        The canonical JSON text — what gets written to and compared
        against the reference, so on-disk bytes don't drift.
    """
    return json.dumps(subset, indent=2, sort_keys=True) + "\n"


def write_reference(run_dir: Path = RUN_DIR, reference_path: Path = REFERENCE_PATH) -> None:
    """(Re)write the committed reference from the latest baseline run.

    Side-effect-only — returns ``None``. Creates the parent directory if
    missing. Callers (the ``--update`` path) already know the path.

    Args:
        run_dir: The baseline run directory to capture.
        reference_path: Where the reference is written.
    """
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.write_text(canonical(extract_stable_subset(run_dir)), encoding="utf-8")


def _train_first_message(run_dir: Path) -> str:
    """Return the guided "train the baseline first" diagnostic for ``run_dir``.

    Shared by :func:`compare` and the ``--update`` path so both surface the
    same message instead of an unhandled ``FileNotFoundError`` when no
    baseline run exists yet.

    Args:
        run_dir: The baseline run directory expected to hold ``metrics.json``.

    Returns:
        The stderr message pointing the user at ``poe train``.
    """
    return f"{run_dir}/metrics.json not found; run `poe train experiments/001_baseline.yaml` first"


def compare(run_dir: Path = RUN_DIR, reference_path: Path = REFERENCE_PATH) -> int:
    """Compare the latest baseline run against the committed reference.

    Args:
        run_dir: The baseline run directory to check.
        reference_path: The committed reference to compare against.

    Returns:
        ``0`` if the stable subset matches the reference; ``1`` if the run
        is missing, the reference is missing, or the two diverge. Mirrors a
        process-exit-code contract so the caller can wire it into
        ``sys.exit``.
    """
    if not (run_dir / "metrics.json").is_file():
        print(_train_first_message(run_dir), file=sys.stderr)
        return 1
    if not reference_path.is_file():
        print(
            f"{reference_path} not found; generate it with "
            "`python scripts/check_reproducibility.py --update` and commit it",
            file=sys.stderr,
        )
        return 1
    expected = reference_path.read_text(encoding="utf-8")
    actual = canonical(extract_stable_subset(run_dir))
    if expected == actual:
        print("reproducibility: baseline matches the committed reference")
        return 0
    print(
        "reproducibility: baseline DIVERGED from the committed reference.\n"
        "If this change is intended, regenerate with "
        "`python scripts/check_reproducibility.py --update` and commit.\n"
        f"--- expected ({reference_path.name}) ---\n{expected}"
        f"--- actual (results/001_baseline) ---\n{actual}",
        file=sys.stderr,
    )
    return 1


def main(argv: list[str]) -> int:
    """Dispatch on ``argv``.

    Args:
        argv: Process arguments minus the script name (e.g. ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    if argv == ["--update"]:
        if not (RUN_DIR / "metrics.json").is_file():
            print(_train_first_message(RUN_DIR), file=sys.stderr)
            return 1
        write_reference()
        print(f"wrote {REFERENCE_PATH}")
        return 0
    if not argv:
        return compare()
    print(
        f"usage: {Path(__file__).name} [--update]",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
