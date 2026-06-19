"""Schema for ``data/MANIFEST.yaml`` — the input-data inventory.

This Pydantic model is the single source of truth for the *shape* of
``data/MANIFEST.yaml``; the JSON Schema consumed by ``check-jsonschema``
is emitted from it at build time by ``scripts/emit_schema.py`` (the same
machinery that emits the experiment-config schema from
``cellclf/config.py``). It mirrors the inline schema
documented in ``data/MANIFEST.yaml``'s header comment so the two can't
drift.

The split of responsibility with ``scripts/check_data.py`` is deliberate:

  * **Shape** — required keys, value types, no stray keys — is validated
    statically by ``check-jsonschema`` against the emitted schema, as part
    of ``poe check-all``.
  * **Integrity** — that each listed file exists on disk and its SHA-256
    matches — stays in ``scripts/check_data.py`` (``poe check-data``), which
    is intentionally self-contained and does not import this toolkit.

So a malformed manifest (a typo'd key, a wrong type) fails the schema gate
with a clear message before ``check-data`` ever hashes a byte.

All models are ``frozen=True`` per CLAUDE.md's load-bearing decision
("Pydantic models are ``frozen=True`` — never mutate post-construction").
``extra="forbid"`` rejects unknown keys so a typo surfaces as a validation
error rather than silently no-op-ing — the same stance ``config.py`` takes.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class DataFile(BaseModel):
    """One committed input file under ``data/processed/`` or ``data/ref/``.

    (Downloaded source data under ``data/raw/`` stays gitignored and is
    reproduced via ``fetch:`` rather than tracked here.)

    Attributes:
        path: Repo-relative path, e.g. ``data/processed/input.csv``.
        sha256: Hex SHA-256 of the file at ``path``. Integrity-checked
            against the on-disk file by ``scripts/check_data.py``.
        size: File size in bytes.
        source: Provenance — free-form, but canonically a URL,
            ``s3://<bucket>/<key>``, or ``collaborator handoff YYYY-MM-DD``.
        fetch: Optional shell command that reproduces ``path`` from
            ``source`` (run from the repo root).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(description="Repo-relative path to the input file.")
    sha256: str = Field(description="Hex SHA-256 of the file at `path`.")
    size: int = Field(ge=0, description="File size in bytes.")
    source: str = Field(description="Provenance of the file (URL, bucket, handoff date).")
    fetch: str | None = Field(
        default=None,
        description="Optional shell command reproducing `path` from `source`.",
    )


class DataManifest(BaseModel):
    """Top-level ``data/MANIFEST.yaml`` document.

    Attributes:
        files: Every tracked input file. Defaults to empty so a manifest
            with no inputs yet validates — the first commit may
            legitimately ship ``files: []``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    files: list[DataFile] = Field(
        default_factory=list,
        description="Tracked input files; one entry per file under data/.",
    )
