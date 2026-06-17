"""Tests for ``cellclf.data_manifest``."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from cellclf.data_manifest import DataFile, DataManifest


def _entry(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "path": "data/processed/input.csv",
        "sha256": "9cb5cd5c4fa5fd3413b688aa42f94cf86c2e25249f4aefe15156eaae258f56d2",
        "size": 486,
        "source": "synthetic sample",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------
# Happy path.
# ---------------------------------------------------------------------


def test_full_entry_parses() -> None:
    """A complete entry constructs, with `fetch` defaulting to None."""
    f = DataFile(**_entry())
    assert f.path == "data/processed/input.csv"
    assert f.size == 486
    assert f.fetch is None


def test_optional_fetch_is_kept() -> None:
    """An entry's optional `fetch` command is preserved."""
    f = DataFile(**_entry(fetch="aws s3 cp s3://bucket/key data/raw/input.csv"))
    assert f.fetch is not None and f.fetch.startswith("aws s3 cp")


def test_manifest_with_entries() -> None:
    """A manifest wraps a list of files."""
    manifest = DataManifest(files=[_entry(), _entry(path="data/ref/codes.csv")])
    assert len(manifest.files) == 2
    assert all(isinstance(f, DataFile) for f in manifest.files)


def test_empty_manifest_defaults_to_no_files() -> None:
    """`files` defaults to empty so a fresh engagement validates."""
    assert DataManifest().files == []


# ---------------------------------------------------------------------
# Error cases.
# ---------------------------------------------------------------------


def test_missing_required_key_rejected() -> None:
    """An entry missing `sha256` fails validation."""
    bad = _entry()
    del bad["sha256"]
    with pytest.raises(ValidationError, match="sha256"):
        DataFile(**bad)


def test_negative_size_rejected() -> None:
    """`size` must be non-negative."""
    with pytest.raises(ValidationError):
        DataFile(**_entry(size=-1))


def test_stray_key_rejected() -> None:
    """`extra='forbid'` rejects a typo'd key (e.g. `sha` for `sha256`)."""
    bad = _entry()
    bad["sha"] = bad.pop("sha256")
    with pytest.raises(ValidationError):
        DataFile(**bad)


def test_models_are_frozen() -> None:
    """Models are immutable post-construction (CLAUDE.md load-bearing decision)."""
    f = DataFile(**_entry())
    with pytest.raises(ValidationError):
        f.size = 999  # type: ignore[misc]
