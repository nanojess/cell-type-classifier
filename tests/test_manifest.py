"""Tests for ``cellclf.manifest``."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cellclf.manifest import (
    GitState,
    RunManifest,
    ToolkitInfo,
    git_state,
    now_utc,
    platform_string,
    python_version,
    sha256_file,
    write_manifest,
)


def _example_manifest() -> RunManifest:
    """Construct a fully-populated `RunManifest` for round-trip tests."""
    return RunManifest(
        run_id="001_baseline",
        started_at=_dt.datetime(2026, 5, 11, 14, 2, 11, tzinfo=_dt.UTC),
        finished_at=_dt.datetime(2026, 5, 11, 14, 2, 23, tzinfo=_dt.UTC),
        duration_s=12.3,
        git=GitState(sha="0" * 40, branch="main", dirty=False),
        uv_lock_sha256="a" * 64,
        python="3.13.0",
        platform="linux-x86_64",
        toolkit=ToolkitInfo(name="cellclf", version="0.1.0"),
        seed=42,
        config_path="experiments/001_baseline.yaml",
        config_sha256="b" * 64,
    )


# ---------------------------------------------------------------------
# RunManifest construction + round-trip.
# ---------------------------------------------------------------------


def test_run_manifest_construction() -> None:
    """Every documented field is required and present after construction."""
    manifest = _example_manifest()
    assert manifest.run_id == "001_baseline"
    assert manifest.git.sha == "0" * 40
    assert manifest.toolkit.name == "cellclf"


def test_run_manifest_json_round_trip(tmp_path: Path) -> None:
    """`write_manifest` → JSON → `model_validate_json` reconstructs the manifest."""
    manifest = _example_manifest()
    path = tmp_path / "out" / "manifest.json"
    write_manifest(manifest, path)
    raw = path.read_text(encoding="utf-8")
    reconstructed = RunManifest.model_validate_json(raw)
    assert reconstructed == manifest


def test_write_manifest_creates_parent_dirs(tmp_path: Path) -> None:
    """Caller doesn't have to mkdir; `write_manifest` handles it."""
    path = tmp_path / "results" / "001_baseline" / "manifest.json"
    write_manifest(_example_manifest(), path)
    assert path.is_file()


def test_write_manifest_writes_pretty_json(tmp_path: Path) -> None:
    """Manifest is indented exactly as `json.dumps(..., indent=2)` would produce.

    Tighter than a `"  " in raw` substring check — that would pass on
    any JSON document that happened to contain two consecutive spaces.
    This pins the actual pretty-print contract.
    """
    path = tmp_path / "manifest.json"
    write_manifest(_example_manifest(), path)
    raw = path.read_text(encoding="utf-8")
    parsed = json.loads(raw)
    assert raw.rstrip("\n") == json.dumps(parsed, indent=2)
    assert raw.endswith("\n")


# ---------------------------------------------------------------------
# Immutability.
# ---------------------------------------------------------------------


def test_run_manifest_is_frozen() -> None:
    """Post-construction mutation raises (CLAUDE.md load-bearing decision)."""
    manifest = _example_manifest()
    with pytest.raises(ValidationError):
        manifest.seed = 99  # type: ignore[misc]


def test_nested_models_are_frozen() -> None:
    """GitState / ToolkitInfo also reject mutation."""
    git = GitState(sha="0" * 40, branch="main", dirty=False)
    with pytest.raises(ValidationError):
        git.dirty = True  # type: ignore[misc]


def test_extra_field_rejected() -> None:
    """`extra='forbid'` rejects unknown keys (typo guard)."""
    with pytest.raises(ValidationError):
        GitState(sha="0" * 40, branch="main", dirty=False, extra="oops")  # type: ignore[call-arg]


# ---------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    """`sha256_file` is identical to `hashlib.sha256(file.read_bytes())`."""
    content = b"the quick brown fox\n"
    path = tmp_path / "sample.bin"
    path.write_bytes(content)
    assert sha256_file(path) == hashlib.sha256(content).hexdigest()


def test_sha256_file_handles_large_files(tmp_path: Path) -> None:
    """A file larger than a single read buffer hashes correctly."""
    content = b"x" * (200 * 1024)
    path = tmp_path / "big.bin"
    path.write_bytes(content)
    assert sha256_file(path) == hashlib.sha256(content).hexdigest()


def test_sha256_file_raises_for_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "nope.bin")


def test_platform_string_has_expected_shape() -> None:
    """`<system>-<machine>`, lowercased system."""
    value = platform_string()
    assert "-" in value
    system_part, machine_part = value.split("-", 1)
    assert system_part == system_part.lower()
    assert machine_part != ""


def test_python_version_matches_running_interpreter() -> None:
    """`python_version` matches `platform.python_version()` exactly."""
    import platform

    assert python_version() == platform.python_version()


def test_now_utc_returns_timezone_aware_datetime() -> None:
    """The manifest timestamps must be timezone-aware."""
    timestamp = now_utc()
    assert timestamp.tzinfo is not None
    assert timestamp.tzinfo.utcoffset(timestamp) == _dt.timedelta(0)


# ---------------------------------------------------------------------
# `git_state` — needs a fake git repo. The fixture builds one in
# `tmp_path` so the test is hermetic.
# ---------------------------------------------------------------------


def _init_repo(repo: Path) -> None:
    """Initialise a hermetic git repo at `repo` with one commit."""
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True)
    (repo / "README.md").write_text("# example\n", encoding="utf-8")
    common_args = [
        "-c",
        "commit.gpgsign=false",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "user.name=test",
    ]
    subprocess.run(["git", *common_args, "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        ["git", *common_args, "commit", "--quiet", "-m", "init"],
        cwd=repo,
        check=True,
    )


def test_git_state_clean_repo(tmp_path: Path) -> None:
    """A fresh repo with one commit reports `dirty=False`."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    state = git_state(repo)
    assert len(state.sha) == 40
    assert state.dirty is False
    # `branch` is whatever the local git config defaults to (`main`,
    # `master`, …). Asserting non-empty avoids coupling the test to
    # the runner's git defaults.
    assert state.branch


def test_git_state_dirty_repo(tmp_path: Path) -> None:
    """A modified work tree reports `dirty=True`."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    (repo / "untracked.txt").write_text("hello\n", encoding="utf-8")
    state = git_state(repo)
    assert state.dirty is True


def test_git_state_detached_head_reports_head_as_branch(tmp_path: Path) -> None:
    """`branch == 'HEAD'` for a detached-HEAD work tree.

    CLAUDE.md "Refuse-on-dirty default" calls detached HEAD out
    explicitly as a state `poe train` refuses to run from. The
    manifest captures it via the literal string ``"HEAD"``, which is
    what ``git rev-parse --abbrev-ref HEAD`` returns when no
    symbolic ref is checked out. Regression test pinning that
    behaviour.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    subprocess.run(
        ["git", "checkout", "--quiet", "--detach", "HEAD"],
        cwd=repo,
        check=True,
    )
    state = git_state(repo)
    assert state.branch == "HEAD"


def test_git_state_raises_for_non_repo(tmp_path: Path) -> None:
    """A path that isn't a git work tree raises a clear error."""
    not_a_repo = tmp_path / "plain"
    not_a_repo.mkdir()
    with pytest.raises(RuntimeError, match="git state"):
        git_state(not_a_repo)


# ---------------------------------------------------------------------
# Pydantic JSON shape — fields land in the documented JSON layout.
# ---------------------------------------------------------------------


def test_manifest_json_layout_matches_design(tmp_path: Path) -> None:
    """JSON serialisation has the documented manifest keys."""
    path = tmp_path / "manifest.json"
    write_manifest(_example_manifest(), path)
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    expected_top_level = {
        "run_id",
        "started_at",
        "finished_at",
        "duration_s",
        "git",
        "uv_lock_sha256",
        "python",
        "platform",
        "toolkit",
        "seed",
        "config_path",
        "config_sha256",
    }
    assert set(data.keys()) == expected_top_level
    assert set(data["git"].keys()) == {"sha", "branch", "dirty"}
    assert set(data["toolkit"].keys()) == {"name", "version"}
