"""Per-run reproducibility manifest.

Every ``poe train`` invocation writes ``results/NNN/manifest.json`` so
any past result is reconstructible from its results directory + Git
history alone.

:func:`write_manifest` is a side-effect-only function returning
``None`` per CLAUDE.md ("Functions have either returns or side effects,
not both"). Callers (``train.py``) already know the path they passed in.

All Pydantic models are ``frozen=True`` — CLAUDE.md load-bearing
decision ("Pydantic models are ``frozen=True`` — never mutate
post-construction"). The manifest is sealed at run end and never
edited; if a re-run is needed, ``poe train`` clobbers the directory
and writes a new manifest.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import platform as _platform
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class GitState(BaseModel):
    """Git state of the work tree at run start.

    Attributes:
        sha: Full 40-char commit SHA at ``HEAD``.
        branch: Symbolic ref name, or ``"HEAD"`` for a detached head.
        dirty: ``True`` if the work tree has modified, staged, or
            untracked files at run start. ``poe train`` refuses to run
            with ``dirty=True`` unless ``--allow-dirty`` is passed
            (#25); the flag is preserved in the manifest either way.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    sha: str
    branch: str
    dirty: bool


class ToolkitInfo(BaseModel):
    """Toolkit package name + version at run start."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    version: str


class RunManifest(BaseModel):
    """Per-run reproducibility manifest.

    Persisted to ``results/NNN/manifest.json`` by :func:`write_manifest`.
    Every field is required — defaults would hide a misconfiguration
    that should fail fast.

    Attributes:
        run_id: Slug of the ``results/NNN/`` directory this manifest
            belongs to (e.g. ``"001_baseline"``).
        started_at: UTC timestamp when the run began. ISO 8601 on disk.
        finished_at: UTC timestamp when the run ended. ISO 8601 on disk.
        duration_s: ``(finished_at - started_at).total_seconds()``.
            Recorded separately so a reader doesn't have to subtract
            two ISO timestamps.
        git: Git state of the work tree at run start.
        uv_lock_sha256: Hex SHA-256 of the project's ``uv.lock`` at run
            start. The lockfile pins every dep, so this hash is the
            most compact single artifact that pins the environment.
        python: Python version string (e.g. ``"3.13.0"``).
        platform: ``<system>-<machine>`` (e.g. ``"linux-x86_64"``).
        toolkit: Toolkit package name + version.
        seed: The single root seed from the experiment config. Every
            downstream RNG seed in the run derived from this via
            :func:`seeding.derive`.
        config_path: Path to the experiment YAML, relative to the
            project root (e.g. ``"experiments/001_baseline.yaml"``).
        config_sha256: Hex SHA-256 of the resolved experiment config
            (the file written to ``results/NNN/config.resolved.yaml``).
            Stable across renames; pinning the *content* not the path.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    started_at: _dt.datetime
    finished_at: _dt.datetime
    duration_s: float
    git: GitState
    uv_lock_sha256: str
    python: str
    platform: str
    toolkit: ToolkitInfo
    seed: int
    config_path: str
    config_sha256: str


def write_manifest(manifest: RunManifest, path: Path) -> None:
    """Serialize ``manifest`` to ``path`` as pretty JSON.

    Side-effect-only — returns ``None``. Creates parent directories
    if missing so the caller doesn't have to ``mkdir(parents=True)``
    before invoking.

    Args:
        manifest: The manifest to persist.
        path: Output file path (typically
            ``results/NNN/manifest.json``).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        manifest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )


def git_state(repo: Path) -> GitState:
    """Read the git state of ``repo`` via ``git`` subprocess calls.

    Args:
        repo: Path to a git work tree (typically the project root).

    Returns:
        A :class:`GitState`. ``dirty`` is ``True`` if
        ``git status --porcelain`` has any output, which covers
        modified, staged, and untracked files.

    Raises:
        RuntimeError: If ``repo`` is not a git work tree, ``git`` is
            not on ``PATH``, or any of the subcommands exits non-zero.
            The cause is preserved via ``__cause__``.
    """
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(f"failed to read git state of {repo}: {exc}") from exc
    return GitState(sha=sha, branch=branch, dirty=bool(status.strip()))


def sha256_file(path: Path) -> str:
    """Return the lowercase hex SHA-256 of ``path``.

    Args:
        path: File to hash.

    Returns:
        Lowercase hex digest.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def platform_string() -> str:
    """Return a short ``<system>-<machine>`` identifier (e.g. ``"linux-x86_64"``).

    Lowercased so the value is stable across platforms that mix
    capitalisation (``Linux`` vs ``Darwin``).
    """
    return f"{_platform.system().lower()}-{_platform.machine()}"


def python_version() -> str:
    """Return the running Python's version (``major.minor.patch``)."""
    return _platform.python_version()


def now_utc() -> _dt.datetime:
    """Return the current UTC timestamp.

    A function (not a module-level constant) so callers can call it
    twice — once before training, once after — and so tests can
    monkeypatch a deterministic clock.
    """
    return _dt.datetime.now(_dt.UTC)
