"""Tests for ``cellclf.main`` — defopt entry + logging."""

from __future__ import annotations

import contextlib
import logging
import subprocess
import sys
from pathlib import Path

from cellclf.main import LOG_FORMAT, cli, setup_logging


def _python_m_main(*args: str) -> subprocess.CompletedProcess[str]:
    """Run ``python -m cellclf.main`` with the given argv tail."""
    return subprocess.run(
        [sys.executable, "-m", "cellclf.main", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _reset_root_logger() -> None:
    """Remove every handler from the root logger and close any open files."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        with contextlib.suppress(Exception):
            handler.close()
        root.removeHandler(handler)


def test_python_m_main_help_exits_zero() -> None:
    """``python -m cellclf.main --help`` exits 0."""
    result = _python_m_main("--help")
    assert result.returncode == 0, result.stderr


def test_python_m_main_help_lists_every_subcommand() -> None:
    """``--help`` mentions every subcommand registered with defopt."""
    result = _python_m_main("--help")
    assert result.returncode == 0, result.stderr
    combined = result.stdout + result.stderr
    assert "train" in combined
    assert "report" in combined
    assert "summarize" in combined


def test_summarize_subcommand_help_exits_zero() -> None:
    """``summarize --help`` answers without needing a results dir."""
    result = _python_m_main("summarize", "--help")
    assert result.returncode == 0, result.stderr


def test_train_subcommand_help_exits_zero() -> None:
    """The ``train`` subcommand answers ``--help`` (defopt introspection only)."""
    result = _python_m_main("train", "--help")
    assert result.returncode == 0, result.stderr


def test_report_subcommand_help_exits_zero() -> None:
    """The ``report`` subcommand answers ``--help`` (defopt introspection only)."""
    result = _python_m_main("report", "--help")
    assert result.returncode == 0, result.stderr


def test_report_on_missing_run_dir_exits_nonzero(tmp_path: Path) -> None:
    """``report <missing-dir>`` exits non-zero — the run artefacts are required.

    `render_report` raises ``FileNotFoundError`` when ``manifest.json``,
    ``metrics.json``, or ``config.resolved.yaml`` is missing; defopt
    surfaces the exception with a non-zero exit. Catches a regression
    where the report CLI silently no-ops on an empty results dir.
    """
    result = _python_m_main("report", str(tmp_path / "results" / "missing"))
    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert "FileNotFoundError" in combined or "not found" in combined


def test_setup_logging_without_run_log_sends_debug_to_stderr() -> None:
    """No ``run_log`` → no file is written; DEBUG falls back to stderr."""
    _reset_root_logger()
    setup_logging()
    try:
        root = logging.getLogger()
        streams = {
            getattr(h, "stream", None)
            for h in root.handlers
            if isinstance(h, logging.StreamHandler)
        }
        files = [h for h in root.handlers if isinstance(h, logging.FileHandler)]
        assert sys.stdout in streams
        assert sys.stderr in streams
        assert files == []
    finally:
        _reset_root_logger()


def test_setup_logging_with_run_log_writes_to_file(tmp_path: Path) -> None:
    """A ``run_log`` path activates a FileHandler at DEBUG, parents created."""
    _reset_root_logger()
    run_log = tmp_path / "results" / "001_baseline" / "run.log"
    setup_logging(run_log=run_log)
    try:
        root = logging.getLogger()
        file_handlers = [h for h in root.handlers if isinstance(h, logging.FileHandler)]
        assert len(file_handlers) == 1
        assert Path(file_handlers[0].baseFilename) == run_log
        assert file_handlers[0].level == logging.DEBUG
        logging.getLogger("test").debug("hello debug")
        for handler in root.handlers:
            handler.flush()
        assert "hello debug" in run_log.read_text(encoding="utf-8")
    finally:
        _reset_root_logger()


def test_setup_logging_is_idempotent(tmp_path: Path) -> None:
    """Re-calling ``setup_logging`` replaces handlers instead of stacking them."""
    _reset_root_logger()
    setup_logging()
    first_count = len(logging.getLogger().handlers)
    setup_logging()
    second_count = len(logging.getLogger().handlers)
    setup_logging(run_log=tmp_path / "results" / "001_baseline" / "run.log")
    third_count = len(logging.getLogger().handlers)
    try:
        assert first_count == second_count == third_count == 2
    finally:
        _reset_root_logger()


def test_setup_logging_uses_documented_format() -> None:
    """Every handler installed uses ``LOG_FORMAT``."""
    _reset_root_logger()
    setup_logging()
    try:
        for handler in logging.getLogger().handlers:
            assert handler.formatter is not None
            assert handler.formatter._fmt == LOG_FORMAT
    finally:
        _reset_root_logger()


def test_setup_logging_stdout_handler_is_info_level() -> None:
    """stdout handler is INFO+; DEBUG handler is DEBUG+."""
    _reset_root_logger()
    setup_logging()
    try:
        levels = {getattr(h, "stream", None): h.level for h in logging.getLogger().handlers}
        assert levels[sys.stdout] == logging.INFO
        assert levels[sys.stderr] == logging.DEBUG
    finally:
        _reset_root_logger()


def test_cli_is_callable() -> None:
    """``cli`` is importable and callable — guards a regression in the entry."""
    assert callable(cli)


def test_defopt_is_importable() -> None:
    """``import defopt`` succeeds inside the project's venv.

    Canary for a stale ``uv.lock`` where the runtime dep was dropped —
    the ``pyproject.toml`` test covers the dep list but the locked
    environment is what actually resolves at runtime.
    """
    import defopt

    assert hasattr(defopt, "run")
