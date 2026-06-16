"""Tests for ``cellclf.seeding``."""

from __future__ import annotations

from cellclf.seeding import derive


def test_derive_is_deterministic() -> None:
    """The same `(seed, purpose)` always maps to the same int."""
    assert derive(42, "split") == derive(42, "split")
    assert derive(0, "model") == derive(0, "model")


def test_derive_differs_by_purpose() -> None:
    """Distinct purposes produce distinct derived seeds."""
    assert derive(42, "split") != derive(42, "model")
    assert derive(42, "split") != derive(42, "bootstrap")
    assert derive(42, "model") != derive(42, "bootstrap")


def test_derive_differs_by_seed() -> None:
    """Distinct master seeds produce distinct derived seeds."""
    assert derive(42, "split") != derive(43, "split")
    assert derive(0, "split") != derive(1, "split")


def test_derive_is_independent_of_call_order() -> None:
    """The mapping depends only on the pair, not on call order."""
    a1 = derive(42, "split")
    b1 = derive(42, "model")
    b2 = derive(42, "model")
    a2 = derive(42, "split")
    assert a1 == a2
    assert b1 == b2


def test_derive_returns_int_in_documented_range() -> None:
    """The derived seed fits a 32-bit signed integer."""
    for seed in (0, 1, 42, 1_000_000, -1, -42):
        for purpose in ("split", "model", "bootstrap"):
            value = derive(seed, purpose)
            assert isinstance(value, int)
            assert 0 <= value < 2**31


def test_derive_handles_unicode_purpose() -> None:
    """Non-ASCII purposes hash cleanly via UTF-8 encoding."""
    assert isinstance(derive(42, "résumé"), int)
    assert derive(42, "résumé") == derive(42, "résumé")
    assert derive(42, "résumé") != derive(42, "resume")
