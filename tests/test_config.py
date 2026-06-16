"""Tests for ``cellclf.config``."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from cellclf.config import (
    ModelConfig,
    ResolvedConfig,
    SplitConfig,
)


def _classification_kwargs(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "baseline",
        "model_family": "classification",
        "label": "target",
        "features": ["f1", "f2"],
        "split": {"test_size": 0.2},
        "model": {"name": "logistic_regression", "params": {"C": 1.0}},
        "seed": 42,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------
# Happy path.
# ---------------------------------------------------------------------


def test_classification_happy_path() -> None:
    """Minimal classification config validates and exposes the fields."""
    cfg = ResolvedConfig(**_classification_kwargs(calibration="sigmoid"))
    assert cfg.model_family == "classification"
    assert cfg.split.test_size == 0.2
    assert cfg.model.name == "logistic_regression"
    assert cfg.model.params == {"C": 1.0}
    assert cfg.calibration == "sigmoid"
    assert cfg.seed == 42


# ---------------------------------------------------------------------
# Error cases.
# ---------------------------------------------------------------------


def test_split_random_state_rejected() -> None:
    """`split.random_state` is not a field — the split seed derives from `seed`.

    CLAUDE.md load-bearing decision: *"`seeding.derive(seed, purpose)
    -> int` is the only way downstream code gets a seed. No
    ``random_state`` in ``split``."*
    """
    with pytest.raises(ValidationError) as exc_info:
        SplitConfig.model_validate({"test_size": 0.2, "random_state": 42})
    assert "random_state" in str(exc_info.value)


def test_extra_top_level_field_rejected() -> None:
    """`extra='forbid'` catches typos like a top-level `model_familly` key."""
    with pytest.raises(ValidationError):
        ResolvedConfig(**_classification_kwargs(unknown_field="oops"))


def test_test_size_out_of_range_rejected() -> None:
    """`test_size` must lie in the open interval (0, 1)."""
    with pytest.raises(ValidationError):
        SplitConfig(test_size=0.0)
    with pytest.raises(ValidationError):
        SplitConfig(test_size=1.0)
    with pytest.raises(ValidationError):
        SplitConfig(test_size=-0.1)


def test_invalid_model_family_rejected() -> None:
    """Only the declared families are accepted."""
    with pytest.raises(ValidationError):
        ResolvedConfig(**_classification_kwargs(model_family="ranking"))


# ---------------------------------------------------------------------
# Immutability.
# ---------------------------------------------------------------------


def test_resolved_config_is_frozen() -> None:
    """Post-construction mutation raises (CLAUDE.md load-bearing decision)."""
    cfg = ResolvedConfig(**_classification_kwargs())
    with pytest.raises(ValidationError):
        cfg.seed = 99  # type: ignore[misc]


def test_split_config_is_frozen() -> None:
    """Nested models are also frozen."""
    split = SplitConfig(test_size=0.2)
    with pytest.raises(ValidationError):
        split.test_size = 0.5  # type: ignore[misc]


def test_model_config_is_frozen() -> None:
    """The model spec, including its params dict slot, is frozen."""
    model = ModelConfig(name="logistic_regression", params={"C": 1.0})
    with pytest.raises(ValidationError):
        model.name = "ridge"  # type: ignore[misc]


# ---------------------------------------------------------------------
# Schema emission — round-trip JSON Schema.
# ---------------------------------------------------------------------


def test_json_schema_emits_family_enum() -> None:
    """`ResolvedConfig.model_json_schema()` produces a parseable schema dict.

    The build-time JSON Schema emission for `check-jsonschema` relies on
    this. A plain dict comes back; downstream tooling decides how to
    serialise.
    """
    schema = ResolvedConfig.model_json_schema()
    assert isinstance(schema, dict)
    # The top-level discriminator field is present in the schema.
    assert "model_family" in schema["properties"]
    # The literal value matches the declared family set. Pydantic may
    # represent a single-value Literal as `const` rather than `enum`.
    family_schema = schema["properties"]["model_family"]
    values = set(family_schema.get("enum", [])) or {family_schema.get("const")}
    assert values == {"classification"}
