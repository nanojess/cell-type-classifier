"""Tests for ``cellclf.schemas``."""

from __future__ import annotations

import pandas as pd
import pytest
from pandera.errors import SchemaError

from cellclf.schemas import (
    PredictionFrame,
    input_schema,
    validate,
)


def _prediction_frame() -> pd.DataFrame:
    """A conforming prediction frame (one null score is allowed)."""
    return pd.DataFrame(
        {
            "y_true": [0.0, 1.0, 1.0],
            "y_pred": [0.0, 1.0, 0.0],
            "y_score": [0.1, 0.9, None],
        }
    )


# ----- input_schema factory -------------------------------------------------


def test_input_schema_accepts_conforming_frame() -> None:
    """The label column plus every feature column validates clean."""
    schema = input_schema("target", ["f1", "f2"])
    frame = pd.DataFrame({"target": [0, 1], "f1": [1.0, 2.0], "f2": [3.0, 4.0]})
    schema.validate(frame)


def test_input_schema_allows_extra_columns() -> None:
    """Non-strict: columns beyond label + features pass through untouched."""
    schema = input_schema("target", ["f1"])
    schema.validate(pd.DataFrame({"target": [0, 1], "f1": [1.0, 2.0], "row_id": [10, 11]}))


def test_input_schema_allows_empty_features() -> None:
    """An empty feature list validates the label column alone."""
    schema = input_schema("target", [])
    schema.validate(pd.DataFrame({"target": [1.0, 2.0, 3.0]}))


def test_input_schema_rejects_missing_feature() -> None:
    """A declared feature absent from the frame fails validation."""
    schema = input_schema("target", ["f1", "f2"])
    with pytest.raises(SchemaError):
        schema.validate(pd.DataFrame({"target": [0, 1], "f1": [1.0, 2.0]}))


def test_input_schema_rejects_null_label() -> None:
    """The label column is non-nullable — a missing label is a data error."""
    schema = input_schema("target", ["f1"])
    with pytest.raises(SchemaError):
        schema.validate(pd.DataFrame({"target": [0.0, None], "f1": [1.0, 2.0]}))


def test_input_schema_rejects_label_in_features() -> None:
    """Listing the label among the features is a config error, caught early."""
    with pytest.raises(ValueError, match="must not also appear"):
        input_schema("target", ["target", "f1"])


def test_input_schema_rejects_duplicate_features() -> None:
    """Duplicate feature names are a config error, caught early."""
    with pytest.raises(ValueError, match="features must be unique"):
        input_schema("target", ["f1", "f1"])


# ----- PredictionFrame ------------------------------------------------------


def test_prediction_frame_accepts_conforming() -> None:
    """The minimal y_true / y_pred / y_score shape validates clean."""
    PredictionFrame.validate(_prediction_frame())


def test_prediction_frame_rejects_out_of_range_score() -> None:
    """`y_score` outside [0, 1] is rejected."""
    frame = _prediction_frame()
    frame.loc[0, "y_score"] = 1.5
    with pytest.raises(SchemaError):
        PredictionFrame.validate(frame)


# ----- validate() ------------------------------------------------------------


def test_validate_enforces_schema() -> None:
    """`validate` raises on a frame that violates the schema."""
    frame = _prediction_frame()
    frame.loc[0, "y_score"] = 1.5
    with pytest.raises(SchemaError):
        validate(frame, PredictionFrame)


def test_validate_accepts_schema_object() -> None:
    """`validate` takes a `DataFrameSchema` from the factory, not just a model."""
    schema = input_schema("target", ["f1"])
    validate(pd.DataFrame({"target": [0, 1], "f1": [1.0, 2.0]}), schema)
