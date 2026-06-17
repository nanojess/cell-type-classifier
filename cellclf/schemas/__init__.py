"""Pandera dataframe-shape schemas for the toolkit's data flow.

Dataframe shapes are validated with **Pandera**. Row-level record
validation (Pydantic) is intentionally *not* used here — Pydantic stays
scoped to the experiment config (``config.py``) and the run manifest
(``manifest.py``).

Three surfaces live in this package:

* :func:`input_schema` — a factory that builds the schema for the *input
  frame* loaded from ``data/``. Its columns are config-driven (the
  experiment's ``label`` + ``features``), so it can't be a static class.
* :class:`PredictionFrame` — a class-based
  :class:`pandera.pandas.DataFrameModel` for the fixed-shape predictions
  frame the toolkit caches under ``results/NNN/intermediate/`` and reads
  back when rendering the report.
* :func:`validate` — the single entry point ``train`` / ``report`` call at
  each frame boundary.

The frame carries *model-space* values — a classification label is the
integer class index the estimator emits, not the original category — so a
single float-typed contract describes it.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

#: Logical name carried on the input-frame schema so a validation failure
#: points at the input boundary specifically in pandera's error output.
_INPUT_FRAME_NAME = "input_frame"


def input_schema(label: str, features: Sequence[str]) -> pa.DataFrameSchema:
    """Build the input-frame schema from an experiment's ``label`` + ``features``.

    The input frame is whatever ``train`` loads from ``data/`` before
    splitting. Its columns are config-driven, so the schema is built per run
    rather than declared as a static :class:`pandera.pandas.DataFrameModel`.

    The schema requires the label column (non-nullable — a missing label is a
    data error at this boundary) and every feature column (nullable — missing
    feature values pass through to downstream imputation). It is **non-strict**
    so unused columns (row ids, timestamps, candidate features) pass through
    untouched, and dtypes are left unconstrained because they vary by
    engagement; tighten per project by composing onto the returned schema.

    Args:
        label: Name of the label column. Must not also appear in ``features``.
        features: Feature column names.

    Returns:
        A :class:`pandera.pandas.DataFrameSchema` requiring ``label`` and each
        feature column.

    Raises:
        ValueError: If ``label`` also appears in ``features``, or if
            ``features`` contains duplicate names. Both are config-shape
            errors rather than data errors, so they surface here at
            schema-build time rather than at validation time.
    """
    feature_list = list(features)
    if label in feature_list:
        raise ValueError(f"label {label!r} must not also appear in features {feature_list!r}")
    if len(set(feature_list)) != len(feature_list):
        raise ValueError(f"features must be unique, got {feature_list!r}")
    columns: dict[str, pa.Column] = {label: pa.Column(nullable=False, required=True)}
    for feature in feature_list:
        columns[feature] = pa.Column(nullable=True, required=True)
    return pa.DataFrameSchema(columns, strict=False, coerce=False, name=_INPUT_FRAME_NAME)


class PredictionFrame(pa.DataFrameModel):
    """Per-row predictions cached under ``results/NNN/intermediate/``.

    One row per scored observation. Values are model-space: integer class
    indices. ``y_score`` holds the positive-class probability for binary
    tasks and is null otherwise (multi-class).
    """

    y_true: Series[float] = pa.Field(coerce=True, description="Observed (model-space) label.")
    y_pred: Series[float] = pa.Field(coerce=True, description="Predicted (model-space) value.")
    y_score: Series[float] = pa.Field(
        nullable=True,
        ge=0.0,
        le=1.0,
        coerce=True,
        description="Positive-class probability in [0, 1]; null when not applicable.",
    )

    class Config:
        """Allow extra bookkeeping columns (fold id, sweep axis, ...)."""

        strict = False
        coerce = True


#: A concrete schema or a model class — both describe a frame and both
#: normalize to a :class:`pandera.pandas.DataFrameSchema` for validation.
SchemaLike = pa.DataFrameSchema | type[pa.DataFrameModel]


def _as_schema(schema: SchemaLike) -> pa.DataFrameSchema:
    """Normalize a schema-or-model to a concrete ``DataFrameSchema``."""
    if isinstance(schema, pa.DataFrameSchema):
        return schema
    return schema.to_schema()


def validate(frame: pd.DataFrame, schema: SchemaLike) -> pd.DataFrame:
    """Validate ``frame`` against ``schema`` at a train/report boundary.

    The single validation entry point for the toolkit. Accepts either a
    :class:`pandera.pandas.DataFrameSchema` (e.g. from :func:`input_schema`)
    or a :class:`pandera.pandas.DataFrameModel` subclass
    (:class:`PredictionFrame`).

    Args:
        frame: The dataframe to validate.
        schema: The schema or model class describing the expected shape.

    Returns:
        The validated frame. The model frames return a dtype-coerced copy
        and the input schema returns the frame unchanged (no coercion);
        either way callers can write ``frame = validate(frame, ...)``.

    Raises:
        pandera.errors.SchemaError: If ``frame`` violates ``schema``.
    """
    return _as_schema(schema).validate(frame)
