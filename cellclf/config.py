"""Experiment-config schema — the single source of truth.

The Pydantic model defined here is the canonical experiment-config
schema; the JSON Schema consumed by ``check-jsonschema`` is emitted
from it at build time — one source of truth.

All models are ``frozen=True`` per CLAUDE.md's load-bearing decision
("Pydantic models are ``frozen=True`` — never mutate
post-construction"). Sweep expansion happens at the dict layer
BEFORE :class:`ResolvedConfig` is constructed — one immutable
``ResolvedConfig`` per leaf run.

This analysis is classification-only, so the schema is a single flat
:class:`ResolvedConfig` with no cross-field validator. ``calibration``
is always meaningful here and is applied unconditionally by ``train``;
there is no rule restricting it to a subset of families (there is only
one family). A future multi-family build would add a discriminator and,
if needed, a cross-field validator — neither exists today.

``extra="forbid"`` on every model rejects unknown keys upfront so a
typo in a YAML field — e.g. the historical ``split.random_state``,
which CLAUDE.md explicitly drops — surfaces as a validation error
rather than silently no-op-ing. Per CLAUDE.md: *"`seeding.derive(seed,
purpose) -> int` is the only way downstream code gets a seed. No
``random_state`` in ``split``."*
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

#: Probability-calibration methods supported by sklearn's
#: ``CalibratedClassifierCV``. Constrained to a Literal so the JSON
#: Schema rejects misspellings (``"sigmoidal"``) early.
Calibration = Literal["sigmoid", "isotonic"]


class SplitConfig(BaseModel):
    """Train/test split parameters.

    The split has no ``random_state`` field by design. Per CLAUDE.md's
    load-bearing decision the split seed is derived from the run's
    single ``seed`` via ``seeding.derive(seed, "split")``; exposing a
    second seed would let two experiment YAMLs with identical
    ``seed:`` produce diverging splits, defeating reproducibility.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    test_size: float = Field(
        gt=0,
        lt=1,
        description="Fraction of rows reserved for the test set; in (0, 1).",
    )


class ModelConfig(BaseModel):
    """Estimator selection + hyperparameters.

    ``name`` is the sklearn estimator key (e.g. ``logistic_regression``).

    ``params`` leaf values may be lists, which the loader expands to
    the Cartesian product across runs at the dict layer — one
    ``ResolvedConfig`` per leaf run. By the time this model is
    constructed, every list has been resolved to a scalar.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(
        description="sklearn estimator key (e.g. 'logistic_regression').",
    )
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Hyperparameters passed verbatim to the estimator.",
    )


class ResolvedConfig(BaseModel):
    """Resolved per-run experiment configuration.

    The product of ``experiments/_defaults.yaml`` deep-merged with one
    ``experiments/NNN_<slug>.yaml``, with every sweep axis already
    expanded to a single scalar — one :class:`ResolvedConfig` per leaf
    run. Persisted to ``results/NNN/config.resolved.yaml`` so each run
    is recoverable from its results directory alone.

    Attributes:
        name: Short experiment name; surfaces in LOG.md and the report.
        description: Free-text description; surfaces in the report.
        label: Label column name against the input frame loaded from
            ``data/``.
        input: Input-frame path the run trains on, relative to the
            project root (or absolute). Defaults to the conventional
            committed sample; set it per experiment to train on a
            different committed frame.
        features: Feature column names. A literal list, never a sweep
            axis — sweeps are restricted to ``seed`` and leaves under
            ``model.params``.
        split: Train/test split parameters.
        model: Estimator selection and hyperparameters.
        seed: Single root seed. Every downstream RNG seed in the
            toolkit derives from this via ``seeding.derive``.
        scale_features: When true, standardize features (zero mean, unit
            variance) inside the fitted pipeline before the estimator —
            fit on train folds only, so it stays leakage-safe under
            calibration. Defaults false: features are left unscaled, the
            analysis-wide default per CLAUDE.md.
        n_features: Optional cap on feature count. When set, only the
            top-N most-variable features — ranked on the training split
            alone, so it's leakage-safe — are kept before fitting. Lets a
            wide candidate frame be narrowed per experiment without
            editing the explicit ``features`` list. ``None`` uses all
            ``features``.
        calibration: Probability calibration method.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(description="Short experiment name.")
    description: str = Field(
        default="",
        description="Free-text description surfaced in the report.",
    )
    label: str = Field(description="Label column name against the input frame.")
    input: str = Field(
        default="data/processed/input.csv",
        description="Input-frame path, relative to the project root (or absolute).",
    )
    features: list[str] = Field(
        default_factory=list,
        description="Feature column names; a literal list, not a sweep axis.",
    )
    split: SplitConfig = Field(description="Train/test split parameters.")
    model: ModelConfig = Field(description="Estimator selection and hyperparameters.")
    seed: int = Field(description="Single root seed; downstream seeds derive from this.")
    scale_features: bool = Field(
        default=False,
        description="Standardize features before the estimator (leakage-safe).",
    )
    n_features: int | None = Field(
        default=None,
        gt=0,
        description=(
            "If set, keep only the top-N most-variable features, ranked on the "
            "training split alone (leakage-safe); else use all `features`."
        ),
    )
    calibration: Calibration | None = Field(
        default=None,
        description="Probability calibration method.",
    )
