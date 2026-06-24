"""``train`` subcommand — config → fit → ``results/NNN/`` artifacts.

The run pipeline:

1. Read the work tree's git state and **refuse** to train when it is
   dirty — modified, staged, or untracked files, or a detached
   ``HEAD`` — unless ``--allow-dirty`` is passed. The manifest records
   the dirty bit either way.
2. Resolve the config: deep-merge ``experiments/_defaults.yaml`` with
   the experiment YAML at the dict layer (dicts merge, everything else
   replaces), then construct one immutable :class:`ResolvedConfig`.
3. **Clobber** any existing ``results/NNN/`` directory and recreate it.
4. Load the input frame named by the config's ``input:`` field (default
   ``data/processed/input.csv``) and validate it against the config-driven
   Pandera schema.
5. Fit: train an sklearn classifier named by ``model.name``, optionally
   wrapped in ``CalibratedClassifierCV`` when ``calibration`` is set, on
   a stratified train/test split. Write accuracy, log-loss, and (for
   binary tasks) ROC AUC to ``metrics.json``; render a confusion matrix;
   cache the fit estimator and the held-out predictions under
   ``intermediate/``.

6. Write ``config.resolved.yaml``, ``metrics.json``, ``figures/``,
   ``run.log``, ``intermediate/``, and the reproducibility
   ``manifest.json``.

The project root, the data path, and the results directory are all
anchored to ``config_path``'s grandparent (configs live in
``experiments/`` directly under the project root), so the command is
independent of the process working directory and the same whether
invoked as ``poe train experiments/001_baseline.yaml`` or with an
absolute path.
"""

from __future__ import annotations

import copy
import itertools
import json
import logging
import shutil
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

import joblib
import pandas as pd
import yaml
from pydantic import ValidationError
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cellclf import figures, seeding
from cellclf.config import ResolvedConfig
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
from cellclf.schemas import PredictionFrame, input_schema, validate

logger = logging.getLogger(__name__)


def _fatal(message: str) -> NoReturn:
    """Print ``message`` to stderr and exit non-zero.

    The single bail-out path for user-facing precondition failures
    (dirty work tree, missing input, unsupported family). Errors go to
    stderr — not the INFO+ stdout log stream — so a caller piping
    stdout still sees the failure.

    Args:
        message: Human-readable explanation, printed with an ``error:``
            prefix.

    Raises:
        SystemExit: Always, with code ``1``.
    """
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(1)


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file as a mapping.

    Args:
        path: File to read.

    Returns:
        The parsed mapping; an empty dict for an empty file.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the document's top level is not a mapping.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping, got {type(raw).__name__}")
    return raw


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-merge ``override`` onto ``base`` — dicts merge, everything else replaces.

    Implements the config-overlay rule from CLAUDE.md: nested mappings
    are merged key-by-key; lists, scalars, and a scalar-overridden-by-list
    all replace wholesale (so ``seed: 42`` in defaults is replaced — not
    extended — by ``seed: [1, 2, 3]`` in the experiment file).

    Args:
        base: The lower-precedence mapping (``_defaults.yaml``).
        override: The higher-precedence mapping (the experiment YAML).

    Returns:
        A new merged dict; neither input is mutated.
    """
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(existing, value)
        else:
            merged[key] = value
    return merged


def _merge_config(config_path: Path, project_root: Path) -> dict[str, Any]:
    """Deep-merge ``experiments/_defaults.yaml`` with the experiment YAML.

    Produces the merged config **dict** — the layer at which sweeps are
    expanded (CLAUDE.md: *"Config flow: dicts → expand → instantiate"*).
    The dict is not yet validated; :func:`_expand_sweeps` fans it out to
    one dict per leaf run, and each leaf is validated into an immutable
    :class:`ResolvedConfig` afterwards.

    Args:
        config_path: Path to the experiment YAML (e.g.
            ``experiments/001_baseline.yaml``).
        project_root: Project root holding ``experiments/_defaults.yaml``.

    Returns:
        The merged config dict.

    Raises:
        FileNotFoundError: If ``config_path`` does not exist.
        ValueError: If either YAML file is not a mapping.
    """
    defaults_path = project_root / "experiments" / "_defaults.yaml"
    defaults = _load_yaml(defaults_path) if defaults_path.is_file() else {}
    experiment = _load_yaml(config_path)
    return _deep_merge(defaults, experiment)


#: Config key paths that expand to a sweep axis when their value is a
#: list. Per CLAUDE.md's load-bearing decision, sweeps are restricted to
#: the top-level ``seed`` and any leaf under ``model.params``; a list on
#: any other field (e.g. ``features``) is taken literally. ``seed`` is
#: listed explicitly; ``model.params`` leaves are discovered by walk.
_SEED_PATH = ("seed",)
_PARAMS_PATH = ("model", "params")


def _param_axes(
    params: Mapping[str, Any], prefix: tuple[str, ...]
) -> list[tuple[tuple[str, ...], list[Any]]]:
    """Collect sweepable list leaves under ``model.params``.

    Walks ``params`` depth-first in sorted-key order (so axis ordering —
    and therefore the generated run-directory names — is deterministic),
    returning one ``(key_path, values)`` pair per list-valued leaf. A
    nested dict recurses; any other scalar is left alone.

    Args:
        params: The ``model.params`` mapping from the merged config.
        prefix: Key path of ``params`` itself (``("model", "params")``),
            prepended to each discovered leaf's path.

    Returns:
        ``(key_path, values)`` pairs, sorted by key path.
    """
    axes: list[tuple[tuple[str, ...], list[Any]]] = []
    for key in sorted(params):
        value = params[key]
        path = (*prefix, key)
        if isinstance(value, Mapping):
            axes.extend(_param_axes(value, path))
        elif isinstance(value, list):
            axes.append((path, value))
    return axes


def _set_in(target: dict[str, Any], path: Sequence[str], value: Any) -> None:
    """Set ``value`` at ``path`` inside the nested mapping ``target``."""
    cursor = target
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value


def _expand_sweeps(merged: Mapping[str, Any]) -> list[tuple[dict[str, Any], Path]]:
    """Expand sweep axes into one config dict per leaf run.

    A list value on the top-level ``seed`` or on any leaf under
    ``model.params`` is a sweep axis; the leaf runs are the Cartesian
    product of every axis. Lists on any other field stay literal. With
    no sweep axes the merged config is returned unchanged as a single
    leaf rooted at ``results/NNN/`` (relative path ``.``); with axes,
    each leaf lands in a nested directory named by its axis values
    (e.g. ``seed-1/C-0.01``), seed first then ``model.params`` leaves in
    sorted-key order.

    Args:
        merged: The deep-merged config dict from :func:`_merge_config`.

    Returns:
        ``(leaf_config, relative_dir)`` pairs — one per leaf run. Each
        ``leaf_config`` is an independent deep copy with every swept axis
        collapsed to a single scalar; ``relative_dir`` is relative to
        ``results/NNN/``.

    Raises:
        ValueError: If a sweep axis is an empty list (no values to run).
    """
    axes: list[tuple[str, tuple[str, ...], list[Any]]] = []

    seed = merged.get("seed")
    if isinstance(seed, list):
        axes.append(("seed", _SEED_PATH, seed))

    model = merged.get("model")
    if isinstance(model, Mapping):
        params = model.get("params")
        if isinstance(params, Mapping):
            for path, values in _param_axes(params, _PARAMS_PATH):
                axes.append((path[-1], path, values))

    for _label, path, values in axes:
        if not values:
            raise ValueError(
                f"sweep axis {'.'.join(path)} is an empty list; give it at "
                f"least one value or make it a scalar"
            )

    if not axes:
        return [(copy.deepcopy(dict(merged)), Path("."))]

    leaves: list[tuple[dict[str, Any], Path]] = []
    for combo in itertools.product(*(values for _, _, values in axes)):
        leaf = copy.deepcopy(dict(merged))
        segments: list[str] = []
        for (label, path, _), value in zip(axes, combo, strict=True):
            _set_in(leaf, path, value)
            segments.append(f"{label}-{value}")
        leaves.append((leaf, Path(*segments)))
    return leaves


def _toolkit_version(project_root: Path) -> str:
    """Read ``[project].version`` from the project's ``pyproject.toml``.

    Falls back to ``"0.0.0"`` (logging a warning) if the file is
    unreadable or the version is missing/non-string; a missing version
    never aborts a run.

    Args:
        project_root: Project root holding ``pyproject.toml``.

    Returns:
        The ``[project].version`` string, or ``"0.0.0"`` on any failure.
    """
    pyproject = project_root / "pyproject.toml"
    try:
        version = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    except (OSError, tomllib.TOMLDecodeError, KeyError, TypeError):
        version = None
    if isinstance(version, str):
        return version
    logger.warning("no readable string [project].version in %s; recording '0.0.0'", pyproject)
    return "0.0.0"


def _relative_config_path(config_path: Path, project_root: Path) -> str:
    """Return ``config_path`` relative to ``project_root`` for the manifest.

    Falls back to the path as given when it lies outside the project
    root (e.g. an absolute path elsewhere), so the manifest always
    records something resolvable.
    """
    try:
        return str(config_path.resolve().relative_to(project_root))
    except ValueError:
        return str(config_path)


def _clobber_dir(path: Path) -> None:
    """Delete ``path`` if it exists, then recreate it empty.

    Implements the "``poe train`` clobbers an existing run directory"
    rule: prior run state is recoverable from Git history via the sha
    recorded in the new manifest, so a re-run starts from a clean
    directory rather than merging into stale artifacts.
    """
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def _write_metrics(metrics: Mapping[str, Any], path: Path) -> None:
    """Write ``metrics`` to ``path`` as pretty, key-sorted JSON."""
    path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_resolved_config(config: ResolvedConfig, path: Path) -> None:
    """Persist the resolved config to ``path`` as YAML.

    Dumps the JSON-mode model dump (enums and ``None`` rendered as plain
    scalars) with field order preserved, so the file round-trips through
    a plain YAML loader and stays diff-friendly.
    """
    path.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )


def _classifier(name: str, params: Mapping[str, Any], seed: int) -> Any:
    """Instantiate the classifier named ``name`` with ``params``.

    The registry maps ``model.name`` to an sklearn estimator:
    ``logistic_regression`` → :class:`~sklearn.linear_model.LogisticRegression`
    and ``random_forest`` → :class:`~sklearn.ensemble.RandomForestClassifier`.
    Adding a new estimator means a key here plus at least one happy-path test
    in ``tests/test_train.py``.

    Args:
        name: ``model.name`` from the resolved config.
        params: ``model.params`` from the resolved config; passed verbatim
            as kwargs to the estimator constructor.
        seed: Per-estimator seed derived from the config's root seed via
            :func:`seeding.derive`; forwarded to the estimator's
            ``random_state`` kwarg.

    Returns:
        An unfitted sklearn estimator.

    Raises:
        ValueError: If ``name`` is not a known classifier key.
    """
    if name == "logistic_regression":
        return LogisticRegression(random_state=seed, **params)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, **params)
    raise ValueError(
        f"unknown classification model_name {name!r}; "
        f"supported: 'logistic_regression', 'random_forest'"
    )


def _safe_cv(y_train: pd.Series[Any], requested: int = 3) -> int:
    """Cap the CV fold count by the smallest training class.

    ``CalibratedClassifierCV`` needs at least one sample per class per
    fold; a 3-fold split on a class with two samples in train falls
    over with a ``ValueError`` from sklearn. This shrinks the request
    to ``min(requested, smallest_class_count)`` and clamps to at least
    2 (sklearn's minimum for ``cv=int``).
    """
    smallest = int(y_train.value_counts().min())
    return max(2, min(requested, smallest))


def _render_confusion_matrix(
    y_true: pd.Series[Any], y_pred: Any, classes: list[Any], run_dir: Path
) -> None:
    """Render a confusion-matrix figure to ``run_dir/figures/confusion_matrix.png``.

    Uses the toolkit's seaborn theme + byte-stable PNG writer. Class
    labels are rendered as strings so non-string classes (ints, bools)
    display cleanly.

    Args:
        y_true: True labels for the held-out set.
        y_pred: Predicted labels — same length and label space as ``y_true``.
        classes: Full label space, in the order the estimator emits them
            (``estimator.classes_``). Pinning the order keeps the matrix
            orientation stable across runs.
        run_dir: ``results/NNN/`` directory; ``figures/`` is created as needed.
    """
    import matplotlib.pyplot as plt

    figures.set_defaults()
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    tick_positions = list(range(len(classes)))
    tick_labels = [str(c) for c in classes]
    ax.set_xticks(tick_positions, labels=tick_labels)
    ax.set_yticks(tick_positions, labels=tick_labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    # Inline cell counts; black text reads cleanly on the lighter end of the
    # Blues cmap and reasonably on the darker end too at this matrix size.
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color="black")
    figures.save_figure(fig, "confusion_matrix", run_dir)


def _train_classification(
    config: ResolvedConfig, frame: pd.DataFrame, results_dir: Path
) -> dict[str, Any]:
    """Fit a classifier, write artefacts, and return the metrics dict.

    Builds a stratified train/test split (seed derived via
    :func:`seeding.derive`), instantiates the estimator via
    :func:`_classifier`, optionally wraps it in
    :class:`CalibratedClassifierCV` when ``config.calibration`` is set,
    fits, and writes:

      * ``results/NNN/intermediate/model.joblib`` — the fitted estimator.
      * ``results/NNN/intermediate/predictions.csv`` — held-out
        :class:`PredictionFrame` (``y_true``, ``y_pred``, and ``y_score``
        for binary tasks; ``y_score`` is null for multi-class).
      * ``results/NNN/figures/confusion_matrix.png`` — confusion matrix.

    The returned dict is what ``train`` writes to ``metrics.json``.

    Args:
        config: Resolved experiment config.
        frame: Validated input frame (label + features).
        results_dir: ``results/NNN/`` directory for this run.

    Returns:
        The metrics dict — the fitted result only: ``n_train``,
        ``n_test``, ``n_classes``, ``accuracy``, per-class
        ``precision_<cls>`` / ``recall_<cls>`` / ``f1_<cls>``, and (when the
        estimator supports ``predict_proba``) ``log_loss``, plus ``roc_auc``
        and per-class ``pr_auc_<cls>`` for binary tasks. Experiment identity
        (model name, label, calibration) lives in ``config.resolved.yaml``,
        not here.

    Raises:
        SystemExit: With code ``1`` when the config has an empty
            ``features`` list — there is nothing to train on.
    """
    if not config.features:
        _fatal(
            f"training requires at least one entry in "
            f"`features:`; '{config.label}' is the label column. Edit "
            f"{config.name!r}'s experiment YAML to list feature column names."
        )

    intermediate = results_dir / "intermediate"
    intermediate.mkdir(parents=True, exist_ok=True)

    x = frame[list(config.features)]
    y = frame[config.label]

    split_seed = seeding.derive(config.seed, "split")
    # Only stratify when every class has at least two samples — otherwise
    # train_test_split bails with `ValueError`. A degenerate one-class
    # frame is caught later by the estimator anyway, so we just skip
    # stratification rather than refuse here.
    stratify = y if y.value_counts().min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=config.split.test_size,
        random_state=split_seed,
        stratify=stratify,
    )

    if config.n_features is not None:
        # Leakage-safe feature selection: rank by variance on the TRAIN split
        # only, never the held-out rows, then subset both. `head` clamps when
        # n_features exceeds the candidate count. Sort the chosen names for a
        # stable column order independent of variance ties.
        ranked = x_train.var().sort_values(ascending=False, kind="stable")
        selected = sorted(ranked.head(config.n_features).index)
        logger.info(
            "selected %d of %d features by train-split variance",
            len(selected),
            len(config.features),
        )
        x_train = x_train[selected]
        x_test = x_test[selected]

    model_seed = seeding.derive(config.seed, "model")
    estimator: Any = _classifier(config.model.name, config.model.params, model_seed)
    if config.scale_features:
        # Scaler lives inside the estimator so it is refit on train folds
        # only — both the held-out split here and each calibration CV fold
        # below see a scaler fit on their own training data, never the test
        # rows. StandardScaler is deterministic, so no seed is needed.
        estimator = Pipeline([("scaler", StandardScaler()), ("clf", estimator)])
    if config.calibration is not None:
        estimator = CalibratedClassifierCV(
            estimator,
            method=config.calibration,
            cv=_safe_cv(y_train),
        )

    estimator.fit(x_train, y_train)

    classes = list(estimator.classes_)
    n_classes = len(classes)
    y_pred = estimator.predict(x_test)

    # Metrics carry the *fitted result* only — the experiment identity
    # (model_name, label, calibration) lives in
    # config.resolved.yaml and isn't duplicated here.
    metrics: dict[str, Any] = {
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_classes": n_classes,
        "accuracy": float(accuracy_score(y_test, y_pred)),
    }

    # Per-class precision/recall/F1 — the metrics that actually expose minority
    # performance under class imbalance, where accuracy hides it. Keyed by class
    # label (e.g. ``recall_0`` is normal-tissue recall). ``zero_division=0`` so a
    # class the model never predicts scores 0 rather than warning.
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=classes, average=None, zero_division=0
    )
    for cls, p, r, fb in zip(classes, precision, recall, f1, strict=True):
        metrics[f"precision_{cls}"] = float(p)
        metrics[f"recall_{cls}"] = float(r)
        metrics[f"f1_{cls}"] = float(fb)

    y_score: pd.Series[float]
    if hasattr(estimator, "predict_proba"):
        y_proba = estimator.predict_proba(x_test)
        metrics["log_loss"] = float(log_loss(y_test, y_proba, labels=classes))
        if n_classes == 2:
            # Binary ROC AUC against the positive-class column.
            # ``classes_[1]`` is by sklearn convention the positive class.
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba[:, 1]))
            # Per-class PR-AUC (average precision): ``pr_auc_<cls>`` takes class
            # ``cls`` as positive. Under heavy imbalance the *minority* class's
            # PR-AUC is the honest metric — the majority's is near-trivial — and
            # which class is minority depends on the data, so emit both. Column
            # ``idx`` of ``y_proba`` is P(class == ``classes[idx]``).
            for idx, cls in enumerate(classes):
                metrics[f"pr_auc_{cls}"] = float(
                    average_precision_score(y_test, y_proba[:, idx], pos_label=cls)
                )
            y_score = pd.Series(y_proba[:, 1], dtype=float)
        else:
            y_score = pd.Series([float("nan")] * len(y_test), dtype=float)
    else:
        y_score = pd.Series([float("nan")] * len(y_test), dtype=float)

    # Reset indices before assembling: `y_test` carries post-split row labels
    # while `pd.Series(y_pred)` is a fresh RangeIndex, so the DataFrame
    # constructor would otherwise align by index and emit NaNs at the mismatch.
    #
    # `.astype(float)` assumes model-space numeric labels (integer class
    # indices) — matching `PredictionFrame`'s float contract. A future
    # analysis with string class labels would need to encode them before
    # this cast; today the example task is binary 0/1, so the cast is safe.
    predictions = pd.DataFrame(
        {
            "y_true": y_test.reset_index(drop=True).astype(float),
            "y_pred": pd.Series(y_pred, dtype=float),
            "y_score": y_score.reset_index(drop=True),
        }
    )
    predictions = validate(predictions, PredictionFrame)
    predictions.to_csv(intermediate / "predictions.csv", index=False)

    joblib.dump(estimator, intermediate / "model.joblib")

    _render_confusion_matrix(y_test.reset_index(drop=True), y_pred, classes, results_dir)
    return metrics


def _run_leaf(
    config: ResolvedConfig,
    frame: pd.DataFrame,
    leaf_dir: Path,
    *,
    run_id: str,
    git: GitState,
    uv_lock: Path,
    project_root: Path,
    config_path: Path,
) -> None:
    """Fit one leaf and seal it: resolved config, metrics, manifest.

    Side-effect-only (returns ``None``): writes ``config.resolved.yaml``,
    ``metrics.json``, ``intermediate/``, ``figures/``, and the
    reproducibility ``manifest.json`` under ``leaf_dir``. The caller owns
    the clobber + logging setup; this runs once per leaf run.

    Args:
        config: The resolved, frozen config for this leaf.
        frame: The validated input frame.
        leaf_dir: The leaf's run directory (created if absent).
        run_id: Experiment run id (the config file stem); shared across
            a sweep's leaves — the leaf directory disambiguates them.
        git: Work-tree git state captured at ``train`` start.
        uv_lock: Path to ``uv.lock`` for the environment hash.
        project_root: Project root, for the toolkit version + relative
            config path.
        config_path: The experiment YAML path, recorded in the manifest.
    """
    started_at = now_utc()
    leaf_dir.mkdir(parents=True, exist_ok=True)

    resolved_path = leaf_dir / "config.resolved.yaml"
    _write_resolved_config(config, resolved_path)

    metrics = _train_classification(config, frame, leaf_dir)
    logger.info(
        "trained %s on %r: accuracy=%.4f",
        config.model.name,
        config.label,
        metrics["accuracy"],
    )
    _write_metrics(metrics, leaf_dir / "metrics.json")

    finished_at = now_utc()
    manifest = RunManifest(
        run_id=run_id,
        started_at=started_at,
        finished_at=finished_at,
        duration_s=(finished_at - started_at).total_seconds(),
        git=git,
        uv_lock_sha256=sha256_file(uv_lock),
        python=python_version(),
        platform=platform_string(),
        toolkit=ToolkitInfo(name="cellclf", version=_toolkit_version(project_root)),
        seed=config.seed,
        config_path=_relative_config_path(config_path, project_root),
        config_sha256=sha256_file(resolved_path),
    )
    write_manifest(manifest, leaf_dir / "manifest.json")
    logger.info("wrote results to %s", leaf_dir)


def train(config_path: Path, *, allow_dirty: bool = False) -> None:
    """Train a model from an experiment YAML and write ``results/NNN/``.

    Trains an sklearn classifier (optionally calibrated) on a stratified
    split; reports accuracy, log-loss, and ROC AUC (binary tasks).

    **Sweeps.** A list value on the top-level ``seed`` or on any leaf
    under ``model.params`` expands to a sweep axis; the run becomes the
    Cartesian product of every axis, one leaf per combination. Each leaf
    lands in a nested directory named by its axis values
    (``results/NNN/seed-1/C-0.01/``), seed first then ``model.params``
    leaves in sorted-key order, with its own ``config.resolved.yaml`` and
    ``manifest.json``. Lists on any other field (e.g. ``features``) stay
    literal. With no sweep axes the single run lands directly in
    ``results/NNN/`` as before.

    Args:
        config_path: Path to an experiment YAML under ``experiments/``.
            The run id (and ``results/NNN/`` directory name) is its file
            stem; the project root is its grandparent directory.
        allow_dirty: Proceed even when the work tree has modified,
            staged, or untracked files or a detached ``HEAD``. The
            manifest records the dirty bit either way.

    Raises:
        SystemExit: With code ``1`` on any precondition failure — a
            dirty work tree without ``--allow-dirty``, a non-git
            directory, a missing ``uv.lock`` or input frame, an invalid
            config, or an empty sweep axis.
    """
    config_path = Path(config_path)
    project_root = config_path.resolve().parent.parent
    run_id = config_path.stem
    results_dir = project_root / "results" / run_id

    # 1. Git state + refuse-on-dirty. Read once, before any writes, so
    #    the manifest reflects the work tree at run start and a refusal
    #    leaves a prior run's results untouched.
    try:
        git = git_state(project_root)
    except RuntimeError:
        _fatal(
            f"{project_root} is not a git work tree; `train` must run inside "
            "the project's git repository so the run is reproducible"
        )

    is_dirty = git.dirty or git.branch == "HEAD"
    if is_dirty:
        reasons: list[str] = []
        if git.dirty:
            reasons.append("uncommitted changes (modified, staged, or untracked files)")
        if git.branch == "HEAD":
            reasons.append("a detached HEAD")
        summary = " and ".join(reasons)
        if not allow_dirty:
            _fatal(
                f"refusing to train with {summary}. Commit your work, or pass "
                "--allow-dirty to override (the manifest records the dirty state)."
            )
        print(
            f"warning: --allow-dirty set; training with {summary}. The run manifest "
            f"will record git.dirty={str(git.dirty).lower()}.",
            file=sys.stderr,
        )

    # 2. Merge, expand sweeps, and validate every leaf — all before
    #    touching the filesystem, so an invalid config or empty sweep
    #    axis never destroys a prior run's results.
    try:
        merged = _merge_config(config_path, project_root)
        leaves = _expand_sweeps(merged)
        resolved_leaves = [
            (ResolvedConfig.model_validate(leaf), rel_dir) for leaf, rel_dir in leaves
        ]
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        _fatal(f"could not load experiment config {config_path}: {exc}")

    # `label` and `features` are not sweepable, so they are identical
    # across leaves — read them off the first.
    head_config = resolved_leaves[0][0]

    # 3. Remaining preconditions, checked before the clobber so a
    #    missing input never destroys a prior run's results.
    uv_lock = project_root / "uv.lock"
    if not uv_lock.is_file():
        _fatal(f"{uv_lock} not found; run `uv lock` first so the run pins its environment")

    # The input frame is named by the experiment config (`input:`), which
    # defaults to the conventional `data/processed/input.csv`. A relative path
    # anchors to the project root; an absolute path passes through (pathlib's
    # `/` discards the left side). `input` is not sweepable, so it's identical
    # across leaves.
    input_rel = head_config.input
    input_path = project_root / input_rel
    if not input_path.is_file():
        _fatal(
            f"input frame not found at {input_path}; place a CSV with a "
            f"'{head_config.label}' column there (a synthetic sample ships by default)"
        )
    frame = pd.read_csv(input_path)
    # Surface a config/frame mismatch as a clean precondition failure here,
    # rather than letting it fall through to a raw Pandera SchemaError inside
    # `validate`. `label` + every `features` entry must name a real column.
    missing = [c for c in [head_config.label, *head_config.features] if c not in frame.columns]
    if missing:
        _fatal(
            f"input frame {input_rel} is missing column(s) named in the experiment "
            f"config: {missing}. Check the experiment's `label:`/`features:` against "
            f"the frame's columns."
        )
    frame = validate(frame, input_schema(head_config.label, head_config.features))
    if frame.shape[0] == 0:
        # A header-only frame wedges `train_test_split`; refuse at the boundary.
        _fatal(f"input frame {input_rel} has no rows; cannot train")

    # 4. Clobber + recreate the run directory, then route DEBUG logging
    #    into the run's own log file. The clobber spans the whole
    #    ``results/NNN/`` tree, so a re-run never merges a sweep's leaves
    #    into a prior run's stale leaves.
    _clobber_dir(results_dir)
    # Local import to avoid a circular import: `main` imports this module at
    # its top to build the defopt registry, before `setup_logging` is defined
    # — a module-level import here would fail on that partially-built module.
    from cellclf.main import setup_logging

    setup_logging(results_dir / "run.log")
    logger.info(
        "training run %s (%d leaf run(s))",
        run_id,
        len(resolved_leaves),
    )
    logger.debug("project root: %s", project_root)

    # 5. Fit each leaf into its own directory (``results/NNN/`` itself for
    #    a non-sweep run, a nested ``<axis>/...`` subdir per sweep leaf).
    for leaf_config, rel_dir in resolved_leaves:
        _run_leaf(
            leaf_config,
            frame,
            results_dir / rel_dir,
            run_id=run_id,
            git=git,
            uv_lock=uv_lock,
            project_root=project_root,
            config_path=config_path,
        )
