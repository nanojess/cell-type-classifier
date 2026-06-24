"""Tests for ``cellclf.cli.train`` — the train pipeline.

Each test builds a hermetic mini project in ``tmp_path`` (the project's
real ``experiments/`` + ``pyproject.toml`` copied in, a stub
``uv.lock``, and a synthetic input frame) and a one-commit git repo,
then drives :func:`train` against it so nothing touches the actual
project tree.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
import yaml
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cellclf.cli.train import (
    _deep_merge,
    _expand_sweeps,
    train,
)
from cellclf.config import ResolvedConfig

# Synthetic input data, generated in-test per CLAUDE.md ("Generate test
# data programmatically; do not commit fixtures") and shaped to make the
# fitted metrics deterministic.
_N = 100


def _input_csv(label: str, features: Sequence[str]) -> str:
    """Build a deterministic, linearly separable binary frame for ``label`` + ``features``.

    The first half of the rows are class 0 and the second half class 1; the
    first feature is offset far apart between the two classes so a default
    logistic regression clears 0.9 accuracy, and the remaining features are
    deterministic sinusoidal filler. Generating the columns from the config's
    own ``label`` + ``features`` keeps the fixture in step with whatever
    ``experiments/001_baseline.yaml`` declares. Pure Python — no numpy.
    """
    rows = [label + "," + ",".join(features)]
    for i in range(_N):
        lab = 0 if i < _N // 2 else 1
        values = [
            lab * 10.0 + (i % 5) * 0.1 if j == 0 else math.sin(i * 0.1 * (j + 1))
            for j in range(len(features))
        ]
        rows.append(f"{lab}," + ",".join(f"{v:.6f}" for v in values))
    return "\n".join(rows) + "\n"


# The project's real scaffolding lives at the project root —
# two levels up from this test file (``<root>/tests/test_train.py``).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _reset_logging() -> Iterator[None]:
    """Close + drop root-logger handlers after each test.

    ``train`` re-configures logging onto ``results/NNN/run.log``; without
    this the file handle would leak across tests and pin the tmp dir open.
    """
    yield
    root = logging.getLogger()
    for handler in list(root.handlers):
        with contextlib.suppress(Exception):
            handler.close()
        root.removeHandler(handler)


def _init_repo(repo: Path) -> None:
    """Initialise a hermetic git repo at ``repo`` with one commit (clean tree)."""
    common = [
        "-c",
        "commit.gpgsign=false",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "user.name=test",
    ]
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", *common, "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", *common, "commit", "--quiet", "-m", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _make_project(root: Path) -> Path:
    """Assemble a runnable mini project at ``root`` and return its baseline config path."""
    shutil.copytree(_PROJECT_ROOT / "experiments", root / "experiments")
    shutil.copy(_PROJECT_ROOT / "pyproject.toml", root / "pyproject.toml")
    (root / "uv.lock").write_text("# stub lockfile for tests\n", encoding="utf-8")
    baseline = root / "experiments" / "001_baseline.yaml"
    cfg = yaml.safe_load(baseline.read_text(encoding="utf-8"))
    processed = root / "data" / "processed"
    processed.mkdir(parents=True)
    (processed / "input.csv").write_text(
        _input_csv(cfg["label"], cfg["features"]), encoding="utf-8"
    )
    _init_repo(root)
    return baseline


def test_input_defaults_to_data_processed() -> None:
    """The config's ``input`` defaults to the conventional committed sample."""
    cfg = ResolvedConfig.model_validate(
        {
            "name": "t",
            "label": "y",
            "split": {"test_size": 0.2},
            "model": {"name": "logistic_regression"},
            "seed": 0,
        }
    )
    assert cfg.input == str(Path("data") / "processed" / "input.csv")


def test_train_reads_custom_input_path(tmp_path: Path) -> None:
    """An experiment's ``input:`` points ``train`` at a non-default frame."""
    config = _make_project(tmp_path)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    # Write the same synthetic frame to an alternate committed path and point
    # the experiment at it; the default input.csv is left untouched.
    alt = tmp_path / "data" / "processed" / "input_alt.csv"
    alt.write_text(_input_csv(cfg["label"], cfg["features"]), encoding="utf-8")
    config.write_text(
        config.read_text(encoding="utf-8") + "\ninput: data/processed/input_alt.csv\n",
        encoding="utf-8",
    )
    _commit_all(tmp_path, "custom input")
    train(config)
    resolved = yaml.safe_load(
        (_run_dir(tmp_path) / "config.resolved.yaml").read_text(encoding="utf-8")
    )
    assert resolved["input"] == "data/processed/input_alt.csv"
    assert (_run_dir(tmp_path) / "metrics.json").is_file()


def test_train_refuses_missing_custom_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A custom ``input:`` pointing at a nonexistent frame bails cleanly."""
    config = _make_project(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8") + "\ninput: data/processed/nope.csv\n",
        encoding="utf-8",
    )
    _commit_all(tmp_path, "missing custom input")
    with pytest.raises(SystemExit) as exc:
        train(config)
    assert exc.value.code == 1
    assert "nope.csv" in capsys.readouterr().err
    assert not (_run_dir(tmp_path) / "manifest.json").exists()


# Sweep expansion — pure dict logic. A list on `seed` or a leaf under
# `model.params` is a sweep axis; lists anywhere else stay literal
# (CLAUDE.md load-bearing decision).


def test_expand_no_sweep_is_single_leaf() -> None:
    """A config with no list axes yields one leaf rooted at ``results/NNN/``."""
    merged = {"seed": 42, "model": {"name": "ridge", "params": {"alpha": 1.0}}}
    leaves = _expand_sweeps(merged)
    assert len(leaves) == 1
    leaf, rel_dir = leaves[0]
    assert rel_dir == Path(".")
    assert leaf["seed"] == 42


def test_expand_seed_sweep_makes_one_leaf_per_value() -> None:
    """A ``seed`` list expands to one leaf per value, named ``seed-<v>``."""
    merged = {"seed": [1, 2, 3], "model": {"name": "", "params": {}}}
    leaves = _expand_sweeps(merged)
    assert [str(rel_dir) for _, rel_dir in leaves] == ["seed-1", "seed-2", "seed-3"]
    assert [leaf["seed"] for leaf, _ in leaves] == [1, 2, 3]


def test_expand_cartesian_over_seed_and_params() -> None:
    """A 3-axis sweep (seed x two ``model.params`` leaves) is the full product."""
    merged = {
        "seed": [1, 2],
        "model": {
            "name": "logistic_regression",
            "params": {"C": [0.01, 0.1], "max_iter": [50, 100]},
        },
    }
    leaves = _expand_sweeps(merged)
    assert len(leaves) == 8  # 2 * 2 * 2
    rels = {str(rel_dir) for _, rel_dir in leaves}
    # seed first, then `model.params` leaves in sorted-key order (C, max_iter).
    assert str(Path("seed-1") / "C-0.01" / "max_iter-50") in rels
    assert str(Path("seed-2") / "C-0.1" / "max_iter-100") in rels
    # Every swept key is collapsed to a scalar in each leaf.
    for leaf, _ in leaves:
        assert not isinstance(leaf["seed"], list)
        assert not isinstance(leaf["model"]["params"]["C"], list)
        assert not isinstance(leaf["model"]["params"]["max_iter"], list)


def test_expand_features_list_is_literal_not_a_sweep() -> None:
    """A list on ``features`` (not a sweepable field) is taken literally."""
    merged = {"seed": 42, "features": ["f1", "f2"], "model": {"name": "", "params": {}}}
    leaves = _expand_sweeps(merged)
    assert len(leaves) == 1
    leaf, _ = leaves[0]
    assert leaf["features"] == ["f1", "f2"]


def test_scalar_seed_default_replaced_by_list_then_sweeps() -> None:
    """A scalar ``seed`` default overridden by a list replaces (not appends), then sweeps."""
    merged = _deep_merge(
        {"seed": 42, "model": {"name": "", "params": {}}},
        {"seed": [1, 2]},
    )
    assert merged["seed"] == [1, 2]  # the list replaced the scalar wholesale
    assert len(_expand_sweeps(merged)) == 2


def test_expand_rejects_empty_sweep_axis() -> None:
    """An empty sweep list has no values to run and is rejected."""
    with pytest.raises(ValueError, match="empty list"):
        _expand_sweeps({"seed": [], "model": {"name": "", "params": {}}})


def test_train_refuses_on_dirty_tree(tmp_path: Path) -> None:
    """An untracked file makes the tree dirty → ``train`` bails (no results written).

    The guard runs before any training work, so it always holds.
    """
    config = _make_project(tmp_path)
    (tmp_path / "scratch.txt").write_text("uncommitted\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        train(config)
    assert exc.value.code == 1
    assert not (tmp_path / "results" / "001_baseline" / "manifest.json").exists()


def _run_dir(root: Path) -> Path:
    return root / "results" / "001_baseline"


def _commit_all(repo: Path, message: str) -> None:
    """Stage everything and commit, so the work tree is clean for ``train``."""
    common = [
        "-c",
        "commit.gpgsign=false",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "user.name=test",
    ]
    subprocess.run(["git", *common, "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", *common, "commit", "--quiet", "-m", message],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def test_train_seed_sweep_writes_per_leaf_dirs(tmp_path: Path) -> None:
    """A ``seed`` sweep trains one leaf per value under ``results/NNN/seed-<v>/``.

    Seed is sweepable for every family, so this holds across ``none`` /
    ``classification``.
    """
    config = _make_project(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace("seed: 42", "seed: [1, 2]"),
        encoding="utf-8",
    )
    _commit_all(tmp_path, "seed sweep")
    train(config)
    base = _run_dir(tmp_path)
    for segment in ("seed-1", "seed-2"):
        assert (base / segment / "manifest.json").is_file()
        assert (base / segment / "metrics.json").is_file()
        assert (base / segment / "config.resolved.yaml").is_file()
    # A swept run writes no top-level manifest — only the per-leaf ones.
    assert not (base / "manifest.json").exists()
    # Each leaf's manifest records its own scalar seed.
    leaf_manifest = json.loads((base / "seed-1" / "manifest.json").read_text(encoding="utf-8"))
    assert leaf_manifest["seed"] == 1


def test_train_writes_classification_artifacts(tmp_path: Path) -> None:
    """A clean classification run writes the full artifact set + ``intermediate/``."""
    config = _make_project(tmp_path)
    train(config)
    run_dir = _run_dir(tmp_path)
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "config.resolved.yaml").is_file()
    assert (run_dir / "run.log").is_file()
    assert (run_dir / "intermediate" / "model.joblib").is_file()
    assert (run_dir / "intermediate" / "predictions.csv").is_file()
    assert (run_dir / "figures" / "confusion_matrix.png").is_file()


def test_train_classification_metrics_keys_and_ranges(tmp_path: Path) -> None:
    """``metrics.json`` carries the fitted-result keys with sensible ranges."""
    config = _make_project(tmp_path)
    train(config)
    metrics = json.loads((_run_dir(tmp_path) / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["n_classes"] == 2
    assert metrics["n_train"] + metrics["n_test"] == _N
    # Linearly separable target; default logistic regression should clear 0.9.
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["accuracy"] >= 0.9
    # log_loss is non-negative; ROC AUC lies in [0, 1] and beats random.
    assert metrics["log_loss"] >= 0.0
    assert 0.5 <= metrics["roc_auc"] <= 1.0
    # Experiment identity lives in config.resolved.yaml, not duplicated here.
    assert not ({"model_name", "label", "calibration"} & metrics.keys())


def test_train_scale_features_wraps_estimator_in_pipeline(tmp_path: Path) -> None:
    """``scale_features: true`` fits a StandardScaler→estimator pipeline, still sane."""
    import joblib

    config = _make_project(tmp_path)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["scale_features"] = True
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    common = [
        "-c",
        "commit.gpgsign=false",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "user.name=test",
    ]
    subprocess.run(["git", *common, "add", "-A"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", *common, "commit", "--quiet", "-m", "enable scaling"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    train(config)
    run_dir = _run_dir(tmp_path)
    model = joblib.load(run_dir / "intermediate" / "model.joblib")
    # The fitted estimator is a pipeline with the scaler in front of the clf.
    assert isinstance(model, Pipeline)
    assert isinstance(model.named_steps["scaler"], StandardScaler)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["accuracy"] >= 0.9
    assert metrics["log_loss"] >= 0.0


def test_train_defaults_to_unscaled_bare_estimator(tmp_path: Path) -> None:
    """Without ``scale_features`` the fitted model is the bare estimator, not a pipeline."""
    import joblib

    config = _make_project(tmp_path)
    train(config)
    model = joblib.load(_run_dir(tmp_path) / "intermediate" / "model.joblib")
    assert not isinstance(model, Pipeline)


def test_train_classification_emits_per_class_and_pr_auc(tmp_path: Path) -> None:
    """Binary metrics include per-class P/R/F1 and per-class ``pr_auc_<cls>``."""
    config = _make_project(tmp_path)
    train(config)
    metrics = json.loads((_run_dir(tmp_path) / "metrics.json").read_text(encoding="utf-8"))
    # Per-class keys for both classes (labels 0 and 1), including PR-AUC.
    for cls in (0, 1):
        for stat in ("precision", "recall", "f1", "pr_auc"):
            key = f"{stat}_{cls}"
            assert key in metrics, key
            assert 0.0 <= metrics[key] <= 1.0
    # Separable data clears chance for both positive-class choices (prevalence 0.5).
    assert metrics["pr_auc_0"] >= 0.5
    assert metrics["pr_auc_1"] >= 0.5
    # The bare positive-only ``pr_auc`` is gone — replaced by the per-class pair.
    assert "pr_auc" not in metrics


def test_train_n_features_selects_top_k(tmp_path: Path) -> None:
    """``n_features`` narrows the fit to the top-k features; default uses all."""
    import joblib

    config = _make_project(tmp_path)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    n_all = len(cfg["features"])
    cfg["n_features"] = 5
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    _commit_all(tmp_path, "cap features")
    train(config)
    model = joblib.load(_run_dir(tmp_path) / "intermediate" / "model.joblib")
    # The fitted estimator sees only the 5 selected columns, not all of them.
    assert model.n_features_in_ == 5
    assert n_all > 5


def test_train_n_features_above_count_uses_all(tmp_path: Path) -> None:
    """``n_features`` larger than the candidate count clamps to all features."""
    import joblib

    config = _make_project(tmp_path)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    n_all = len(cfg["features"])
    cfg["n_features"] = n_all + 100
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    _commit_all(tmp_path, "cap above count")
    train(config)
    model = joblib.load(_run_dir(tmp_path) / "intermediate" / "model.joblib")
    assert model.n_features_in_ == n_all


def test_train_random_forest_estimator(tmp_path: Path) -> None:
    """``model.name: random_forest`` fits a RandomForestClassifier with valid metrics."""
    import joblib
    from sklearn.ensemble import RandomForestClassifier

    config = _make_project(tmp_path)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    # Small forest keeps the test fast; the synthetic data is linearly separable.
    cfg["model"] = {"name": "random_forest", "params": {"n_estimators": 25}}
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    _commit_all(tmp_path, "random forest")
    train(config)
    model = joblib.load(_run_dir(tmp_path) / "intermediate" / "model.joblib")
    assert isinstance(model, RandomForestClassifier)
    metrics = json.loads((_run_dir(tmp_path) / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["accuracy"] >= 0.9
    assert 0.5 <= metrics["roc_auc"] <= 1.0


def test_classifier_rejects_unknown_model_name(tmp_path: Path) -> None:
    """An unsupported ``model.name`` fails fast rather than silently no-op-ing."""
    config = _make_project(tmp_path)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["model"] = {"name": "xgboost", "params": {}}
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    _commit_all(tmp_path, "bogus model")
    with pytest.raises(ValueError, match="unknown classification model_name"):
        train(config)


def test_train_classification_refuses_empty_features(tmp_path: Path) -> None:
    """Empty ``features:`` on a classification config bails before clobbering results."""
    config = _make_project(tmp_path)
    # Re-write the experiment to drop features and recommit so the tree is clean.
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["features"] = []
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    common = [
        "-c",
        "commit.gpgsign=false",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "user.name=test",
    ]
    subprocess.run(["git", *common, "add", "-A"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", *common, "commit", "--quiet", "-m", "drop features"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    with pytest.raises(SystemExit) as exc:
        train(config)
    assert exc.value.code == 1


def test_train_refuses_feature_absent_from_frame(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A feature named in the config but missing from the frame bails cleanly.

    The precondition runs before the clobber, so it names the missing column and
    leaves no results — rather than surfacing a raw Pandera SchemaError.
    """
    config = _make_project(tmp_path)
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["features"] = [*cfg["features"], "ENSG_not_in_frame"]
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    _commit_all(tmp_path, "add bogus feature")
    with pytest.raises(SystemExit) as exc:
        train(config)
    assert exc.value.code == 1
    assert "ENSG_not_in_frame" in capsys.readouterr().err
    assert not (_run_dir(tmp_path) / "manifest.json").exists()
