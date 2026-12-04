"""Same seed -> identical cross-validation results; configuration is immutable."""

import dataclasses

import numpy as np
import pytest

from config import get_config
from src.models import FAMILIES
from src.tuning import repeated_cv


def test_repeated_cv_is_deterministic(toy, tmp_cfg):
    """Two runs of repeated CV with the same seed give identical predictions and scores."""
    X, y = toy
    pipe = FAMILIES["lr"].pipeline(42, select=None)
    a = repeated_cv(pipe, X.drop(columns="const"), y, tmp_cfg, repeats=1)
    b = repeated_cv(pipe, X.drop(columns="const"), y, tmp_cfg, repeats=1)
    assert np.allclose(a.oof, b.oof)
    assert a.folds["pr_auc"].tolist() == b.folds["pr_auc"].tolist()


def test_tree_family_deterministic(toy, tmp_cfg):
    """A boosted-tree pipeline gives identical out-of-fold predictions on repeated runs."""
    X, y = toy
    pipe = FAMILIES["lgbm"].pipeline(42)
    a = repeated_cv(pipe, X, y, tmp_cfg, repeats=1).oof
    b = repeated_cv(pipe, X, y, tmp_cfg, repeats=1).oof
    assert np.allclose(a, b)


def test_config_is_frozen():
    """The configuration dataclass cannot be modified after creation."""
    cfg = get_config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 1  # type: ignore[misc]
