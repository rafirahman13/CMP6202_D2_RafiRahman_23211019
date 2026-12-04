"""Shared pytest fixtures: a small synthetic dataset and an isolated config."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config


@pytest.fixture
def toy() -> tuple[pd.DataFrame, pd.Series]:
    """600 rows, 10% positives, one constant, one duplicated and one informative column."""
    rng = np.random.default_rng(0)
    n = 600
    y = pd.Series((rng.random(n) < 0.1).astype(int), name="Bankrupt?")
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    X["signal"] = X["f0"] + 2.0 * y + rng.normal(scale=0.5, size=n)  # f0 plus label shift plus noise
    X["copy_f1"] = X["f1"] * 1.0001  # near-duplicate of f1
    X["const"] = 1.0  # constant column
    return X, y


@pytest.fixture
def tmp_cfg(tmp_path: Path, toy):
    """Config whose data and outputs live in a temporary folder."""
    X, y = toy
    raw = tmp_path / "data" / "raw" / "data.csv"
    raw.parent.mkdir(parents=True)
    pd.concat([y, X], axis=1).to_csv(raw, index=False)
    cfg = replace(
        get_config(fast=True),
        root=tmp_path,
        raw_csv=raw,
        processed_dir=tmp_path / "data" / "processed",
        n_jobs=1,
    )
    cfg.ensure_dirs()
    return cfg
