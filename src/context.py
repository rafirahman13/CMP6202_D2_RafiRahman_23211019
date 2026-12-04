"""Shared state and helpers for the pipeline stages (Context, CV summaries, model labels)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone

from config import Config
from src import plots
from src.models import FAMILIES
from src.report_numbers import NumberStore
from src.split import load_train
from src.utils import cached_stage, config_fingerprint, get_logger

BAGGING, BOOSTING = ("rf", "et"), ("hgb", "xgb", "lgbm")  # family keys grouped for the ensemble choice


@dataclass
class Context:
    """Shared state passed between stages."""

    cfg: Config
    recompute: bool = False
    store: NumberStore = field(init=False)
    log: logging.Logger = field(init=False)
    results: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Create the output folders, the number store and the run logger."""
        self.cfg.ensure_dirs()
        self.store = NumberStore(self.cfg.numbers_path)
        self.log = get_logger(log_file=self.cfg.log_dir / "run_all.log")

    def cache(self, name, func):
        """Return the cached result of func under name, computing it once."""
        return cached_stage(
            self.cfg.cache_dir, name, func, self.recompute, fingerprint=config_fingerprint(self.cfg)
        )

    def fig(self, name: str):
        """Path of a figure file in the figures directory."""
        return self.cfg.fig_dir / f"{name}.png"

    def table(
        self, df: pd.DataFrame, name: str, title: str | None = None, png: bool = True, **kwargs
    ) -> pd.DataFrame:
        """Save a table as CSV (exact values) and as a PNG image (report variant)."""
        df.to_csv(self.cfg.table_dir / f"{name}.csv", index=False)
        if png:
            plots.table_png(df, self.cfg.table_png_dir / f"{name}.png", title, **kwargs)
        return df

    def train(self):
        """Training features and target (the test file is never opened here)."""
        if "train" not in self.results:
            self.results["train"] = load_train(self.cfg)
        return self.results["train"]


def fmt(x: float, d: int = 3) -> str:
    """Format a number to d decimal places for the report."""
    return f"{x:.{d}f}"


def mean_ci(values: np.ndarray) -> tuple[float, float]:
    """Mean and half-width of a 95% t-interval (descriptive across CV folds)."""
    from scipy import stats

    v = np.asarray(values)
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def tuned_pipeline(ctx: Context, key: str):
    """Unfitted pipeline built with the tuned hyperparameters of one family."""
    return clone(ctx.results["searches"][key]["best_estimator"])


def best_of(ctx: Context, keys: tuple[str, ...]) -> str:
    """Key of the family with the best tuned CV PR-AUC among the given keys."""
    return max(keys, key=lambda k: ctx.results["tuned"][k].summary()[0])


def label_of(key: str) -> str:
    """Human-readable model name for a family key."""
    return "Soft-voting ensemble" if key == "vote" else FAMILIES[key].label
