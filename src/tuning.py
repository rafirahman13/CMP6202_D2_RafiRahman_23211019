"""Cross-validation engines: repeated CV with out-of-fold predictions,
randomised hyperparameter search, and nested CV.

All functions operate on the TRAINING data only. Every fold re-fits the whole
pipeline (preprocessing + selection + resampling + model) so validation
folds never inform any fitted step.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from config import Config
from src.evaluation import ranking_metrics


def model_scores(fitted: Any, X: pd.DataFrame) -> np.ndarray:
    """Positive-class probability, or the decision function for non-probabilistic models."""
    if hasattr(fitted, "predict_proba"):
        try:
            return fitted.predict_proba(X)[:, 1]
        except AttributeError:  # e.g. SVC(probability=False) exposes the method lazily
            pass
    return fitted.decision_function(X)


@dataclass
class CVResult:
    """Fold-level scores and out-of-fold (OOF) predictions of one pipeline."""

    folds: pd.DataFrame
    oof: np.ndarray  # shape (n_samples, n_repeats)
    extras: list = field(default_factory=list)

    @property
    def oof_mean(self) -> np.ndarray:
        """OOF score averaged over repeats (each sample is predicted once per repeat)."""
        return self.oof.mean(axis=1)

    def summary(self, metric: str = "pr_auc") -> tuple[float, float]:
        """Mean and standard deviation of the metric across the CV folds."""
        return float(self.folds[metric].mean()), float(self.folds[metric].std(ddof=1))


def _fit_fold(pipe, X, y, tr, va, probabilistic, collect):
    """Fit a clone of the pipeline on one training fold and score the validation fold."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence chatter from small folds
        start = time.perf_counter()
        fitted = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        fit_s = time.perf_counter() - start
        s = model_scores(fitted, X.iloc[va])
    metrics = ranking_metrics(y.iloc[va].to_numpy(), s, probabilistic)
    metrics["fit_seconds"] = fit_s
    extra = collect(fitted) if collect else None
    return va, s, metrics, extra


def repeated_cv(
    pipe,
    X: pd.DataFrame,
    y: pd.Series,
    cfg: Config,
    repeats: int | None = None,
    probabilistic: bool = True,
    collect: Callable | None = None,
    seed_offset: int = 0,
) -> CVResult:
    """Repeated stratified k-fold CV. The same seeds are used for every model,
    so fold scores are PAIRED across models (required by the corrected t-test)."""
    repeats = repeats or cfg.cv_repeats
    tasks = []
    for r in range(repeats):
        skf = StratifiedKFold(cfg.cv_folds, shuffle=True, random_state=cfg.seed + seed_offset + r)
        for f, (tr, va) in enumerate(skf.split(X, y)):
            tasks.append((r, f, tr, va))
    results = Parallel(n_jobs=cfg.n_jobs)(
        delayed(_fit_fold)(pipe, X, y, tr, va, probabilistic, collect) for _, _, tr, va in tasks
    )
    oof = np.zeros((len(y), repeats))
    rows, extras = [], []
    for (r, f, _, _), (va, s, m, extra) in zip(tasks, results, strict=False):
        oof[va, r] = s
        rows.append({"repeat": r, "fold": f, **m})
        extras.append(extra)
    return CVResult(pd.DataFrame(rows), oof, extras)


def tune(
    pipe,
    space: dict,
    X: pd.DataFrame,
    y: pd.Series,
    cfg: Config,
    n_iter: int | None = None,
    folds: int | None = None,
    seed_offset: int = 100,
) -> RandomizedSearchCV:
    """Randomised search maximising PR-AUC. A different CV seed from the
    evaluation CV is used so the reported repeated-CV score is not computed on
    exactly the folds the search optimised."""
    search = RandomizedSearchCV(
        pipe,
        space,
        n_iter=n_iter or cfg.search_iter,
        scoring="average_precision",
        cv=StratifiedKFold(folds or cfg.cv_folds, shuffle=True, random_state=cfg.seed + seed_offset),
        random_state=cfg.seed,
        n_jobs=cfg.n_jobs,
        refit=True,
        error_score="raise",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X, y)
    return search


def nested_cv(pipe, space: dict, X: pd.DataFrame, y: pd.Series, cfg: Config) -> pd.DataFrame:
    """Outer CV estimates the performance of the WHOLE tuning procedure; the
    inner randomised search never sees the outer validation fold. The gap
    between nested and non-nested scores measures selection optimism."""
    outer = StratifiedKFold(cfg.nested_outer_folds, shuffle=True, random_state=cfg.seed + 200)
    rows = []
    for f, (tr, va) in enumerate(outer.split(X, y)):
        search = tune(
            pipe,
            space,
            X.iloc[tr],
            y.iloc[tr],
            cfg,
            n_iter=cfg.nested_iter,
            folds=cfg.inner_folds,
            seed_offset=300 + f,
        )
        s = model_scores(search.best_estimator_, X.iloc[va])
        m = ranking_metrics(y.iloc[va].to_numpy(), s)
        rows.append(
            {
                "outer_fold": f,
                "inner_best": search.best_score_,
                **m,
                "best_params": {k: _plain(v) for k, v in search.best_params_.items()},
            }
        )
    return pd.DataFrame(rows)


def _plain(v: Any) -> Any:
    """Make search parameters printable/JSON-safe."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (str, int, float, bool, type(None), tuple)):
        return v
    return type(v).__name__
