"""Leakage-safe pipeline factory.

All preprocessing, feature selection and resampling are steps of one
``imblearn.pipeline.Pipeline``. When the pipeline is cross-validated, each step
is re-fitted on the training part of every fold, and SMOTE only ever creates
synthetic minority rows inside that training part (imbalanced-learn applies
samplers during ``fit`` only, never during ``predict``). Disabled steps are set
to ``"passthrough"`` so hyperparameter searches can switch them on and off.

Reference for the sampler-in-pipeline pattern: imbalanced-learn user guide,
"Pipeline and samplers", https://imbalanced-learn.org/stable/common_pitfalls.html
"""

from __future__ import annotations

from typing import Any

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.transformers import ClipOutliers, CorrelationPruner, DropConstant, SelectK

STEP_ORDER = ("drop_const", "clip", "prune", "select", "scale", "pca", "smote", "model")


def build_pipeline(
    model: Any,
    *,
    clip: bool = False,
    prune: bool = False,
    select: str | None = None,
    k: int = 30,
    scale: bool = False,
    pca: int | float | None = None,
    smote: bool = False,
    seed: int = 42,
    corr_threshold: float = 0.95,
    clip_quantiles: tuple[float, float] = (0.01, 0.99),
) -> Pipeline:
    """Assemble the fixed-order pipeline: drop_const -> clip -> prune -> select
    -> scale -> pca -> smote -> model. Order matters: selection happens on
    unscaled data (the scores are scale-free or standardise internally),
    scaling precedes PCA and SMOTE because both are scale-sensitive (PCA through
    variance, SMOTE through nearest-neighbour distances)."""
    scaler = StandardScaler().set_output(transform="pandas")
    steps = [
        ("drop_const", DropConstant()),
        ("clip", ClipOutliers(*clip_quantiles) if clip else "passthrough"),
        ("prune", CorrelationPruner(corr_threshold) if prune else "passthrough"),
        ("select", SelectK(select, k, seed) if select else "passthrough"),
        ("scale", scaler if scale else "passthrough"),
        ("pca", PCA(n_components=pca, random_state=seed) if pca else "passthrough"),
        ("smote", SMOTE(random_state=seed) if smote else "passthrough"),
        ("model", model),
    ]
    return Pipeline(steps)


def describe_pipeline(pipe: Pipeline) -> str:
    """Short human-readable summary of the active steps (used in tables/logs)."""
    active = []
    for name, step in pipe.steps:
        if step == "passthrough" or name == "drop_const":
            continue
        if name == "select":
            active.append(f"select[{step.method},k={step.k}]")
        elif name == "model":
            active.append(type(step).__name__)
        else:
            active.append(name)
    return " -> ".join(active)


def selected_features(fitted: Pipeline) -> list[str]:
    """Names of the features reaching the model (before scaling/PCA)."""
    names = list(fitted.named_steps["drop_const"].keep_)
    for step_name in ("prune", "select"):
        step = fitted.named_steps[step_name]
        if step != "passthrough":
            names = list(step.keep_)
    return names
