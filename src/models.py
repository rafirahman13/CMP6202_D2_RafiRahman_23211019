"""Model families, their default preprocessing and their search spaces.

Each family records WHY it is included (``rationale``) so the report's
algorithm justification (Section 3.1) is traceable to code. Estimators use
``n_jobs=1`` because parallelism is applied across CV folds instead; nesting
both would oversubscribe the CPU.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.pipelines import build_pipeline


@dataclass(frozen=True)
class Family:
    """A model family = estimator factory + default preprocessing + search space."""

    key: str
    label: str
    make: Callable[[int], Any]
    prep: dict = field(default_factory=dict)
    space: dict = field(default_factory=dict)
    rationale: str = ""
    probabilistic: bool = True

    def pipeline(self, seed: int = 42, **overrides: Any):
        """Build the unfitted pipeline for one random seed."""
        params = {**self.prep, **overrides}
        return build_pipeline(self.make(seed), seed=seed, **params)


LINEAR_PREP = {"clip": True, "prune": True, "scale": True}

FAMILIES: dict[str, Family] = {
    "dummy": Family(
        "dummy",
        "Dummy (prior)",
        lambda s: DummyClassifier(strategy="prior"),
        rationale="No-skill reference: PR-AUC equals the base rate.",
    ),
    "lr": Family(
        "lr",
        "Logistic regression",
        lambda s: LogisticRegression(
            C=1.0,
            l1_ratio=0.0,
            solver="liblinear",
            class_weight="balanced",
            max_iter=5000,
            random_state=s,
        ),
        prep={**LINEAR_PREP, "select": "anova", "k": 30},
        space={
            "model__C": loguniform(1e-3, 1e2),
            "model__l1_ratio": [0.0, 1.0],
            "prune__threshold": [0.90, 0.95, 0.99],
            "select__method": ["anova", "mi", "l1", "tree"],
            "select__k": [10, 20, 30, 45, 94],  # 94 = keep all non-constant features
        },
        rationale="Interpretable linear baseline used in credit scoring; class "
        "weights distort its probabilities, so it needs clipping, collinearity "
        "control and calibration before costs are computed.",
    ),
    "knn": Family(
        "knn",
        "k-nearest neighbours",
        lambda s: KNeighborsClassifier(n_neighbors=25, weights="distance"),
        prep={**LINEAR_PREP, "select": "anova", "k": 20, "smote": True},
        space={
            "model__n_neighbors": randint(5, 81),
            "model__weights": ["uniform", "distance"],
            "select__k": [10, 15, 20, 30],
        },
        rationale="Local, non-parametric; tests whether similar firms share "
        "outcomes; sensitive to scale and dimensionality.",
    ),
    "svm": Family(
        "svm",
        "SVM (RBF)",
        lambda s: SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=s),
        prep={**LINEAR_PREP, "select": "anova", "k": 30},
        space={
            "model__C": loguniform(1e-1, 1e2),
            "model__gamma": loguniform(1e-4, 1e-1),
            "select__k": [15, 30, 45],
        },
        rationale="Margin-based non-linear boundary; scores are not probabilities, "
        "so it is compared on ranking metrics only.",
        probabilistic=False,
    ),
    "rf": Family(
        "rf",
        "Random forest",
        lambda s: RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=s,
            n_jobs=1,
        ),
        space={
            "model__max_depth": [None, 6, 10, 16],
            "model__min_samples_leaf": [1, 2, 5, 10],
            "model__max_features": ["sqrt", 0.2, 0.4],
            "model__class_weight": ["balanced_subsample", "balanced", None],
        },
        rationale="Bagged trees: invariant to monotone scaling and robust to the "
        "heavy tails and scale anomalies found in EDA.",
    ),
    "et": Family(
        "et",
        "Extra trees",
        lambda s: ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=s,
            n_jobs=1,
        ),
        space={
            "model__max_depth": [None, 6, 10, 16],
            "model__min_samples_leaf": [1, 2, 5, 10],
            "model__max_features": ["sqrt", 0.2, 0.4],
            "model__class_weight": ["balanced_subsample", "balanced", None],
        },
        rationale="More randomised trees: lower variance than RF on small, noisy, " "collinear data.",
    ),
    "hgb": Family(
        "hgb",
        "Hist. gradient boosting",
        lambda s: HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=False,
            random_state=s,
        ),
        space={
            "model__learning_rate": loguniform(0.02, 0.2),
            "model__max_iter": [150, 300, 500],
            "model__max_leaf_nodes": [7, 15, 31],
            "model__min_samples_leaf": [10, 20, 40],
            "model__l2_regularization": loguniform(1e-3, 10),
            "model__class_weight": ["balanced", None],
        },
        rationale="Boosting captures non-linear thresholds and interactions in "
        "financial ratios; histogram binning is fast and outlier-tolerant.",
    ),
    "xgb": Family(
        "xgb",
        "XGBoost",
        lambda s: XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=1,
            scale_pos_weight=15,
            reg_lambda=1.0,
            eval_metric="aucpr",
            tree_method="hist",
            random_state=s,
            n_jobs=1,
        ),
        space={
            "model__n_estimators": [200, 400, 700],
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": [2, 3, 4, 6],
            "model__subsample": [0.6, 0.8, 1.0],
            "model__colsample_bytree": [0.4, 0.6, 0.8, 1.0],
            "model__min_child_weight": [1, 3, 5],
            "model__scale_pos_weight": [1, 5, 15, 30],
            "model__reg_lambda": loguniform(0.1, 10),
        },
        rationale="Regularised boosting widely used for bankruptcy prediction; "
        "scale_pos_weight handles imbalance.",
    ),
    "lgbm": Family(
        "lgbm",
        "LightGBM",
        lambda s: LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=s,
            n_jobs=1,
            verbose=-1,
            deterministic=True,
            force_row_wise=True,
        ),
        space={
            "model__n_estimators": [200, 400, 700],
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__num_leaves": [7, 15, 31],
            "model__min_child_samples": [10, 20, 40],
            "model__subsample": [0.6, 0.8, 1.0],
            "model__colsample_bytree": [0.4, 0.6, 0.8, 1.0],
            "model__reg_lambda": loguniform(1e-3, 10),
            "model__class_weight": ["balanced", None],
        },
        rationale="Leaf-wise boosting; a second gradient-boosting implementation "
        "to check that conclusions do not depend on one library.",
    ),
    "mlp": Family(
        "mlp",
        "Neural network (MLP)",
        lambda s: MLPClassifier(
            hidden_layer_sizes=(32,),
            alpha=1e-3,
            learning_rate_init=1e-3,
            # no early stopping: its internal validation split would contain SMOTE rows
            max_iter=300,
            early_stopping=False,
            random_state=s,
        ),
        prep={**LINEAR_PREP, "smote": True},
        space={
            "model__hidden_layer_sizes": [(16,), (32,), (64,), (32, 16)],
            "model__alpha": loguniform(1e-5, 1e-1),
            "model__learning_rate_init": loguniform(1e-4, 1e-2),
        },
        rationale="Small neural network to test whether a flexible model gains "
        "anything on 154 training positives (expected: overfitting risk).",
    ),
}

TUNED_FAMILIES = ("lr", "knn", "svm", "rf", "et", "hgb", "xgb", "lgbm", "mlp")


def get_family(key: str) -> Family:
    """Look up a model-family specification by key."""
    return FAMILIES[key]
