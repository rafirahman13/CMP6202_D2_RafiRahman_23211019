"""Custom scikit-learn transformers used INSIDE cross-validation folds.

Every statistic these transformers learn (quantiles, correlations, feature
scores) is computed in ``fit`` from the training part of a fold only and then
applied unchanged in ``transform``. Because they live inside a Pipeline, the
validation fold (and later the test set) never influences what they learn,
which is the core leakage control of this project.

Pattern follows the scikit-learn developer guide on custom estimators:
https://scikit-learn.org/stable/developers/develop.html
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SELECTION_METHODS = ("anova", "mi", "l1", "tree", "perm")


def _as_frame(X) -> pd.DataFrame:
    """Keep column names flowing through the pipeline (needed for stability analysis)."""
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(np.asarray(X), columns=[f"x{i}" for i in range(np.asarray(X).shape[1])])


class DropConstant(BaseEstimator, TransformerMixin):
    """Drop columns with a single value in the training fold (e.g. 'Net Income Flag')."""

    def fit(self, X, y=None):
        """Learn parameters from the training fold only."""
        X = _as_frame(X)
        self.keep_ = [c for c in X.columns if X[c].nunique(dropna=False) > 1]
        self.feature_names_in_ = np.array(X.columns)
        return self

    def transform(self, X):
        """Apply the learned parameters to new data."""
        return _as_frame(X)[self.keep_]

    def get_feature_names_out(self, input_features=None):
        """Names of the output features."""
        return np.array(self.keep_)


class ClipOutliers(BaseEstimator, TransformerMixin):
    """Winsorise each feature to fold-train quantiles (default 1st-99th percentile).

    Motivation: 24 features mix [0, 1] ratios with raw values up to 1e10 (a
    source scaling inconsistency). Clipping limits the leverage of those values
    on distance- and gradient-based models without deleting firms.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99) -> None:
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        """Learn parameters from the training fold only."""
        X = _as_frame(X)
        self.low_ = X.quantile(self.lower)
        self.high_ = X.quantile(self.upper)
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        """Apply the learned parameters to new data."""
        X = _as_frame(X)
        return X.clip(lower=self.low_, upper=self.high_, axis=1)

    def get_feature_names_out(self, input_features=None):
        """Names of the output features."""
        return np.array(self.columns_)


class CorrelationPruner(BaseEstimator, TransformerMixin):
    """Drop the later feature of any pair whose |Pearson r| exceeds ``threshold``.

    Highly collinear ratios (e.g. three ROA variants) add no information but
    inflate linear-model variance and split tree importances.
    """

    def __init__(self, threshold: float = 0.95) -> None:
        self.threshold = threshold

    def fit(self, X, y=None):
        """Learn parameters from the training fold only."""
        X = _as_frame(X)
        corr = np.abs(np.corrcoef(X.to_numpy(dtype=float), rowvar=False))
        corr = np.nan_to_num(corr)
        keep: list[int] = []
        for j in range(corr.shape[0]):
            # keep column j only if it is not too correlated with any kept column
            if all(corr[j, k] <= self.threshold for k in keep):
                keep.append(j)
        self.keep_ = [X.columns[j] for j in keep]
        self.dropped_ = [c for c in X.columns if c not in self.keep_]
        return self

    def transform(self, X):
        """Apply the learned parameters to new data."""
        return _as_frame(X)[self.keep_]

    def get_feature_names_out(self, input_features=None):
        """Names of the output features."""
        return np.array(self.keep_)


def _l1_scores(X: pd.DataFrame, y, random_state: int) -> np.ndarray:
    """|coefficient| of an L1 logistic model on standardised features."""
    Z = StandardScaler().fit_transform(X)
    model = LogisticRegression(
        l1_ratio=1.0,
        C=0.1,
        solver="liblinear",
        class_weight="balanced",
        random_state=random_state,
        max_iter=2000,
    )
    return np.abs(model.fit(Z, y).coef_.ravel())


def _perm_scores(X: pd.DataFrame, y, random_state: int) -> np.ndarray:
    """Permutation importance (PR-AUC drop) on an internal hold-out of the fold."""
    X_a, X_b, y_a, y_b = train_test_split(X, y, test_size=0.3, stratify=y, random_state=random_state)
    rf = RandomForestClassifier(
        n_estimators=150,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=1,
    ).fit(X_a, y_a)
    res = permutation_importance(
        rf,
        X_b,
        y_b,
        scoring="average_precision",
        n_repeats=3,
        random_state=random_state,
        n_jobs=1,
    )
    return res.importances_mean


class SelectK(BaseEstimator, TransformerMixin):
    """Keep the ``k`` best features according to one of five criteria.

    method: 'anova' (F-statistic), 'mi' (mutual information), 'l1' (sparse
    logistic regression), 'tree' (extra-trees impurity importance) or 'perm'
    (permutation importance). Scores are learned on the fold-train data only.
    """

    def __init__(self, method: str = "anova", k: int = 30, random_state: int = 42) -> None:
        self.method = method
        self.k = k
        self.random_state = random_state

    def _scores(self, X: pd.DataFrame, y) -> np.ndarray:
        """Score every feature for the chosen selection method (higher is better)."""
        if self.method == "anova":
            return np.nan_to_num(f_classif(X, y)[0])
        if self.method == "mi":
            return mutual_info_classif(X, y, random_state=self.random_state)
        if self.method == "l1":
            return _l1_scores(X, y, self.random_state)
        if self.method == "tree":
            et = ExtraTreesClassifier(
                n_estimators=200,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=self.random_state,
                n_jobs=1,
            )
            return et.fit(X, y).feature_importances_
        if self.method == "perm":
            return _perm_scores(X, y, self.random_state)
        raise ValueError(f"Unknown selection method: {self.method}")

    def fit(self, X, y):
        """Learn parameters from the training fold only."""
        X = _as_frame(X)
        if self.k >= X.shape[1]:
            self.scores_ = np.ones(X.shape[1])
            self.keep_ = list(X.columns)
            return self
        self.scores_ = self._scores(X, np.asarray(y))
        # stable sort -> deterministic tie-breaking by original column order
        order = np.argsort(-self.scores_, kind="stable")[: self.k]
        self.keep_ = [X.columns[i] for i in sorted(order)]
        return self

    def transform(self, X):
        """Apply the learned parameters to new data."""
        return _as_frame(X)[self.keep_]

    def get_feature_names_out(self, input_features=None):
        """Names of the output features."""
        return np.array(self.keep_)


class AnomalyCount(BaseEstimator, TransformerMixin):
    """Feature engineering: add the number of mixed-scale features (learned on
    the fold-train data as those whose maximum exceeds ``limit``) on which a
    firm takes a value above 1. It turns a data-quality pattern into a single
    explicit signal that a model can test, instead of ignoring it."""

    def __init__(self, limit: float = 1e6) -> None:
        self.limit = limit

    def fit(self, X, y=None):
        """Learn parameters from the training fold only."""
        X = _as_frame(X)
        self.feature_names_in_ = np.array(X.columns)
        self.columns_ = [c for c in X.columns if X[c].max() > self.limit]
        return self

    def transform(self, X):
        """Apply the learned parameters to new data."""
        X = _as_frame(X).copy()
        X["n_scale_anomalies"] = (X[self.columns_] > 1).sum(axis=1) if self.columns_ else 0
        return X

    def get_feature_names_out(self, input_features=None):
        """Names of the output features."""
        return np.array([*self.feature_names_in_, "n_scale_anomalies"])


class ScaleSplit(BaseEstimator, TransformerMixin):
    """Data-quality repair for mixed-scale columns (learned on the fold-train data).

    In each column whose maximum exceeds ``limit``, values above 1 are on a raw
    scale while the rest are normalised ratios. The transformer adds a 0/1 flag
    ``<col>__raw_scale`` and replaces raw-scale values by the fold-train median of
    the normalised values, so a linear model sees one consistent scale plus an
    explicit indicator instead of a bimodal column.
    """

    def __init__(self, limit: float = 1e6) -> None:
        self.limit = limit

    def fit(self, X, y=None):
        """Learn parameters from the training fold only."""
        X = _as_frame(X)
        self.feature_names_in_ = np.array(X.columns)
        self.columns_ = [c for c in X.columns if X[c].max() > self.limit]
        self.fill_ = {
            c: float(X.loc[X[c] <= 1, c].median()) if (X[c] <= 1).any() else 0.0 for c in self.columns_
        }
        return self

    def transform(self, X):
        """Apply the learned parameters to new data."""
        X = _as_frame(X).copy()
        for c in self.columns_:
            raw = X[c] > 1
            X[f"{c}__raw_scale"] = raw.astype(float)
            X.loc[raw, c] = self.fill_[c]
        return X

    def get_feature_names_out(self, input_features=None):
        """Names of the output features."""
        return np.array([*self.feature_names_in_, *(f"{c}__raw_scale" for c in self.columns_)])
