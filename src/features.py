"""Feature-selection study, selection stability and the ablation grid (RQ2).

Every selector is evaluated INSIDE the CV folds through the pipeline, so the
features are re-selected on each fold's training data. Selecting on the full
training set first and then cross-validating would leak information and
inflate scores (Ambroise and McLachlan's selection-bias argument).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import Config
from src.models import FAMILIES
from src.pipelines import build_pipeline
from src.stats_tests import mean_pairwise_jaccard
from src.transformers import CorrelationPruner, DropConstant, SelectK
from src.tuning import repeated_cv
from src.utils import get_logger

LOG = get_logger()
SELECTORS = ("anova", "mi", "l1", "tree")


def _row(label: str, method: str, k, res) -> dict:
    """One result row of the selection study: mean and SD of PR-AUC for a selector and k."""
    mean, sd = res.summary("pr_auc")
    return {
        "model": label,
        "method": method,
        "k": k,
        "pr_auc_mean": mean,
        "pr_auc_sd": sd,
        "roc_auc_mean": res.folds["roc_auc"].mean(),
        "fit_seconds": res.folds["fit_seconds"].mean(),
    }


def selection_study(X: pd.DataFrame, y: pd.Series, cfg: Config) -> pd.DataFrame:
    """Compare all/pruned/ANOVA/MI/L1/tree/permutation/PCA and sweep k, for a
    linear model (LR) and a tree ensemble (ET), whose sensitivity to redundant
    features is expected to differ (hypothesis H2)."""
    rows = []
    reps = cfg.ablation_repeats
    for key in ("lr", "et"):
        fam = FAMILIES[key]
        base = {"prune": False, "select": None}
        rows.append(_row(key, "all", X.shape[1] - 1, repeated_cv(fam.pipeline(**base), X, y, cfg, reps)))
        rows.append(
            _row(
                key,
                "corr_pruned",
                "auto",
                repeated_cv(fam.pipeline(prune=True, select=None), X, y, cfg, reps),
            )
        )
        for method, k in itertools.product(SELECTORS, cfg.k_sweep):
            if k >= X.shape[1] - 1:
                continue  # identical to 'all'
            res = repeated_cv(fam.pipeline(prune=False, select=method, k=k), X, y, cfg, reps)
            rows.append(_row(key, method, k, res))
        rows.append(
            _row(
                key,
                "perm",
                cfg.k_features,
                repeated_cv(fam.pipeline(prune=False, select="perm", k=cfg.k_features), X, y, cfg, reps),
            )
        )
        for n_comp in (10, 20, 0.95):
            # PCA needs scaled inputs; it is fitted inside each fold
            res = repeated_cv(
                fam.pipeline(prune=False, select=None, scale=True, clip=True, pca=n_comp), X, y, cfg, reps
            )
            rows.append(_row(key, "pca", n_comp, res))
        LOG.info("selection study done for %s", key)
    return pd.DataFrame(rows)


def selection_stability(
    X: pd.DataFrame, y: pd.Series, cfg: Config, k: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit each selector on every CV training fold and measure how consistently
    the same features are chosen (mean pairwise Jaccard + selection frequency)."""
    folds: list[np.ndarray] = []
    for r in range(cfg.cv_repeats):
        skf = StratifiedKFold(cfg.cv_folds, shuffle=True, random_state=cfg.seed + r)
        folds.extend(tr for tr, _ in skf.split(X, y))
    summary, freq = [], {}
    for method in (*SELECTORS, "corr_pruned"):
        sets = []
        for tr in folds:
            Xt = DropConstant().fit_transform(X.iloc[tr])
            if method == "corr_pruned":
                sel = CorrelationPruner(cfg.corr_threshold).fit(Xt)
            else:
                sel = SelectK(method, k, cfg.seed).fit(Xt, y.iloc[tr])
            sets.append(set(sel.keep_))
        summary.append(
            {
                "method": method,
                "k": len(sets[0]),
                "mean_jaccard": mean_pairwise_jaccard(sets),
                "n_always_selected": len(set.intersection(*sets)),
            }
        )
        counts = pd.Series([f for s in sets for f in s]).value_counts() / len(sets)
        freq[method] = counts
    return pd.DataFrame(summary), pd.DataFrame(freq).fillna(0.0)


ABLATION_MODELS = ("lr", "rf", "hgb")
ABLATION_SELECTION = ("all", "corr_pruned", "anova", "mi", "l1")
ABLATION_IMBALANCE = ("class_weight", "smote")
ABLATION_OUTLIER = ("none", "winsorise")


def _ablation_pipeline(model_key: str, selection: str, imbalance: str, outlier: str, cfg: Config):
    """Build one pipeline of the ablation grid from its model and three factor levels."""
    fam = FAMILIES[model_key]
    model = fam.make(cfg.seed)
    if imbalance == "smote":  # SMOTE replaces class weighting, so switch weights off
        model.set_params(class_weight=None)
    if (
        model_key == "rf"
    ):  # fewer trees keep the 60-config grid affordable (assumed not to change the ranking of settings)
        model.set_params(n_estimators=200)
    return build_pipeline(
        model,
        clip=outlier == "winsorise",
        prune=selection == "corr_pruned",
        select=selection if selection in SELECTORS else None,
        k=cfg.k_features,
        scale=model_key == "lr",
        smote=imbalance == "smote",
        seed=cfg.seed,
        corr_threshold=cfg.corr_threshold,
        clip_quantiles=cfg.clip_quantiles,
    )


def ablation_grid(X: pd.DataFrame, y: pd.Series, cfg: Config) -> pd.DataFrame:
    """Full factorial: 3 models x 5 selection x 2 imbalance x 2 outlier = 60 configs."""
    rows = []
    grid = list(itertools.product(ABLATION_MODELS, ABLATION_SELECTION, ABLATION_IMBALANCE, ABLATION_OUTLIER))
    for i, (m, s, imb, o) in enumerate(grid, 1):
        res = repeated_cv(_ablation_pipeline(m, s, imb, o, cfg), X, y, cfg, cfg.ablation_repeats)
        mean, sd = res.summary("pr_auc")
        rows.append(
            {
                "model": m,
                "selection": s,
                "imbalance": imb,
                "outlier": o,
                "pr_auc_mean": mean,
                "pr_auc_sd": sd,
                "roc_auc_mean": res.folds["roc_auc"].mean(),
                "brier_mean": res.folds["brier"].mean(),
                "fit_seconds": res.folds["fit_seconds"].mean(),
            }
        )
        if i % 10 == 0:
            LOG.info("ablation %d/%d", i, len(grid))
    return pd.DataFrame(rows)


def main_effects(ablation: pd.DataFrame) -> pd.DataFrame:
    """Average PR-AUC per factor level within each model (how much each choice matters)."""
    out = []
    for factor in ("selection", "imbalance", "outlier"):
        g = ablation.groupby(["model", factor])["pr_auc_mean"].mean().reset_index()
        g = g.rename(columns={factor: "level"})
        g.insert(1, "factor", factor)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def shuffled_label_scores(pipe, X: pd.DataFrame, y: pd.Series, cfg: Config) -> np.ndarray:
    """Negative control: with permuted labels PR-AUC should fall to the base rate.
    A score well above it would signal label leakage; falling to the base rate
    does not by itself rule out other leakage, such as temporal or proxy leakage."""
    rng = np.random.default_rng(cfg.seed)
    scores = []
    for _ in range(cfg.n_shuffle_runs):
        y_perm = pd.Series(rng.permutation(y.to_numpy()), index=y.index)
        res = repeated_cv(pipe, X, y_perm, cfg, repeats=1, seed_offset=500)
        scores.append(res.summary("pr_auc")[0])
    return np.array(scores)
