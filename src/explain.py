"""Model interpretation and error analysis (run only AFTER the freeze).

- SHAP TreeExplainer (Lundberg and Lee, 2017) for global and local attributions. It is applied to the
  boosting (XGBoost) member of the deployed ensemble, not to the calibrated ensemble as a whole;
  model-agnostic methods would be needed to explain the ensemble itself.
- Permutation importance on the test set (drop in PR-AUC when a feature is shuffled).
- Partial dependence for the top features.
- Error analysis: where do missed bankruptcies (false negatives) sit relative
  to healthy firms on the most important features?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from shap.plots._style import style_context
from sklearn.inspection import PartialDependenceDisplay, permutation_importance

from src import plots
from src.plots import save_fig, shorten


def tree_component(pipe):
    """Return (preprocessing pipeline, tree model) for SHAP. Works for a plain
    pipeline whose last step is a tree ensemble."""
    return pipe[:-1], pipe.named_steps["model"]


def shap_values(pipe, X: pd.DataFrame, max_rows: int = 2046):  # 2046 = size of the test set
    """SHAP values on the model's input space (after drop/clip/prune/select)."""
    prep, model = tree_component(pipe)
    Z = prep.transform(X.iloc[:max_rows])
    explainer = shap.TreeExplainer(model)
    sv = explainer(Z)
    if sv.values.ndim == 3:  # some sklearn ensembles return one slice per class
        sv = sv[:, :, 1]
    return sv


def shap_summary_figure(sv, path, max_display: int = 15):
    """Beeswarm summary of SHAP values."""
    import matplotlib.pyplot as plt

    sv = shap.Explanation(
        sv.values, sv.base_values, sv.data, feature_names=[shorten(f, 40) for f in sv.feature_names]
    )
    shap.plots.beeswarm(sv, max_display=max_display, show=False, plot_size=(7.0, 4.6), color=plots.SHAP_CMAP)
    fig = plt.gcf()
    fig.axes[0].tick_params(axis="y", labelsize=7)
    return save_fig(fig, path)


def shap_waterfall_figure(sv, i: int, path, max_display: int = 10):
    """Waterfall plot explaining one firm's prediction."""
    import matplotlib.pyplot as plt

    e = shap.Explanation(
        sv.values[i], sv.base_values[i], sv.data[i], feature_names=[shorten(f, 40) for f in sv.feature_names]
    )
    with style_context(
        primary_color_positive=plots.NAVY,
        primary_color_negative=plots.BLUE,
        secondary_color_positive="#7F93BD",
        secondary_color_negative=plots.SKY,
        text_color="white",
        tick_labels_color=plots.GREY,
    ):
        shap.plots.waterfall(e, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8.0, 4.8)
    fig.subplots_adjust(left=0.42, right=0.95)
    return save_fig(fig, path)


def mean_abs_shap(sv) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, sorted descending."""
    vals = np.abs(sv.values).mean(axis=0)
    return (
        pd.DataFrame({"feature": sv.feature_names, "mean": vals})
        .sort_values("mean", ascending=False)
        .reset_index(drop=True)
    )


def permutation_table(pipe, X: pd.DataFrame, y: pd.Series, seed: int, n_repeats: int = 10) -> pd.DataFrame:
    """Permutation importance (drop in PR-AUC) with repeats."""
    res = permutation_importance(
        pipe, X, y, scoring="average_precision", n_repeats=n_repeats, random_state=seed, n_jobs=-1
    )
    return (
        pd.DataFrame({"feature": X.columns, "mean": res.importances_mean, "sd": res.importances_std})
        .sort_values("mean", ascending=False)
        .reset_index(drop=True)
    )


def pdp_figure(pipe, X: pd.DataFrame, features: list[str], path):
    """Partial-dependence curves for the chosen features."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(features), figsize=(7.2, 2.7))
    Xs = X.sample(min(len(X), 800), random_state=0)  # PD on a sample keeps cost manageable
    PartialDependenceDisplay.from_estimator(
        pipe,
        Xs,
        features,
        kind="average",
        random_state=0,
        ax=axes,
        grid_resolution=30,
        response_method="predict_proba",
        percentiles=(0.02, 0.98),
        line_kw={"lw": 2, "color": plots.NAVY},
    )
    for i, (ax, f) in enumerate(zip(np.ravel(fig.axes), features, strict=False)):
        ax.set_xlabel(shorten(f, 44), fontsize=6.3, labelpad=8)
        ax.xaxis.get_offset_text().set_fontsize(6)
        ax.set_ylabel("Average predicted P(bankrupt)" if i == 0 else "", fontsize=7)
    return save_fig(fig, path)


def outcome_groups(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Label each firm as true positive, false negative, false positive or true negative."""
    lab = np.where(y == 1, np.where(pred == 1, "TP", "FN"), np.where(pred == 1, "FP", "TN"))
    return lab


def error_profile(
    X_test: pd.DataFrame, groups: np.ndarray, X_ref: pd.DataFrame, features: list[str]
) -> pd.DataFrame:
    """Median percentile of each group's feature values within healthy TRAIN
    firms (50 = typical healthy firm). Missed bankruptcies that look 'typical'
    may be hard to catch from these ratios alone."""
    out = {}
    for g in ("TP", "FN", "FP", "TN"):
        m = groups == g
        if not m.any():
            continue
        col = {}
        for f in features:
            ref = np.sort(X_ref[f].to_numpy())
            pct = np.searchsorted(ref, X_test.loc[m, f].to_numpy(), side="right") / len(ref) * 100
            col[f] = float(np.median(pct))
        out[f"{g} (n={int(m.sum())})"] = col
    return pd.DataFrame(out)
