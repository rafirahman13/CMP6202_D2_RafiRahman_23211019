"""Statistical comparison of models and of class distributions.

Fold scores from repeated k-fold CV are not independent (training sets
overlap), so a plain paired t-test is over-confident. We use the corrected
resampled t-test of Nadeau and Bengio (2003), which adds n_test/n_train to the
1/k term of the variance, alongside the non-parametric Wilcoxon signed-rank test, and we
report effect sizes so that statistical and practical significance can be
separated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def corrected_resampled_ttest(a: np.ndarray, b: np.ndarray, n_train: int, n_test: int) -> tuple[float, float]:
    """Nadeau-Bengio corrected paired t-test on per-fold scores. Returns (t, p)."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1.0 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value for paired scores."""
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)


def cohens_dz(a: np.ndarray, b: np.ndarray) -> float:
    """Standardised mean of paired differences."""
    d = np.asarray(a) - np.asarray(b)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else 0.0


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """P(X>Y) - P(X<Y): a rank-based effect size robust to the heavy tails and
    scale anomalies in this data (unlike Cohen's d). Computed via Mann-Whitney U."""
    x, y = np.asarray(x), np.asarray(y)
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(2 * u / (len(x) * len(y)) - 1)


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def pairwise_model_tests(
    fold_scores: pd.DataFrame, reference: str, n_train: int, n_test: int
) -> pd.DataFrame:
    """Compare every model (column) with ``reference`` on paired fold scores."""
    rows = []
    for col in fold_scores.columns:
        if col == reference:
            continue
        a, b = fold_scores[reference].to_numpy(), fold_scores[col].to_numpy()
        t, p = corrected_resampled_ttest(a, b, n_train, n_test)
        rows.append(
            {
                "comparison": f"{reference} vs {col}",
                "mean_diff": float((a - b).mean()),
                "t_corrected": t,
                "p_corrected": p,
                "p_wilcoxon": wilcoxon_p(a, b),
                "cohens_dz": cohens_dz(a, b),
            }
        )
    out = pd.DataFrame(rows)
    if len(out):
        out["p_corrected_holm"] = holm(out["p_corrected"].tolist())
    return out


def jaccard(a: set, b: set) -> float:
    """Jaccard similarity of two feature sets."""
    return len(a & b) / len(a | b) if a | b else 1.0


def mean_pairwise_jaccard(sets: list[set]) -> float:
    """Selection stability: average overlap of feature sets chosen in different folds."""
    vals = [jaccard(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    return float(np.mean(vals)) if vals else 1.0
