"""Metric, threshold and statistical-test helpers against hand-computed values."""

import numpy as np
import pytest

from src import evaluation as ev
from src.stats_tests import cliffs_delta, corrected_resampled_ttest, holm, mean_pairwise_jaccard


def test_expected_cost_hand_example():
    """A hand-worked cost: one miss (x10) plus one false alarm over five firms, per 1,000."""
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.2, 0.8, 0.1, 0.1])
    # threshold 0.5 -> TP=1, FN=1, FP=1 ; ratio 10 -> (10*1 + 1)/5*1000
    assert ev.expected_cost(y, s, 0.5, 10) == pytest.approx(2200.0)


def test_cost_curve_matches_bruteforce():
    """The vectorised cost curve equals the direct cost at sampled thresholds."""
    rng = np.random.default_rng(1)
    y = (rng.random(300) < 0.1).astype(int)
    s = rng.random(300) + y * 0.3
    thr, cost = ev.cost_curve(y, s, 5)
    for t, c in list(zip(thr, cost, strict=False))[::37]:
        assert c == pytest.approx(ev.expected_cost(y, s, t, 5))


def test_optimal_threshold_minimises_cost():
    """The chosen threshold attains the minimum cost over all candidate thresholds."""
    rng = np.random.default_rng(2)
    y = (rng.random(500) < 0.05).astype(int)
    s = rng.random(500) + y * 0.5
    t = ev.optimal_threshold(y, s, 10)
    best = min(ev.expected_cost(y, s, u, 10) for u in np.unique(s))
    assert ev.expected_cost(y, s, t, 10) == pytest.approx(best)


def test_threshold_metrics_counts():
    """Confusion counts, recall and precision at one threshold on four firms."""
    m = ev.threshold_metrics(np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.1, 0.2]), 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["recall"] == 0.5 and m["precision"] == 0.5


def test_stratified_bootstrap_keeps_class_counts():
    """Every bootstrap replicate keeps the original number of positives."""
    y = np.array([1] * 5 + [0] * 45)
    out = ev.stratified_bootstrap(y, {"a": y.astype(float)}, lambda a, b: a.sum(), 50, 0)
    assert np.all(out["a"] == 5)


def test_corrected_ttest_larger_p_than_naive():
    """The corrected resampled t-test is more conservative than the naive paired t-test."""
    rng = np.random.default_rng(3)
    a, b = rng.normal(0.42, 0.03, 15), rng.normal(0.40, 0.03, 15)
    _, p_corr = corrected_resampled_ttest(a, b, 3818, 955)  # training and validation sizes of one CV fold
    from scipy import stats

    assert p_corr > stats.ttest_rel(a, b).pvalue


def test_cliffs_delta_extremes():
    """Cliff's delta is 1 for fully separated samples and 0 for identical ones."""
    assert cliffs_delta(np.array([5, 6, 7]), np.array([1, 2, 3])) == pytest.approx(1.0)
    assert cliffs_delta(np.array([1, 2]), np.array([1, 2])) == pytest.approx(0.0)


def test_holm_and_jaccard():
    """Holm adjustment on a known example; identical feature sets have Jaccard 1."""
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert mean_pairwise_jaccard([{1, 2}, {1, 2}]) == 1.0
