"""Custom transformers learn only from the data passed to fit()."""

import numpy as np
import pandas as pd

from src.transformers import AnomalyCount, ClipOutliers, CorrelationPruner, DropConstant, SelectK


def test_drop_constant(toy):
    """A constant column is dropped and nothing else."""
    X, _ = toy
    out = DropConstant().fit_transform(X)
    assert "const" not in out.columns and out.shape[1] == X.shape[1] - 1


def test_clip_uses_fit_quantiles_only(toy):
    """Clipping caps new values at the quantiles learned in fit, not at new-data quantiles."""
    X, _ = toy
    clip = ClipOutliers(0.05, 0.95).fit(X.iloc[:300])
    extreme = X.iloc[300:].copy()
    extreme["f0"] = 1e9
    out = clip.transform(extreme)
    assert out["f0"].max() == clip.high_["f0"]  # capped at the TRAIN quantile


def test_correlation_pruner_drops_duplicate(toy):
    """A near-duplicate column is dropped and its original kept."""
    X, _ = toy
    pr = CorrelationPruner(0.95).fit(X.drop(columns="const"))
    assert "copy_f1" in pr.dropped_ and "f1" in pr.keep_


def test_selectk_finds_signal_and_is_deterministic(toy):
    """Every selector keeps the informative column, and repeated fits agree."""
    X, y = toy
    Xn = X.drop(columns="const")
    for method in ("anova", "mi", "l1", "tree"):
        a = SelectK(method, 2, 0).fit(Xn, y)
        b = SelectK(method, 2, 0).fit(Xn, y)
        assert "signal" in a.keep_, method
        assert a.keep_ == b.keep_
        assert a.transform(Xn).shape[1] == 2


def test_selectk_large_k_keeps_all(toy):
    """Asking for more features than exist keeps every column."""
    X, y = toy
    sel = SelectK("anova", 999).fit(X, y)
    assert sel.transform(X).shape == X.shape


def test_anomaly_count():
    """The anomaly count equals the number of mixed-scale columns above 1 per row."""
    X = pd.DataFrame({"a": [0.1, 5e9, 0.2], "b": [0.3, 0.4, 0.5]})
    out = AnomalyCount().fit_transform(X)
    assert np.array_equal(out["n_scale_anomalies"].to_numpy(), [0, 1, 0])
