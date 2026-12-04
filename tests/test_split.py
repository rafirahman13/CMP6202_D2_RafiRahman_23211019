"""The split must be stratified, disjoint, complete and reproducible."""

import pandas as pd

from src.data_io import load_raw
from src.split import make_split


def test_split_sizes_and_stratification(tmp_cfg):
    """The split is complete, near 70/30 and keeps the class rate in both parts."""
    df = load_raw(tmp_cfg)
    train, test = make_split(df, tmp_cfg)
    assert len(train) + len(test) == len(df)
    assert abs(len(test) / len(df) - tmp_cfg.test_size) < 0.01
    rate = df[tmp_cfg.target].mean()
    assert abs(train[tmp_cfg.target].mean() - rate) < 0.01
    assert abs(test[tmp_cfg.target].mean() - rate) < 0.01


def test_split_is_disjoint_and_deterministic(tmp_cfg):
    """Train and test share no rows, and repeating the split gives the same frames."""
    df = load_raw(tmp_cfg)
    tr1, te1 = make_split(df, tmp_cfg)
    tr2, te2 = make_split(df, tmp_cfg)
    assert set(tr1.index).isdisjoint(te1.index)
    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(te1, te2)


def test_real_split_matches_specification():
    """Regression test on the real data: 4,773/154 train and 2,046/66 test."""
    from config import get_config

    cfg = get_config()
    df = load_raw(cfg)
    train, test = make_split(df, cfg)
    assert (len(train), int(train[cfg.target].sum())) == (4773, 154)  # 154 of the 4,773 are bankrupt
    assert (len(test), int(test[cfg.target].sum())) == (2046, 66)  # 66 of the 2,046 are bankrupt
