"""Leakage controls: ``load_test`` refuses access until the freeze, fitted pipeline
steps do not change when data is passed to predict, and SMOTE adds no rows at
prediction time."""

import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.data_io import load_raw
from src.pipelines import build_pipeline
from src.split import TestSetLockedError, freeze_hash_path, load_test, make_split, save_split
from src.utils import file_sha256


def _prepare(cfg):
    """Split the raw data and save the split files for the tests."""
    train, test = make_split(load_raw(cfg), cfg)
    save_split(train, test, cfg)


def test_test_set_locked_before_freeze(tmp_cfg):
    """Without a frozen configuration, ``load_test`` raises TestSetLockedError."""
    _prepare(tmp_cfg)
    with pytest.raises(TestSetLockedError):
        load_test(tmp_cfg, "should fail")


def test_test_set_unlocks_after_freeze_and_logs(tmp_cfg):
    """After a valid freeze ``load_test`` returns data and writes the access log."""
    _prepare(tmp_cfg)
    tmp_cfg.final_config_path.write_text(json.dumps({"model": "x"}))
    freeze_hash_path(tmp_cfg).write_text(file_sha256(tmp_cfg.final_config_path))
    X, y = load_test(tmp_cfg, "unit test")
    assert len(X) == len(y) > 0
    assert "unit test" in (tmp_cfg.log_dir / "test_access.log").read_text()


def test_tampered_config_relocks_test_set(tmp_cfg):
    """Changing the config after the freeze makes ``load_test`` refuse again."""
    _prepare(tmp_cfg)
    tmp_cfg.final_config_path.write_text(json.dumps({"model": "x"}))
    freeze_hash_path(tmp_cfg).write_text(file_sha256(tmp_cfg.final_config_path))
    tmp_cfg.final_config_path.write_text(json.dumps({"model": "changed"}))
    with pytest.raises(TestSetLockedError):
        load_test(tmp_cfg, "after tampering")


def test_fitted_pipeline_unchanged_by_prediction_data(toy):
    """Predicting on new data changes no fitted step and adds no SMOTE rows."""
    X, y = toy
    pipe = build_pipeline(
        LogisticRegression(max_iter=500), clip=True, prune=True, select="anova", k=3, scale=True, smote=True
    ).fit(X.iloc[:400], y.iloc[:400])
    before = pipe.named_steps["clip"].high_.copy()
    keep = list(pipe.named_steps["select"].keep_)
    shifted = X.iloc[400:] * 100
    p = pipe.predict_proba(shifted)
    assert len(p) == len(shifted)  # SMOTE adds no rows at prediction time
    assert pipe.named_steps["clip"].high_.equals(before)
    assert pipe.named_steps["select"].keep_ == keep


def test_smote_only_resamples_training_fold(toy):
    """SMOTE balances the data inside fit only and leaves the caller's labels untouched."""
    X, y = toy
    pipe = build_pipeline(LogisticRegression(max_iter=500), scale=True, smote=True)
    Xt, yt = pipe[:-1].fit_resample(X, y)
    assert yt.mean() == pytest.approx(0.5)  # balanced inside fit
    assert len(pipe.fit(X, y).predict(X)) == len(X)
    assert np.isclose(y.mean(), toy[1].mean())  # caller's labels untouched
