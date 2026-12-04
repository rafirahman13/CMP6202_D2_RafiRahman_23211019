"""Stratified train/test split and a code guard that restricts access to the test set.

The split is made once, before any analysis. In the standard pipeline,
``load_test`` refuses to return the test set until ``final_config.json`` exists
and its SHA-256 matches the hash recorded at freeze time. This is a code guard,
not a physical barrier: the CSV file itself can still be opened directly.
Every access through ``load_test`` is appended to ``logs/test_access.log``.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
from sklearn.model_selection import train_test_split

from config import Config
from src.utils import file_sha256

TRAIN_FILE = "02_train.csv"
TEST_FILE = "02_test.csv"


class TestSetLockedError(RuntimeError):
    """Raised when ``load_test`` is called before the configuration is frozen, or after it has changed."""

    __test__ = False  # not a pytest test class despite the name


def make_split(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """70/30 split stratified on the target so both parts keep the 3.2% base rate."""
    train, test = train_test_split(
        df, test_size=cfg.test_size, stratify=df[cfg.target], random_state=cfg.seed
    )
    return train.sort_index(), test.sort_index()


def save_split(train: pd.DataFrame, test: pd.DataFrame, cfg: Config) -> None:
    """Persist stage files; the original row index is kept as ``row_id`` for traceability."""
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(cfg.processed_dir / TRAIN_FILE, index_label="row_id")
    test.to_csv(cfg.processed_dir / TEST_FILE, index_label="row_id")


def load_train(cfg: Config) -> tuple[pd.DataFrame, pd.Series]:
    """Training features and target (the only data used before the freeze)."""
    df = pd.read_csv(cfg.processed_dir / TRAIN_FILE, index_col="row_id")
    return df.drop(columns=[cfg.target]), df[cfg.target].astype(int)


def freeze_hash_path(cfg: Config):
    """File that stores the SHA-256 of the frozen configuration."""
    return cfg.final_config_path.with_suffix(".sha256")


def load_test(cfg: Config, purpose: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return the test set only after the configuration has been frozen and hashed.

    ``purpose`` is written to the test-access log with a UTC timestamp and the config hash.
    """
    fc, hp = cfg.final_config_path, freeze_hash_path(cfg)
    if not fc.exists() or not hp.exists():
        raise TestSetLockedError("Test set is locked: freeze final_config.json first.")
    recorded = hp.read_text(encoding="utf-8").split()[0]
    if file_sha256(fc) != recorded:
        raise TestSetLockedError("final_config.json changed after the freeze.")
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with open(cfg.log_dir / "test_access.log", "a", encoding="utf-8") as fh:
        fh.write(f"{stamp}\tconfig_sha256={recorded}\tpurpose={purpose}\n")
    df = pd.read_csv(cfg.processed_dir / TEST_FILE, index_col="row_id")
    return df.drop(columns=[cfg.target]), df[cfg.target].astype(int)
