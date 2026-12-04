"""Reproducibility gate: recompute a sample of cached CV results and compare.

Re-runs (from scratch, ignoring caches) the repeated 5x3 CV of three default
pipelines, the tuned XGBoost pipeline and the soft-voting ensemble, and checks
that every fold score and out-of-fold prediction equals the cached value.
Also re-hashes the raw data and the frozen configuration.

Usage:  python scripts/check_reproducibility.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # project root (this file lives in scripts/)
sys.path.insert(0, str(ROOT))  # so that config and src import when run as a script

from config import get_config  # noqa: E402
from src.models import FAMILIES  # noqa: E402
from src.split import freeze_hash_path, load_train  # noqa: E402
from src.tuning import repeated_cv  # noqa: E402
from src.utils import file_sha256, load_json  # noqa: E402


def compare(name: str, new, old) -> bool:
    """True if regenerated fold scores and out-of-fold predictions match the stored ones."""
    same_scores = np.array_equal(new.folds["pr_auc"].to_numpy(), old.folds["pr_auc"].to_numpy())
    diff = float(np.max(np.abs(new.oof - old.oof)))
    print(f"{name:<28} fold scores identical: {same_scores}   max |OOF diff| = {diff:.2e}")
    return same_scores and diff < 1e-9


def main() -> int:
    """Re-run selected cross-validations and compare them with the cached results."""
    cfg = get_config()
    X, y = load_train(cfg)  # training split only
    base = joblib.load(cfg.cache_dir / "baselines.joblib")  # results cached by the full run
    tuned = joblib.load(cfg.cache_dir / "tuned_cv.joblib")
    vote_old = joblib.load(cfg.cache_dir / "ensemble_cv.joblib")
    searches = joblib.load(cfg.cache_dir / "searches.joblib")
    ok = True
    for k in ("lr", "et", "lgbm"):
        fam = FAMILIES[k]
        ok &= compare(f"baseline {k}", repeated_cv(fam.pipeline(cfg.seed), X, y, cfg), base[k])
    ok &= compare("tuned xgb", repeated_cv(searches["xgb"]["best_estimator"], X, y, cfg), tuned["xgb"])
    from sklearn.ensemble import VotingClassifier

    vote = VotingClassifier(
        [
            ("lr", searches["lr"]["best_estimator"]),
            ("bag", searches["et"]["best_estimator"]),
            ("boost", searches["xgb"]["best_estimator"]),
        ],
        voting="soft",  # average the members' probabilities
    )
    ok &= compare("soft-voting ensemble", repeated_cv(vote, X, y, cfg), vote_old)
    numbers = load_json(cfg.numbers_path)
    raw_ok = file_sha256(cfg.raw_csv) == numbers["data.raw_sha256"]  # raw file unchanged since the run
    frozen = freeze_hash_path(cfg).read_text().split()[0]  # hash recorded at the freeze
    conf_ok = file_sha256(cfg.final_config_path) == frozen == numbers["final.config_sha256"]
    print(f"raw data hash unchanged: {raw_ok}; frozen config hash verified: {conf_ok}")
    ok &= raw_ok and conf_ok
    print("REPRODUCIBILITY:", "PASS" if ok else "FAIL")
    return 0 if ok else 1  # process exit code: 0 means pass


if __name__ == "__main__":
    sys.exit(main())
