"""Central, immutable configuration for the whole project.

Every tunable number (seed, split ratio, CV design, search budgets, cost ratios)
lives here so that no "magic numbers" are scattered through the code and so a
single change is reflected in every stage. ``get_config(fast=True)`` returns a
cheaper variant used by ``python run_all.py --fast`` for a quick smoke run. A smoke run has its
own frozen configuration and its own test-access log (``outputs_fast/``), so it also scores a test
file; see report Appendix C.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    """Immutable project settings. Frozen so stages cannot mutate shared state."""

    # --- reproducibility -------------------------------------------------
    seed: int = 42
    fast: bool = False
    n_jobs: int = -1  # -1 = use all available CPU cores

    # --- data ------------------------------------------------------------
    target: str = "Bankrupt?"
    test_size: float = 0.30  # hold-out share; a 70/30 split leaves 66 failed firms in the test set

    # --- cross-validation (on TRAIN only) --------------------------------
    cv_folds: int = 5
    cv_repeats: int = 3  # 5x3 repeated stratified k-fold for model comparison
    ablation_repeats: int = 2  # 5x2 repeated CV for each of the 60 ablation configurations
    inner_folds: int = 3  # inner loop of nested CV
    nested_outer_folds: int = 5

    # --- search budgets --------------------------------------------------
    search_iter: int = 20  # RandomizedSearchCV iterations per model family
    nested_iter: int = 10  # iterations inside each outer fold of nested CV
    max_finalists: int = 4  # at most 4 frozen candidates evaluated on test

    # --- preprocessing defaults ------------------------------------------
    corr_threshold: float = 0.95  # |r| above which one of a feature pair is dropped
    clip_quantiles: tuple[float, float] = (0.01, 0.99)  # winsorisation bounds
    k_features: int = 30  # default k for filter/embedded selectors
    k_sweep: tuple[int, ...] = (5, 10, 15, 20, 30, 45, 60, 93)

    # --- decision analysis -----------------------------------------------
    # cost of a missed bankruptcy (FN) relative to a false alarm (FP)
    cost_ratios: tuple[int, ...] = (1, 5, 10, 20)
    primary_cost_ratio: int = 10
    n_bootstrap: int = 2000
    learning_curve_fracs: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
    n_shuffle_runs: int = 5

    # --- paths -----------------------------------------------------------
    root: Path = PROJECT_ROOT
    raw_csv: Path = field(default=PROJECT_ROOT / "data" / "raw" / "data.csv")
    processed_dir: Path = field(default=PROJECT_ROOT / "data" / "processed")

    @property
    def out_dir(self) -> Path:
        """Fast runs write to a separate tree so they never overwrite full results."""
        return self.root / ("outputs_fast" if self.fast else "outputs")

    @property
    def fig_dir(self) -> Path:
        """Directory for figure PNGs."""
        return self.out_dir / "figures"

    @property
    def table_dir(self) -> Path:
        """Directory for table CSVs."""
        return self.out_dir / "tables"

    @property
    def table_png_dir(self) -> Path:
        """Directory for table images used in the report."""
        return self.out_dir / "tables_png"

    @property
    def model_dir(self) -> Path:
        """Directory for saved model files."""
        return self.out_dir / "models"

    @property
    def cache_dir(self) -> Path:
        """Directory for cached stage results."""
        return self.out_dir / "cache"

    @property
    def log_dir(self) -> Path:
        """Directory for run logs and the test-access log."""
        return self.out_dir / "logs"

    @property
    def numbers_path(self) -> Path:
        """JSON file holding every number substituted into the report."""
        return self.out_dir / "report_numbers.json"

    @property
    def final_config_path(self) -> Path:
        """Frozen final-configuration file whose SHA-256 unlocks the test set."""
        return self.out_dir / "final_config.json"

    def ensure_dirs(self) -> None:
        """Create every output directory (idempotent)."""
        for d in (
            self.processed_dir,
            self.fig_dir,
            self.table_dir,
            self.table_png_dir,
            self.model_dir,
            self.cache_dir,
            self.log_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def get_config(fast: bool = False) -> Config:
    """Return the full configuration or a cheaper smoke-test variant."""
    cfg = Config()
    if fast:
        cfg = replace(
            cfg,
            fast=True,
            cv_repeats=1,
            ablation_repeats=1,
            search_iter=4,
            nested_iter=3,
            nested_outer_folds=3,
            n_bootstrap=200,
            k_sweep=(10, 30, 93),
            learning_curve_fracs=(0.5, 1.0),
            n_shuffle_runs=2,
        )
    return cfg
