# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 04 — Hyperparameter tuning, nested CV, statistical comparison, calibration and the freeze
# * **Tuning:** `RandomizedSearchCV` (20 candidates × 5 folds, PR-AUC) per family. The search uses a *different*
#   fold seed from the evaluation CV, and the tuned pipelines are then re-evaluated with repeated 5×3 CV.
# * **Nested CV** (outer 5 folds, inner 3-fold search) for the finalist families estimates the performance of the
#   whole tuning procedure without optimism.
# * **Statistics:** corrected resampled t-test (Nadeau & Bengio) + Wilcoxon + effect size, Holm-adjusted.
# * **Calibration:** none vs Platt vs isotonic, chosen by a pre-registered rule.
# * **Thresholds** are chosen on out-of-fold (OOF) predictions for each cost ratio (1:1, 5:1, 10:1, 20:1).
# * **Freeze:** finalists are refitted on the full training set and `final_config.json` is written and hashed.
#   Only after this can the test set be opened.

# %%
import _setup  # puts the project root on sys.path and moves there (see notebooks/_setup.py)

FAST = _setup.FAST  # True when CMP6202_FAST=1: use the quick smoke-run outputs (outputs_fast/)
import pandas as pd
from IPython.display import Image, display

from config import get_config
from run_all import Context, run_stages

cfg = get_config(fast=FAST)  # paths, seed and settings of this run (config.py)


def show(name: str, width: int = 760) -> None:
    """Display a saved figure (PNG) from the figures folder."""
    display(Image(str(cfg.fig_dir / f"{name}.png"), width=width))


def table(name: str) -> None:
    """Display a saved table (PNG image) from the report-tables folder."""
    display(Image(str(cfg.table_png_dir / f"{name}.png")))


ctx = run_stages(Context(cfg), "finalise")  # runs (or loads from cache) every stage up to the freeze
n = ctx.store.values  # every number recorded for the report (report_numbers.json)

# %% [markdown]
# ## 1. Default vs tuned performance (mean ± 95% CI over 15 folds)

# %%
show("F07_model_comparison")  # default versus tuned PR-AUC with 95% intervals
summ = ctx.results["tuning_summary"][["label", "baseline_mean", "tuned_mean", "tuned_ci", "search_cv"]]
summ.sort_values("tuned_mean", ascending=False).round(3)  # best tuned model first

# %%
pd.read_csv(cfg.table_dir / "D3_best_params.csv")  # tuned hyperparameters per family

# %% [markdown]
# ## 2. Are the differences statistically meaningful?
# The corrected t-test inflates the variance by n_test/n_train because CV training sets overlap; p-values are
# Holm-adjusted for the number of comparisons.

# %%
pd.read_csv(cfg.table_dir / "E2_model_tests.csv")  # paired tests with Holm-adjusted p-values

# %% [markdown]
# ### Live check: the corrected resampled t-test on the paired fold scores
# Each model was scored on the same 15 folds, so the fold scores are paired (correction: see section 2).

# %%
from src.stats_tests import corrected_resampled_ttest

n_train = len(ctx.train()[1])  # training firms; each CV fold trains on 80% and validates on 20%
a = ctx.results["tuned"]["vote"].folds["pr_auc"].to_numpy()  # 15 fold PR-AUCs of the ensemble
b = ctx.results["tuned"]["lr"].folds["pr_auc"].to_numpy()  # the same 15 folds, logistic regression
t, p = corrected_resampled_ttest(a, b, int(n_train * 0.8), int(n_train * 0.2))
print(f"ensemble - logistic regression: mean diff {(a - b).mean():.3f}, t = {t:.2f}, p = {p:.3f}")

# %% [markdown]
# ## 3. Nested CV: optimism of the search

# %%
show("E1_nested_vs_search", 520)  # search-CV score against the nested-CV estimate
{k: v for k, v in n.items() if k.startswith("nested.")}  # nested-CV PR-AUC, SD and optimism

# %% [markdown]
# ## 4. Calibration and cost-based thresholds (OOF on train)

# %%
show("F13_calibration_oof")  # reliability of out-of-fold probabilities per calibration method
{k: v for k, v in n.items() if k.startswith("calib.")}  # Brier, PR-AUC and the chosen method

# %%
show("F14_cost_curves_oof")  # expected cost against threshold on out-of-fold predictions
pd.read_csv(cfg.table_dir / "J1_oof_cost_scenarios.csv").round(4)  # metrics at each cost ratio's threshold

# %% [markdown]
# ## 5. The frozen configuration
# The SHA-256 below is checked by `src.split.load_test` before the test file can be read.

# %%
import json

conf = json.loads(cfg.final_config_path.read_text())  # frozen configuration written by stage 'finalise'
print("primary:", conf["primary_model"], "| frozen:", conf["frozen_utc"])
print("sha256:", cfg.final_config_path.with_suffix(".sha256").read_text().split()[0])
{k: v["thresholds_by_cost_ratio"] for k, v in conf["finalists"].items()}  # frozen thresholds per finalist
