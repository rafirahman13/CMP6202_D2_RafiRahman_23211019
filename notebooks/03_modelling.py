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
# # 03 — Modelling: baselines, feature-selection study and ablation grid (RQ1, RQ2)
# Ten model families are compared with sensible default preprocessing using **repeated stratified 5×3 CV on the
# training set**. The same fold seeds are used for every model, so fold scores are *paired* — a requirement of
# the corrected resampled t-test used later.
#
# Then two systematic experiments answer RQ2:
# * a **feature-selection study** (all features, correlation pruning, ANOVA, mutual information, L1, tree
#   importance, permutation importance, PCA; k swept from 5 to 93) for a linear model and a tree ensemble;
# * a full-factorial **ablation grid** of 60 configurations
#   (3 models × 5 selection settings × 2 imbalance strategies × 2 outlier settings).
#
# Every selector, scaler, winsoriser and SMOTE step is *inside* the pipeline (re-fitted per training fold).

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


ctx = run_stages(Context(cfg), "ablation")  # runs (or loads from cache) every stage up to 'ablation'
n = ctx.store.values  # every number recorded for the report (report_numbers.json)

# %% [markdown]
# ## 1. Baseline comparison (default settings)
# PR-AUC is the primary metric (no-skill value = base rate ≈ 0.032). Fit time per fold is shown as evidence of
# computational efficiency.

# %%
pd.read_csv(cfg.table_dir / "D1_baseline_cv.csv")  # repeated 5x3 CV scores of the default model families

# %% [markdown]
# ### Live example: build the leakage-safe pipeline and run one cross-validation
# The default logistic-regression pipeline is built from `src/models.py`; every step shown is re-fitted
# inside each training fold by `repeated_cv` (here one repeat of stratified 5-fold CV, run live).

# %%
from src.models import FAMILIES  # registry of model families (each builds its pipeline)
from src.pipelines import describe_pipeline
from src.tuning import repeated_cv

X, y = ctx.train()  # training split only
pipe = FAMILIES["lr"].pipeline(cfg.seed)  # unfitted logistic-regression pipeline with default settings
print(describe_pipeline(pipe))  # the active steps in order
live = repeated_cv(pipe, X, y, cfg, repeats=1)  # one repeat of stratified 5-fold CV, run now
live.folds[["fold", "pr_auc", "roc_auc", "fit_seconds"]].round(3)  # score and fit time of each fold

# %% [markdown]
# ## 2. Feature-selection study
# Left: logistic regression; right: extra trees. Dashed line = all features.

# %%
show("F10_selection_k_sweep")  # PR-AUC against the number of selected features k
study = pd.read_csv(cfg.table_dir / "G1_selection_study.csv")  # one row per model, selection method and k
study.sort_values("pr_auc_mean", ascending=False).groupby("model").head(5)  # five best settings per model

# %% [markdown]
# ### Selection stability
# A useful selector should choose similar features on different folds. Mean pairwise Jaccard similarity
# (1 = identical sets) and the per-feature selection frequency are shown.

# %%
show("F11_selection_stability")  # how similar the selected feature sets are across folds
table("G3_stability_summary")  # mean pairwise Jaccard similarity per selection method

# %% [markdown]
# ## 3. Ablation grid (60 configurations, 5×2 CV each)

# %%
show("F12_ablation_heatmap")  # PR-AUC of the 60 ablation configurations
abl = pd.read_csv(cfg.table_dir / "F1_ablation_grid.csv")  # one row per configuration
print("configurations:", len(abl))
abl.sort_values("pr_auc_mean", ascending=False).head(10)  # the ten best configurations by mean PR-AUC

# %% [markdown]
# ### Main effects: how much does each choice matter, per model?

# %%
me = pd.read_csv(cfg.table_dir / "F2_ablation_main_effects.csv")  # mean PR-AUC per factor level and model
me.pivot_table(index=["factor", "level"], columns="model", values="pr_auc_mean").round(3)
