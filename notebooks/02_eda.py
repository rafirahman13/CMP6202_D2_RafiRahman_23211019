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
# # 02 — Split first, then exploratory data analysis on the TRAINING set only
# The data are split **before** any exploration (stratified 70/30, seed 42). Every statistic in this notebook
# uses the training set only; the test set stays locked until the final configuration is frozen.
#
# **EDA questions (report Section 2.1):**
# * (a) How severe is the class imbalance and how does it distort common metrics?
# * (b) Which features separate bankrupt from healthy firms (effect sizes), and how collinear are they?
# * (c) How heavy-tailed are the features, and does outlier handling matter?
# * (d) Is there any sign of leakage, constant or redundant columns?

# %%
import _setup  # puts the project root on sys.path and moves there (see notebooks/_setup.py)

FAST = _setup.FAST  # True when CMP6202_FAST=1: use the quick smoke-run outputs (outputs_fast/)

from IPython.display import Image, display

from config import get_config
from run_all import Context, run_stages

cfg = get_config(fast=FAST)  # paths, seed and settings of this run (config.py)
ctx = run_stages(Context(cfg), "eda")  # runs (or loads from cache) every stage up to 'eda'
n = ctx.store.values  # every number recorded for the report (report_numbers.json)
X, y = ctx.train()  # training split only: the test file is not opened here
print(f"train: {len(X):,} firms, {int(y.sum())} bankrupt ({y.mean():.2%})")


def show(name: str) -> None:
    """Display a saved figure (PNG) from the figures folder."""
    display(Image(str(cfg.fig_dir / f"{name}.png"), width=760))


# %% [markdown]
# ## 2.2 The split
# Stratification keeps the 3.2% base rate in both parts; with only 220 positives an unstratified split could
# leave the test set with noticeably fewer bankruptcies and make test metrics even noisier.

# %%
display(Image(str(cfg.table_png_dir / "T2_split.png")))
show("F01_class_balance")

# %% [markdown]
# ## (a) Imbalance and the accuracy paradox
# A classifier that predicts "non-bankrupt" for every firm reaches about 96.8% accuracy while catching no
# bankruptcies. Accuracy is therefore unusable as a headline metric; PR-AUC, recall and cost are used instead.

# %%
show("F02_accuracy_paradox")  # accuracy of trivial classifiers versus the metrics used here
{k: v for k, v in n.items() if k.startswith(("eda.allneg_", "eda.random_"))}

# %% [markdown]
# ## (b) Which features separate the classes?
# Cliff's delta (a rank-based effect size) is used instead of Cohen's d because many features are extremely
# skewed. |δ| ≥ 0.474 is conventionally "large". Profitability (EPS, ROA, net income to assets) is lower and
# leverage (debt ratio, borrowing dependency) is higher for firms that later failed — consistent with classic
# ratio-based bankruptcy models.

# %%
show("F03_effect_sizes")  # effect size of each feature, bankrupt versus healthy firms
display(Image(str(cfg.table_png_dir / "T4_effect_sizes.png")))  # effect sizes with Holm-adjusted p-values
print("large effects:", n["eda.n_large_effect"], "| significant after Holm:", n["eda.n_sig_holm"])

# %% [markdown]
# ### Collinearity
# Many ratios are near-duplicates (three ROA variants, several per-share profit measures). This inflates the
# variance of linear models and splits importance across copies — motivating the correlation pruner and
# feature-selection study (RQ2).

# %%
show("F04_correlation_clusters")  # clusters of highly correlated ratios
print("pairs |r|>0.95:", n["eda.pairs_r95"], "| |r|>0.99:", n["eda.pairs_r99"])

# %% [markdown]
# ## (c) Skewness, outliers and mixed scales
# Median |skewness| falls sharply after 1–99% winsorisation, but the 22–24 mixed-scale features remain
# bimodal (some firms recorded on a raw scale up to 10^10). Tree ensembles are invariant to monotone scaling,
# which is one reason to expect them to outperform linear models here.

# %%
show("F05_skew_and_scale")  # skewness before and after winsorisation, plus the mixed-scale features
{k: v for k, v in n.items() if "skew" in k or "anomal" in k}

# %% [markdown]
# ## (d) Leakage checks and the leakage-safe pipeline
# No feature separates the classes perfectly (max |δ| < 1), there are no identifiers or dates, and no duplicate
# rows. The only constant column is dropped in-fold. The diagram shows how every fitted step is learned inside
# cross-validation folds, and how the test set is locked behind the frozen-configuration hash.

# %%
print("max |Cliff's delta|:", n["eda.max_abs_delta"])  # 1 = perfect separation (a leakage red flag)
show("F06_pipeline_leakage_control")  # diagram: every fitted step is learned inside CV folds
