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
# # 06 — Explainability, error analysis, diagnostics and improvement prototypes
# * **SHAP** (TreeExplainer) and **permutation importance** on the test set explain *what* the frozen model uses.
# * **Partial dependence** shows *how* the top features change the predicted risk.
# * **Error analysis** profiles missed bankruptcies (false negatives) against healthy firms.
# * **Diagnostics on train:** learning curve (would more data help?) and a shuffled-label leakage control.
# * **Improvement prototypes** are evaluated on train CV only and are *not* validated on the test set.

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


ctx = run_stages(Context(cfg), "card")  # runs (or loads from cache) all stages, up to the model card
n = ctx.store.values  # every number recorded for the report (report_numbers.json)

# %% [markdown]
# ## 1. Global explanation

# %%
show("F15_shap_summary")  # SHAP summary of the XGBoost member
table("T11_top_features")  # top-10 features by permutation importance, with their SHAP rank
show("H2_permutation_importance", 620)  # drop in test PR-AUC when a feature is shuffled

# %% [markdown]
# ### Live: how often do the two importance methods agree?
# Permutation importance (whole deployed model) and mean |SHAP| (XGBoost member) are compared by rank.

# %%
perm = pd.read_csv(cfg.table_dir / "H2_permutation_importance_test.csv")  # whole deployed model
shap_imp = pd.read_csv(cfg.table_dir / "H1_mean_abs_shap.csv")  # XGBoost member only
top_p, top_s = set(perm["feature"][:10]), set(shap_imp["feature"][:10])  # 10 top-ranked features of each
print("shared top-10 features:", len(top_p & top_s))
sorted(top_p & top_s)  # names of the shared features

# %% [markdown]
# ## 2. Partial dependence of the three most important features (by permutation importance)

# %%
show("H3_partial_dependence")  # partial dependence of the three top features

# %% [markdown]
# ## 3. Error analysis at the 10:1 operating point
# Cells show the median percentile of each group's values within *healthy training firms* (50 = typical healthy
# firm). Missed bankruptcies (FN) that sit near 50 look healthy on these ratios and are intrinsically hard to
# detect from annual financial statements alone.

# %%
show("F16_error_profile")  # missed versus detected firms, compared with healthy training firms
pd.read_csv(cfg.table_dir / "I2_false_negatives.csv").head(10)  # first ten missed bankruptcies

# %% [markdown]
# ### Local explanations: the most confidently detected bankruptcy vs the most confidently missed one

# %%
show("H4_shap_waterfall_tp", 620)  # most confidently detected bankruptcy
show("H5_shap_waterfall_fn", 620)  # most confidently missed bankruptcy

# %% [markdown]
# ## 4. Diagnostics (train only)

# %%
show("F17_learning_curve", 520)  # does more training data help?
show("F18_shuffled_label_control", 520)  # PR-AUC with shuffled labels, against the real score
{k: v for k, v in n.items() if k.startswith("diag.")}  # learning-curve and shuffled-label numbers

# %% [markdown]
# ## 5. Improvement prototypes (train CV only — not validated on the test set)

# %%
table("T13_improvements")  # improvement prototypes (train CV only)

# %% [markdown]
# ## 6. Model card (Appendix L)

# %%
from IPython.display import Markdown

Markdown((cfg.root / "docs" / "MODEL_CARD.md").read_text())  # render the generated model card
