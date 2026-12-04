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
# # 05 — Single evaluation on the held-out test set
# This is the **only** place where the test set is scored. The finalists, their thresholds and calibration
# were frozen in notebook 04; `load_test` verifies the configuration hash and logs the access. Predictions are
# saved to `outputs/tables/test_predictions.csv`, and every later analysis reuses them.
#
# Uncertainty: 2,000 stratified bootstrap resamples of the test set give 95% CIs, paired across models.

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


ctx = run_stages(Context(cfg), "test")  # runs (or loads from cache) every stage up to 'test'
n = ctx.store.values  # every number recorded for the report (report_numbers.json)
print((cfg.log_dir / "test_access.log").read_text())  # audit trail: one line per opening of the test file

# %% [markdown]
# ## 1. Ranking quality and calibration of the finalists

# %%
table("T9_test_metrics")  # test metrics with bootstrap confidence intervals
show("F08_pr_curves_test", 480)  # precision-recall curves on the test set
show("F09_roc_curves_test", 480)  # ROC curves on the test set

# %% [markdown]
# ### Is the primary model better than the other finalists on the test set?
# Paired bootstrap differences in PR-AUC (primary minus other); an interval containing 0 means the test set
# cannot separate the models.

# %%
{k: v for k, v in n.items() if k.startswith("test.diff_")}  # paired bootstrap PR-AUC differences

# %% [markdown]
# ### Live recomputation from the saved test predictions
# The test set is not scored again: metrics are recomputed from `test_predictions.csv` and the frozen
# thresholds in `final_config.json`.

# %%
import json

from sklearn.metrics import average_precision_score

from src import evaluation as ev

preds = pd.read_csv(cfg.table_dir / "test_predictions.csv")  # saved test probabilities (no re-scoring)
conf = json.loads(cfg.final_config_path.read_text())  # frozen thresholds per finalist and cost ratio
print({k: round(average_precision_score(preds["y"], preds[k]), 3) for k in conf["finalists"]})
thr = conf["finalists"]["vote"]["thresholds_by_cost_ratio"]["10"]  # 10:1 threshold, chosen on train OOF
m = ev.threshold_metrics(preds["y"].to_numpy(), preds["vote"].to_numpy(), thr)  # metrics at thr
{k: round(v, 3) for k, v in m.items()}

# %% [markdown]
# ## 2. Decisions under different cost ratios
# Thresholds were chosen on train OOF predictions; here they are applied unchanged to the test set.
# "All-negative cost" is the cost of flagging nobody.

# %%
table("T10_cost_scenarios")  # expected cost for each cost ratio
pd.read_csv(cfg.table_dir / "E4_cv_vs_test.csv").round(3)  # CV estimate against test result per model

# %%
show("J2_calibration_test", 640)  # reliability diagram on the test set
