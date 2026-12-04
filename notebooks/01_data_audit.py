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
# # 01 — Data audit (integrity checks on the raw UCI file)
# **Project:** early warning of corporate bankruptcy for a lender's credit-risk team (CMP6202 D2, Rafi Rahman).
#
# This notebook checks the *integrity* of the raw file before anything else: shape, data types, missing
# values, duplicates, constant columns and scale anomalies. It deliberately does **not** relate features to the
# target — that happens on the training split only (notebook 02) so the test set cannot influence any decision.
#
# All logic lives in `src/` (imported below); notebooks only call functions, so the same code is unit-tested
# (`tests/`) and reused by `run_all.py`.

# %%
import _setup  # puts the project root on sys.path and moves there (see notebooks/_setup.py)

FAST = _setup.FAST  # True when CMP6202_FAST=1: use the quick smoke-run outputs (outputs_fast/)

import pandas as pd
from IPython.display import Image, display

from config import get_config
from src.data_io import data_dictionary, integrity_audit, load_raw, scale_anomalies, split_xy

cfg = get_config(fast=FAST)  # paths, seed and settings of this run (config.py)
pd.set_option("display.max_columns", 20)  # show up to 20 columns when a data frame is printed

# %% [markdown]
# ## 1. Load the raw file
# The raw CSV is stored read-only in `data/raw/` and hashed (SHA-256) so any accidental edit is detectable.
# Column names in the source file start with a space; `load_raw` strips them.

# %%
from src.utils import file_sha256

df = load_raw(cfg)  # raw UCI table; the leading spaces in its column names are stripped
print("SHA-256:", file_sha256(cfg.raw_csv))  # fingerprint of the raw file (any edit would change it)
print("shape:", df.shape)  # (6819, 96): 6,819 firms, 95 ratios plus the target column
df.head(3)  # first three rows

# %% [markdown]
# ## 2. Integrity audit
# Expected from the UCI page: 6,819 instances, 95 features, no missing values. The audit confirms this and adds
# checks the page does not report (duplicates, constant columns, scale anomalies).

# %%
audit = integrity_audit(df, cfg)  # shape, missing values, duplicates, constant columns, scale anomalies
pd.Series({k: (", ".join(v) if isinstance(v, list) else v) for k, v in audit.items()}).to_frame("value")

# %% [markdown]
# **Reading the audit.**
# * The target is severely imbalanced: 220 bankrupt firms (3.23%). This drives every later choice of metric,
#   resampling and validation design.
# * `Net Income Flag` is constant (no information) and is dropped *inside* each pipeline fold.
# * 24 features have maxima around 10^9–10^10 although most features are ratios in [0, 1]. This is a scaling
#   inconsistency in the source data, not genuine financial magnitude — it is quantified below and handled by
#   winsorisation (linear models) or by scale-invariant tree models, rather than silently deleting firms.

# %%
X, y = split_xy(df, cfg.target)  # feature matrix and 0/1 bankruptcy target
anomalies = scale_anomalies(X)  # features whose maximum exceeds 1e6 although most ratios lie in [0, 1]
anomalies.head(12)  # the 12 worst affected features (most values above 1)

# %% [markdown]
# ## 3. Data dictionary (Appendix A of the report)

# %%
dd = data_dictionary(df, cfg)  # per-feature type, unique values, min/median/max and share of zeros
dd.head(15)  # first 15 of the 95 features

# %%
display(Image(str(cfg.table_png_dir / "T3_quality_checks.png")))  # table written by stage 'audit'
