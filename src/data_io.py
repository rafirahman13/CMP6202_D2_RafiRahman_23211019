"""Loading and integrity audit of the raw UCI file.

The audit here uses the FULL file but only checks schema and integrity
(shape, types, missing values, duplicates, constant columns, scale anomalies).
Anything that relates features to the target is analysed later on the TRAIN
split only, so that test-set information does not enter modelling choices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import Config

# Values above this are implausible for ratio-type features that are otherwise
# on a [0, 1] scale in the source data; they flag scale inconsistencies.
SCALE_ANOMALY_LIMIT = 1e6


def load_raw(cfg: Config) -> pd.DataFrame:
    """Read the raw CSV and strip the leading spaces present in its column names."""
    df = pd.read_csv(cfg.raw_csv)
    df.columns = [c.strip() for c in df.columns]
    return df


def count_header_whitespace(cfg: Config) -> int:
    """Number of raw column names carrying leading/trailing whitespace."""
    header = pd.read_csv(cfg.raw_csv, nrows=0).columns
    return int(sum(c != c.strip() for c in header))


def split_xy(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the feature matrix from the target column."""
    return df.drop(columns=[target]), df[target].astype(int)


def scale_anomalies(X: pd.DataFrame) -> pd.DataFrame:
    """Columns whose maximum exceeds ``SCALE_ANOMALY_LIMIT`` and how often.

    Most features are ratios rescaled to [0, 1]; a handful of rows hold raw
    values in the billions, which is a recording/scaling inconsistency rather
    than a genuine financial signal. We quantify it instead of silently deleting.
    """
    rows = []
    for col in X.columns:
        mx = X[col].max()
        if mx > SCALE_ANOMALY_LIMIT:
            rows.append(
                {
                    "feature": col,
                    "max": float(mx),
                    "median": float(X[col].median()),
                    "n_above_1": int((X[col] > 1).sum()),
                    "pct_above_1": float((X[col] > 1).mean() * 100),
                }
            )
    return pd.DataFrame(rows).sort_values("n_above_1", ascending=False).reset_index(drop=True)


def integrity_audit(df: pd.DataFrame, cfg: Config) -> dict:
    """Schema/integrity facts about the full file (no target-feature analysis)."""
    X, y = split_xy(df, cfg.target)
    nunique = X.nunique()
    anomalies = scale_anomalies(X)
    return {
        "n_rows": len(df),
        "n_columns": int(df.shape[1]),
        "n_features": int(X.shape[1]),
        "n_positive": int(y.sum()),
        "positive_rate_pct": float(y.mean() * 100),
        "n_missing": int(df.isna().sum().sum()),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "n_duplicate_feature_rows": int(X.duplicated().sum()),
        "constant_features": [c for c in X.columns if nunique[c] == 1],
        "binary_features": [c for c in X.columns if nunique[c] == 2],
        "n_non_numeric": int((~X.dtypes.apply(pd.api.types.is_numeric_dtype)).sum()),
        "n_header_whitespace": count_header_whitespace(cfg),
        "n_scale_anomaly_features": len(anomalies),
        "n_features_in_unit_interval": int(((X.min() >= 0) & (X.max() <= 1)).sum()),
        "n_negative_values": int((X < 0).sum().sum()),
    }


def data_dictionary(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Per-feature summary used for docs/DATA_DICTIONARY.md and Appendix A."""
    X, _ = split_xy(df, cfg.target)
    desc = pd.DataFrame(
        {
            "feature": X.columns,
            "dtype": [str(t) for t in X.dtypes],
            "n_unique": X.nunique().values,
            "min": X.min().values,
            "median": X.median().values,
            "max": X.max().values,
            "pct_zero": (X.eq(0).mean() * 100).values,
        }
    )
    desc.insert(0, "id", np.arange(1, len(desc) + 1))
    return desc
