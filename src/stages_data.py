"""Data stages: integrity audit, stratified split and train-only EDA."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import Config
from src import evaluation as ev
from src import plots
from src.context import (
    Context,
)
from src.data_io import data_dictionary, integrity_audit, load_raw, scale_anomalies
from src.split import make_split, save_split
from src.stats_tests import cliffs_delta, holm
from src.transformers import AnomalyCount, ClipOutliers, DropConstant
from src.utils import file_sha256


# =========================================================================== data
def stage_audit(ctx: Context) -> None:
    """Integrity audit of the full raw file + data dictionary + stage file 01."""
    cfg, s = ctx.cfg, ctx.store
    df = load_raw(cfg)  # full raw file: the audit checks integrity only, not the target
    audit = integrity_audit(df, cfg)
    s.set("data.raw_sha256", file_sha256(cfg.raw_csv))  # detects any later edit of the raw file
    for k, v in audit.items():
        s.set(f"data.{k}", v if not isinstance(v, list) else ", ".join(v), ndigits=3)
    dd = data_dictionary(df, cfg)
    dd.to_csv(cfg.table_dir / "A1_data_dictionary.csv", index=False)
    write_data_dictionary_md(dd, audit, cfg)
    df.to_csv(cfg.processed_dir / "01_clean_column_names.csv", index=False)  # stripped column names
    ctx.log.info(
        "audit: %s rows, %s positives, %s missing", audit["n_rows"], audit["n_positive"], audit["n_missing"]
    )
    checks = pd.DataFrame(
        [
            [
                "Rows × columns",
                f"{audit['n_rows']:,} × {audit['n_columns']}",
                "≥3,000 rows required by brief",
            ],
            ["Missing values", audit["n_missing"], "No imputation needed"],
            ["Duplicate rows", audit["n_duplicate_rows"], "No de-duplication needed"],
            ["Non-numeric columns", audit["n_non_numeric"], "No encoding needed"],
            ["Constant features", ", ".join(audit["constant_features"]), "Dropped in-fold (DropConstant)"],
            ["Binary features", ", ".join(audit["binary_features"]), "Kept (0/1 flag)"],
            ["Header names with spaces", audit["n_header_whitespace"], "Stripped on load"],
            ["Features with max > 1e6", audit["n_scale_anomaly_features"], "Mixed scales: winsorise / trees"],
            ["Features fully in [0, 1]", audit["n_features_in_unit_interval"], "Normalised ratios"],
            ["Negative values", audit["n_negative_values"], "None"],
        ],
        columns=["Check", "Result", "Action"],
    )
    ctx.table(checks, "T3_quality_checks", col_width_scale=0.9)  # CSV + PNG for notebook 01 and report


def write_data_dictionary_md(dd: pd.DataFrame, audit: dict, cfg: Config) -> None:
    """docs/DATA_DICTIONARY.md: one row per feature with type and range (Appendix A)."""
    lines = [
        "# Data dictionary — UCI Taiwanese Bankruptcy Prediction (id 572)",
        "",
        f"Source: UCI Machine Learning Repository, DOI 10.24432/C5004D, CC BY 4.0. "
        f"{audit['n_rows']:,} firms; target `Bankrupt?` (1 = bankrupt, {audit['n_positive']} firms, "
        f"{audit['positive_rate_pct']:.2f}%). Data collected from the Taiwan Economic Journal, 1999–2009.",
        "",
        "| # | Feature | Type | Unique | Min | Median | Max | % zero |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in dd.iterrows():
        lines.append(
            f"| {r['id']} | {r['feature']} | {r['dtype']} | {int(r['n_unique']):,} | {r['min']:.4g} | "
            f"{r['median']:.4g} | {r['max']:.4g} | {r['pct_zero']:.1f} |"
        )
    (cfg.root / "docs" / "DATA_DICTIONARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def stage_split(ctx: Context) -> None:
    """Stratified train/test split; later stages reach the test file only through the guarded ``load_test``."""
    cfg, s = ctx.cfg, ctx.store
    df = load_raw(cfg)  # split the full file before any exploration
    train, test = make_split(df, cfg)  # stratified split with the configured seed (src/split.py)
    save_split(train, test, cfg)
    for name, part in (("train", train), ("test", test)):
        s.set(f"split.n_{name}", len(part))
        s.set(f"split.pos_{name}", int(part[cfg.target].sum()))
        s.set(f"split.rate_{name}_pct", part[cfg.target].mean() * 100, 3)
    s.set("split.train_sha256", file_sha256(cfg.processed_dir / "02_train.csv"))  # split-file fingerprint
    s.set("split.test_sha256", file_sha256(cfg.processed_dir / "02_test.csv"))
    t2 = pd.DataFrame(
        {
            "Set": ["Train", "Test", "Total"],
            "Firms": [len(train), len(test), len(df)],
            "Bankrupt": [
                int(train[cfg.target].sum()),
                int(test[cfg.target].sum()),
                int(df[cfg.target].sum()),
            ],
        }
    )
    t2["Bankrupt %"] = (t2["Bankrupt"] / t2["Firms"] * 100).round(2)
    t2["Use"] = ["EDA, CV, tuning, thresholds", "Single final evaluation", "—"]
    for c in ("Firms", "Bankrupt"):
        t2[c] = t2[c].map("{:,}".format)
    ctx.table(t2, "T2_split")


# =========================================================================== EDA (train only)
def eda_effect_sizes(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Cliff's delta, Mann-Whitney and Holm-adjusted p-values per feature."""
    from scipy import stats

    rows = []
    for f in X.columns:
        if X[f].nunique() < 2:
            continue
        a, b = X.loc[y == 1, f], X.loc[y == 0, f]
        rows.append(
            {
                "feature": f,
                "cliffs_delta": cliffs_delta(a, b),
                "p_mannwhitney": stats.mannwhitneyu(a, b).pvalue,
                "median_bankrupt": a.median(),
                "median_healthy": b.median(),
                "pearson_r": np.corrcoef(X[f], y)[0, 1],
            }
        )
    eff = pd.DataFrame(rows)
    eff["p_holm"] = holm(eff["p_mannwhitney"].tolist())
    eff["abs_delta"] = eff["cliffs_delta"].abs()
    return eff.sort_values("abs_delta", ascending=False).reset_index(drop=True)


def eda_paradox(y: pd.Series, seed: int) -> pd.DataFrame:
    """All-negative and random classifiers: high accuracy, no useful detection."""
    X0 = np.zeros((len(y), 1))
    rows = {}
    for name, strat in (("All 'non-bankrupt'", "most_frequent"), ("Random (prior)", "stratified")):
        clf = DummyClassifier(strategy=strat, random_state=seed)
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        pred = cross_val_predict(clf, X0, y, cv=cv)
        prob = cross_val_predict(clf, X0, y, cv=cv, method="predict_proba")[:, 1]
        m = ev.threshold_metrics(y.to_numpy(), pred.astype(float), 0.5)
        rows[name] = {
            "Accuracy": m["accuracy"],
            "Recall": m["recall"],
            "Precision": m["precision"],
            "F2": m["f2"],
            "PR-AUC": average_precision_score(y, prob),
        }
    return pd.DataFrame(rows).T


def stage_eda(ctx: Context) -> None:
    """Training-set-only exploratory analysis: tables, figures and numbers."""
    cfg, s = ctx.cfg, ctx.store
    X, y = ctx.train()
    s.set("eda.base_rate", y.mean())
    plots.class_balance(
        y,
        pd.read_csv(cfg.processed_dir / "02_test.csv", usecols=[cfg.target])[cfg.target],
        ctx.fig("F01_class_balance"),
    )  # test LABEL counts only (sizes, no features)
    par = eda_paradox(y, cfg.seed)
    plots.accuracy_paradox(par, ctx.fig("F02_accuracy_paradox"))
    s.update({k: v for k, v in par.loc["All 'non-bankrupt'"].items()}, prefix="eda.allneg_")
    s.update({k: v for k, v in par.loc["Random (prior)"].items()}, prefix="eda.random_")
    eff = eda_effect_sizes(X, y)  # one row per non-constant feature, sorted by |Cliff's delta|
    eff.to_csv(cfg.table_dir / "B1_effect_sizes_all.csv", index=False)
    s.set("eda.n_large_effect", int((eff["abs_delta"] >= 0.474).sum()))  # |delta| >= 0.474 is large
    s.set("eda.n_delta_ge_05", int((eff["abs_delta"] >= 0.5).sum()))
    s.set("eda.n_features_nonconst", len(eff))
    s.set("eda.n_medium_effect", int(((eff["abs_delta"] >= 0.33) & (eff["abs_delta"] < 0.474)).sum()))
    s.set("eda.n_negligible_effect", int((eff["abs_delta"] < 0.147).sum()))
    s.set("eda.n_sig_holm", int((eff["p_holm"] < 0.05).sum()))
    s.set("eda.top_delta_feature", eff.loc[0, "feature"])
    s.set("eda.top_delta", eff.loc[0, "cliffs_delta"])
    top_r = eff.loc[eff["pearson_r"].abs().idxmax()]
    s.set("eda.top_abs_r_feature", top_r["feature"])
    s.set("eda.top_abs_r", abs(top_r["pearson_r"]))
    plots.effect_sizes(eff, X, y, ctx.fig("F03_effect_sizes"))
    t4 = eff.head(10)[["feature", "cliffs_delta", "median_bankrupt", "median_healthy", "p_holm"]].copy()
    t4.columns = ["Feature", "Cliff's δ", "Median (bankrupt)", "Median (healthy)", "p (Holm)"]
    for c in ("Cliff's δ", "Median (bankrupt)", "Median (healthy)"):
        t4[c] = t4[c].map(lambda v: f"{v:.3f}")
    t4["p (Holm)"] = t4["p (Holm)"].map(lambda v: f"{v:.1e}")
    ctx.table(t4, "T4_effect_sizes")
    Xn = DropConstant().fit_transform(X)  # drop the constant column before correlations and skewness
    corr = Xn.corr()
    iu = np.triu_indices(len(corr), 1)  # upper triangle: each feature pair counted once
    vals = corr.abs().to_numpy()[iu]
    s.set("eda.pairs_r95", int((vals > 0.95).sum()))
    s.set("eda.pairs_r99", int((vals > 0.99).sum()))
    hi = corr.abs().where(np.triu(np.ones(corr.shape, bool), 1)) > 0.95  # pairs with |r| > 0.95
    s.set("eda.features_in_r95_pair", int((hi.any(axis=0) | hi.any(axis=1)).sum()))
    plots.correlation_heatmap(
        corr.loc[eff["feature"][:30], eff["feature"][:30]],  # the 30 features with the largest effects
        ctx.fig("F04_correlation_clusters"),
        int((vals > 0.95).sum()),
    )
    eda_skew_and_flags(ctx, X, y, Xn)
    plots.pipeline_diagram(ctx.fig("F06_pipeline_leakage_control"))


def eda_skew_and_flags(ctx: Context, X: pd.DataFrame, y: pd.Series, Xn: pd.DataFrame) -> None:
    """Skewness before and after winsorising and mixed-scale feature flags."""
    cfg, s = ctx.cfg, ctx.store
    sk_before = Xn.skew()
    sk_after = ClipOutliers(*cfg.clip_quantiles).fit_transform(Xn).skew()  # skewness after winsorising
    s.set("eda.max_abs_skew", sk_before.abs().max(), 2)
    s.set("eda.median_abs_skew", sk_before.abs().median(), 2)
    s.set("eda.n_skew_gt1", int((sk_before.abs() > 1).sum()))
    s.set("eda.n_skew_gt1_after_clip", int((sk_after.abs() > 1).sum()))
    s.set("eda.median_abs_skew_after_clip", sk_after.abs().median(), 2)
    an = scale_anomalies(X)
    an["pct_above_1"] = an["feature"].map(lambda f: (X[f] > 1).mean() * 100)
    an = an.sort_values("pct_above_1", ascending=False).reset_index(drop=True)
    an.to_csv(cfg.table_dir / "A2_scale_anomalies_train.csv", index=False)
    s.set("eda.n_scale_anomaly_features", len(an))
    s.set("eda.firms_with_any_anomaly_pct", (X[an["feature"]] > 1).any(axis=1).mean() * 100, 2)
    cnt = AnomalyCount().fit_transform(Xn)["n_scale_anomalies"]  # per-firm count of scale anomalies
    s.set("eda.anomaly_count_delta", cliffs_delta(cnt[y == 1], cnt[y == 0]))  # bankrupt vs healthy effect
    plots.skew_and_scale(sk_before, sk_after, an, ctx.fig("F05_skew_and_scale"))
    flag = X["Liability-Assets Flag"]  # binary (0/1) flag feature of the source data
    s.set("eda.liab_flag_n", int(flag.sum()))
    s.set("eda.liab_flag_bankrupt_rate_pct", y[flag == 1].mean() * 100, 2)
    s.set("eda.max_abs_delta", float(eda_effect_sizes(X, y)["abs_delta"].max()))  # 1 = perfect separation
