"""Supplementary figures and tables for the main text and appendices (no model fitting, no test-file reads)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src import plots_extra as px
from src.context import Context
from src.data_io import load_raw, scale_anomalies, split_xy
from src.stages_story import story_outputs
from src.transformers import DropConstant

MODEL_LABELS = {
    "lr": "Logistic regression",
    "knn": "k-nearest neighbours",
    "svm": "SVM (RBF)",
    "rf": "Random forest",
    "et": "Extra trees",
    "hgb": "Hist. gradient boosting",
    "xgb": "XGBoost",
    "lgbm": "LightGBM",
    "mlp": "Neural network (MLP)",
}


def _g4_with_raw_p(table_dir, store) -> pd.DataFrame:
    """Selection-test table whose p-values are the unrounded ones (avoids rounding 0.2248 -> 0.225 -> 0.23)."""
    g4 = pd.read_csv(table_dir / "G4_selection_tests.csv")
    keys = ["lr_all", "lr_anova", "lr_mi", "lr_pruned", "et_all", "et_anova", "et_pruned"]
    g4["p (corrected)"] = ["—" if k.endswith("_all") else store.get(f"seltest.{k}.p") for k in keys]
    return g4


def feasibility_table(ctx: Context, X: pd.DataFrame, t10: pd.DataFrame) -> None:
    """Appendix L: measured scoring speed and size of the frozen model plus the study's cost evidence."""
    import time

    cfg, s = ctx.cfg, ctx.store
    final = json.loads((cfg.out_dir / "final_config.json").read_text())
    model_file = cfg.model_dir / final["finalists"]["vote"]["file"]
    model = joblib.load(model_file)
    sample = X.iloc[:1000]
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        model.predict_proba(sample)
        times.append(time.perf_counter() - t0)
    s.set("feas.score_seconds_1000", float(np.median(times)), 2)
    s.set("feas.model_mb", model_file.stat().st_size / 1e6, 1)
    c10 = t10.iloc[2]
    rows = [
        (
            "Data",
            f"{s.get('data.n_features')} annual financial ratios per firm; no identifiers, dates or text",
            "Feasible if the lender can produce the same ratios; definitions must be confirmed",
        ),
        (
            "Scoring speed",
            f"{s.get('feas.score_seconds_1000'):.2f} s for 1,000 firms on a 2-core cloud machine; model file {s.get('feas.model_mb'):.1f} MB",
            "Feasible for quarterly batches or on-demand checks without special hardware",
        ),
        (
            "Retraining effort",
            "Full pipeline about 55 minutes on 2 cores, resumable by stage (README)",
            "Feasible quarterly or when monitoring triggers; threshold changes need no retraining",
        ),
        (
            "Analyst workload",
            f"{s.get('test.r10.alerts'):.0f} alerts per 1,000 firms at 10:1; {s.get('test.r10.precision') * 100:.0f}% of alerts are failures",
            "Feasible if the team can review about 7% of the portfolio; capacity planner shows the trade-off",
        ),
        (
            "Economic value",
            f"Expected cost {c10['Cost /1,000 [95% CI]'].split(' ')[0]} against {c10['Cost if flag none']} per 1,000 if nobody is flagged ({s.get('test.r10.saving_pct'):.0f}% lower)",
            f"Saving grows with the cost ratio ({1 - float(t10.iloc[0]['Cost /1,000 [95% CI]'].split(' ')[0]) / float(t10.iloc[0]['Cost if flag none']):.0%} at 1:1); the lender must agree the ratio",
        ),
        (
            "Explainability and governance",
            "SHAP and permutation importance, model card, frozen configuration hash, decision log",
            "Supports human review; fairness cannot be measured without protected attributes",
        ),
        (
            "Main risks",
            f"Random (not out-of-time) split; {s.get('test.n_pos')} test failures; Taiwanese firms 1999–2009",
            "A pilot with out-of-time validation is required before reliance",
        ),
    ]
    ctx.table(
        pd.DataFrame(rows, columns=["Dimension", "Evidence from this study", "Assessment"]), "N1_feasibility"
    )


def _extras_env(ctx: Context) -> SimpleNamespace:
    """Shared inputs of the parts below (read once)."""
    """Supplementary figures and tables built only from saved results."""
    cfg, s = ctx.cfg, ctx.store
    t = cfg.table_dir
    fig = ctx.fig
    X, y = ctx.train()
    final = json.loads((cfg.out_dir / "final_config.json").read_text())
    # ---- main-text figures
    eff = pd.read_csv(t / "B1_effect_sizes_all.csv")
    Xn = DropConstant().fit_transform(X)
    d1 = pd.read_csv(t / "D1_baseline_cv.csv")
    pred = pd.read_csv(t / "test_predictions.csv")
    thr = {
        f"{r}:1": v
        for r, v in sorted(
            final["finalists"]["vote"]["thresholds_by_cost_ratio"].items(), key=lambda kv: int(kv[0])
        )
    }
    return SimpleNamespace(
        cfg=cfg, s=s, t=t, fig=fig, X=X, y=y, final=final, eff=eff, Xn=Xn, d1=d1, pred=pred, thr=thr
    )


def _extras_part_01(ctx: Context, e: SimpleNamespace) -> None:
    """Two text tables (main report, sections 1.1 and 2.1)."""
    ctx.table(
        pd.DataFrame(
            [
                [
                    "Which firms to review first",
                    "Risk ranking from the predicted probability",
                    "PR-AUC with 95% intervals (Section 4)",
                ],
                [
                    "How many alerts to investigate",
                    "Threshold set by the lender's cost ratio r",
                    "Expected cost per 1,000 firms (Section 4)",
                ],
                [
                    "Whether to trust the probabilities",
                    "Calibrated probability for each firm",
                    "Brier score and reliability diagrams (Appendix J)",
                ],
            ],
            columns=["Decision", "Output used", "Evidence reported"],
        ),
        "T14_decisions",
    )
    ctx.table(
        pd.DataFrame(
            [
                [
                    "(a) Imbalance and metric distortion",
                    "Class counts; trivial classifiers",
                    "Sections 1.3 and 2.3; Appendix B",
                ],
                [
                    "(b) Separating and collinear features",
                    "Cliff's δ with Holm-adjusted tests; clustered |r|",
                    "Section 2.3; Appendix B",
                ],
                [
                    "(c) Heavy tails and outlier handling",
                    "Skewness before and after winsorising; scale audit",
                    "Section 2.3; Appendices A and F",
                ],
                [
                    "(d) Leakage and redundant columns",
                    "Integrity audit; separation and |r| checks",
                    "Section 2.3; Appendices A and C",
                ],
            ],
            columns=["Question", "Method", "Where answered"],
        ),
        "T15_eda_questions",
    )


def _extras_part_02(ctx: Context, e: SimpleNamespace) -> None:
    """Builds F19_leakage_redundancy, F20_roc_vs_pr, F21_alert_composition, F22_cost_summary."""
    t, fig, y, eff, Xn, d1, pred, thr = e.t, e.fig, e.y, e.eff, e.Xn, e.d1, e.pred, e.thr
    corr = Xn.corr().abs().to_numpy()
    iu = np.triu_indices(len(corr), 1)
    px.leakage_redundancy(eff, corr[iu], fig("F19_leakage_redundancy"))
    px.roc_vs_pr(d1, float(y.mean()), fig("F20_roc_vs_pr"))
    px.alert_composition(pred, thr, fig("F21_alert_composition"))
    px.cost_summary(pd.read_csv(t / "T10_cost_scenarios.csv"), fig("F22_cost_summary"))


def _extras_part_03(ctx: Context, e: SimpleNamespace) -> None:
    """Additional main-text figures (2.3, 3.1, 4, 5.1) and the supporting appendix figures."""
    cfg, s, t, fig, X, y, eff, pred, thr = e.cfg, e.s, e.t, e.fig, e.X, e.y, e.eff, e.pred, e.thr
    lead = px.distinct_features(X, eff, 6)
    px.failure_rate_deciles(X, y, lead[:3], fig("F25_failure_rate_deciles"))
    dec = pd.qcut(X[lead[0]].rank(method="first"), 10, labels=False)
    s.set("eda.dec_feature", lead[0])
    s.set("eda.dec1_rate_pct", float(y[dec == 0].mean() * 100))
    s.set("eda.dec3_share_pct", float(y[dec < 3].sum() / y.sum() * 100))
    s.set("eda.dec10_rate_pct", float(y[dec == 9].mean() * 100))
    px.class_boxplots(X, y, lead[:4], fig("F26_class_boxplots"))
    base = joblib.load(cfg.cache_dir / "baselines.joblib")
    px.fold_scores(base, MODEL_LABELS, float(y.mean()), fig("F27_fold_scores"))
    yt, pv = pred["y"].to_numpy(), pred["vote"].to_numpy()
    _, lo, hi = px.bootstrap_pr(
        yt, pv, cfg.n_bootstrap, cfg.seed, float(yt.mean()), fig("F28_bootstrap_pr_auc")
    )
    s.set("test.boot_pr_lo", lo)
    s.set("test.boot_pr_hi", hi)
    px.confusion_panels(pred, thr, fig("F29_confusion_matrices"))
    s.update(px.gains_chart(pred, thr["10:1"], fig("F30_gains_chart")), prefix="gains.")
    t10 = pd.read_csv(t / "T10_cost_scenarios.csv")
    px.histogram_grid(X, y, px.distinct_features(X, eff, 12)[6:], fig("B6_histogram_grid"))
    px.precision_at_k(pred, 300, fig("I5_precision_at_k"))
    px.saving_vs_default(t10, fig("J3_saving_vs_default"))
    feasibility_table(ctx, X, t10)


def _extras_part_04(ctx: Context, e: SimpleNamespace) -> None:
    """Sections 1.1, 1.2, 1.3, 2.3(a) and 3.1."""
    cfg, fig, y = e.cfg, e.fig, e.y
    px.decision_workflow(fig("F32_decision_workflow"))
    full_X, _ = split_xy(load_raw(cfg), cfg.target)
    mixed = set(scale_anomalies(full_X)["feature"])
    px.feature_groups_figure(list(full_X.columns), mixed, fig("F33_feature_groups"))
    ctx.table(
        pd.DataFrame(
            [
                ["Target", "Bankrupt? (1 = failed, 0 = healthy)", "Binary label observed in the file"],
                [
                    "Learning type",
                    "Supervised binary classification",
                    "Labels exist; the outcome is categorical",
                ],
                ["Inputs", "95 financial ratios per firm", "Numeric; no missing values (Appendix A)"],
                [
                    "Output",
                    "Probability of failure for each firm",
                    "Needed for ranking and cost-based thresholds",
                ],
                [
                    "Decision rule",
                    "Alert if probability >= 1/(1+r)",
                    "r = cost of a miss relative to a false alarm",
                ],
                [
                    "Primary metric",
                    "PR-AUC, then expected cost per 1,000 firms",
                    "Informative at a 3.2% base rate",
                ],
                [
                    "Rejected framings",
                    "Regression; clustering",
                    "Target is not continuous; labels would be wasted",
                ],
            ],
            columns=["Element", "Specification", "Reason"],
        ),
        "T16_task_formulation",
    )
    px.fold_stratification(y, cfg.cv_folds, cfg.cv_repeats, cfg.seed, fig("F34_fold_stratification"))


def _extras_part_05(ctx: Context, e: SimpleNamespace) -> None:
    """Builds T17_metric_reference, F35_model_funnel."""
    cfg, s, fig, final = e.cfg, e.s, e.fig, e.final
    base = float(e.y.mean())
    ctx.table(
        pd.DataFrame(
            [
                ["Accuracy", f"{(1 - base) * 100:.1f}%", "Rewards predicting 'healthy' for every firm"],
                ["ROC-AUC", "0.500", "Can look flattering when negatives are many"],
                ["PR-AUC", f"{base:.3f}", "No-skill value equals the base rate; primary metric"],
                ["Recall of failures", "0%", "Exposes the all-healthy classifier"],
                ["Brier score", f"{base * (1 - base):.3f}", "Reference for probability quality"],
                [
                    "Cost per 1,000 firms at 10:1",
                    f"{base * 1000 * 10:.0f}",
                    "Flagging no firm; the model must beat this",
                ],
            ],
            columns=["Metric", "All-healthy classifier", "Reading at the 3.2% base rate"],
        ),
        "T17_metric_reference",
    )
    final_cfg = final
    px.model_funnel(
        [
            (
                "10 candidates",
                "nine model families and a no-skill baseline, default settings, 5-fold CV x 3 repeats",
            ),
            (
                f"{int(s.get('abl.n_configs'))} pipelines",
                "ablation of outlier handling, selection and imbalance, 5-fold CV x 2 repeats",
            ),
            (
                f"{cfg.search_iter} candidates per family",
                f"randomised search, then re-scored on {cfg.cv_folds * cfg.cv_repeats} new splits",
            ),
            (
                f"Nested CV, {cfg.nested_outer_folds} outer x {cfg.inner_folds} inner folds",
                f"{cfg.nested_iter} iterations per fold measure search optimism",
            ),
            (
                f"{len(final_cfg['finalists'])} frozen finalists",
                "extra trees, logistic regression, XGBoost, ensemble",
            ),
            (
                "1 frozen model",
                f"soft-voting ensemble with {s.get('calib.chosen')} calibration",
            ),
        ],
        fig("F35_model_funnel"),
    )


def _extras_part_06(ctx: Context, e: SimpleNamespace) -> None:
    """Appendix A."""
    t, fig = e.t, e.fig
    dd = pd.read_csv(t / "A1_data_dictionary.csv")
    px.unique_values(dd, fig("A3_unique_values"))
    px.range_overview(dd, fig("A4_feature_ranges"))


def _extras_part_07(ctx: Context, e: SimpleNamespace) -> None:
    """Appendix B."""
    s, fig, X, y, eff, Xn = e.s, e.fig, e.X, e.y, e.eff, e.Xn
    px.volcano(eff, fig("B3_volcano"))
    px.pair_plot(X, y, eff, fig("B5_pair_plot"))
    lo, hi = Xn.quantile(0.01), Xn.quantile(0.99)
    Z = StandardScaler().fit_transform(Xn.clip(lo, hi, axis=1))
    var = PCA().fit(Z).explained_variance_ratio_
    px.pca_scree(var, fig("B4_pca_scree"))
    cum = np.cumsum(var)
    s.set("eda.pca_k90", int(np.searchsorted(cum, 0.90) + 1))
    s.set("eda.pca_k95", int(np.searchsorted(cum, 0.95) + 1))


def _extras_part_08(ctx: Context, e: SimpleNamespace) -> None:
    """Appendix C."""
    cfg, fig = e.cfg, e.fig
    px.access_timeline(cfg.log_dir / "test_access.log", fig("C1_access_timeline"))
    px.tests_by_area(cfg.log_dir / "pytest.txt", fig("C2_tests_by_area"))


def _extras_part_09(ctx: Context, e: SimpleNamespace) -> None:
    """Appendix D."""
    cfg, fig, d1 = e.cfg, e.fig, e.d1
    px.time_vs_pr(d1, fig("D4_time_vs_pr"))
    searches = joblib.load(cfg.cache_dir / "searches.joblib")
    px.search_scores(searches, MODEL_LABELS, fig("D5_search_scores"))


def _extras_part_10(ctx: Context, e: SimpleNamespace) -> None:
    """Appendix E."""
    t, fig = e.t, e.fig
    px.advantage_over_models(pd.read_csv(t / "E2_model_tests_raw.csv"), fig("E5_advantage"))
    px.cv_vs_test(pd.read_csv(t / "E4_cv_vs_test.csv"), fig("E6_cv_vs_test"))


def _extras_part_11(ctx: Context, e: SimpleNamespace) -> None:
    """Appendix F."""
    t, fig = e.t, e.fig
    px.ablation_main_effects(pd.read_csv(t / "F2_ablation_main_effects.csv"), fig("F23_main_effects"))
    px.scale_repair(pd.read_csv(t / "F4_scale_repair.csv"), fig("F24_scale_repair"))


def _extras_part_12(ctx: Context, e: SimpleNamespace) -> None:
    """Appendix G."""
    s, t, fig = e.s, e.t, e.fig
    px.selection_forest(_g4_with_raw_p(t, s), fig("G5_selection_forest"))
    px.selector_overlap(
        pd.read_csv(t / "G2_selection_frequency.csv", index_col=0), fig("G6_selector_overlap")
    )


def _extras_part_13(ctx: Context, e: SimpleNamespace) -> None:
    """Appendix H."""
    t, fig = e.t, e.fig
    h1 = pd.read_csv(t / "H1_mean_abs_shap.csv")
    px.shap_bar(pd.read_csv(t / "H1_mean_abs_shap_top20.csv"), fig("H6_shap_bar"))
    px.rank_agreement(
        h1.rename(columns={"mean": "shap"}),
        pd.read_csv(t / "H2_permutation_importance_test.csv").rename(columns={"mean": "perm"}),
        fig("H7_rank_agreement"),
    )


def _extras_part_14(ctx: Context, e: SimpleNamespace) -> None:
    """Appendix I."""
    fig, pred, thr = e.fig, e.pred, e.thr
    px.score_distribution(pred, thr, fig("I4_score_distribution"))


def _extras_part_15(ctx: Context, e: SimpleNamespace) -> None:
    """Additional tables and figures (sections 1-5 and appendices C, K, L, M)."""
    story_outputs(ctx)


def stage_extras(ctx: Context) -> None:
    """Supplementary figures and tables built only from saved results."""
    e = _extras_env(ctx)
    _extras_part_01(ctx, e)
    _extras_part_02(ctx, e)
    _extras_part_03(ctx, e)
    _extras_part_04(ctx, e)
    _extras_part_05(ctx, e)
    _extras_part_06(ctx, e)
    _extras_part_07(ctx, e)
    _extras_part_08(ctx, e)
    _extras_part_09(ctx, e)
    _extras_part_10(ctx, e)
    _extras_part_11(ctx, e)
    _extras_part_12(ctx, e)
    _extras_part_13(ctx, e)
    _extras_part_14(ctx, e)
    _extras_part_15(ctx, e)
