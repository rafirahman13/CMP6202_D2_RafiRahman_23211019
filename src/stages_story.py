"""Additional main-text and appendix tables and figures (built from saved results only).

Called at the end of ``stage_extras``. It never fits a model and never opens the locked test file;
test-set figures read ``test_predictions.csv`` and numbers come from ``report_numbers.json``.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src import plots_story as ps
from src.context import Context
from src.plots import true_minus
from src.utils import signed


def _ci(n: dict, key: str, d: int = 3) -> str:
    """Format a stored estimate and its 95% limits as "value [low, high]"."""
    return f"{n[key]:.{d}f} [{n[key + '_lo']:.{d}f}, {n[key + '_hi']:.{d}f}]"


def _access_summary(log_path) -> pd.DataFrame:
    """Summarise the test-access log: number, first and last time of each access type."""
    rows = []
    for line in log_path.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            rows.append((parts[0], parts[2].replace("purpose=", "")))
    d = pd.DataFrame(rows, columns=["time", "purpose"])
    d["kind"] = np.where(
        d["purpose"].str.startswith("final_evaluation"), "Scoring (final_evaluation)", "Read-only analysis"
    )
    out = d.groupby("kind").agg(n=("time", "size"), first=("time", "min"), last=("time", "max")).reset_index()
    out["first"] = out["first"].str.replace("T", " ").str[:16]
    out["last"] = out["last"].str.replace("T", " ").str[:16]
    out.columns = ["Access type", "Accesses", "First (UTC)", "Last (UTC)"]
    return out.sort_values("Accesses")


def _plain_large(v: float) -> str:
    """Large raw values in words ('10 billion') and small ones to two significant figures."""
    if v >= 1e9:
        return f"{v / 1e9:.1f} billion".replace(".0 billion", " billion")
    if v >= 1e6:
        return f"{v / 1e6:.0f} million"
    return f"{v:.2g}" if v >= 0.01 else f"{v:.5f}".rstrip("0")


def _story_env(ctx: Context) -> SimpleNamespace:
    """Shared inputs of the parts below (read once)."""
    cfg, s = ctx.cfg, ctx.store
    n = s.values
    t, fig = cfg.table_dir, ctx.fig
    pred = pd.read_csv(t / "test_predictions.csv")
    final = json.loads((cfg.out_dir / "final_config.json").read_text())
    thr = {
        f"{r}:1": v
        for r, v in sorted(
            final["finalists"]["vote"]["thresholds_by_cost_ratio"].items(), key=lambda kv: int(kv[0])
        )
    }
    base = float(n["eda.base_rate"])

    return SimpleNamespace(cfg=cfg, s=s, n=n, t=t, fig=fig, pred=pred, final=final, thr=thr, base=base)


def _story_part_01(ctx: Context, e: SimpleNamespace) -> None:
    """Section 1: audience, questions."""
    fig, base = e.fig, e.base
    ctx.table(
        pd.DataFrame(
            [
                [
                    "PR-AUC",
                    f"How well failed firms rank above healthy ones; {base:.3f} means no skill",
                    "Sections 3.2, 4",
                ],
                ["Cost ratio r", "Cost of a missed failure relative to one false alarm", "Section 4"],
                [
                    "Calibrated probability",
                    "A score of 30% means about three in ten such firms failed",
                    "Appendix J",
                ],
                [
                    "Recall and precision",
                    "Share of failures caught; share of alerts that are failures",
                    "Section 4",
                ],
                ["Alert", "A firm scoring above the cut-off set by r; an analyst reviews it", "Section 4"],
            ],
            columns=["Term", "Meaning for a credit manager", "Used in"],
        ),
        "T18_glossary",
    )
    ps.rq_map(fig("F36_rq_map"))
    ps.eda_plan(fig("F37_eda_plan"))


def _story_part_02(ctx: Context, e: SimpleNamespace) -> None:
    """Section 2: split and EDA."""
    n, t = e.n, e.t
    ctx.table(pd.read_csv(t / "T2_split.csv"), "T2_split")
    a2 = pd.read_csv(t / "A2_scale_anomalies_train.csv").head(5)
    ctx.table(
        pd.DataFrame(
            {
                "Feature": a2["feature"],
                "Maximum": a2["max"].map(_plain_large),
                "Median": a2["median"].map(_plain_large),
                "Firms above 1": a2["pct_above_1"].map(lambda v: f"{v:.0f}%"),
            }
        ),
        "T19_scale_top",
    )
    ctx.table(
        pd.DataFrame(
            [
                [
                    "Identifiers, dates, duplicates",
                    f"None; {n['data.n_duplicate_rows']} duplicate rows",
                    "Nothing to remove",
                ],
                [
                    "A feature that separates the classes",
                    f"Maximum |δ| = {n['eda.max_abs_delta']:.2f}",
                    "No proxy for the label",
                ],
                ["Constant column", "Net Income Flag", "Dropped inside each fold"],
                [
                    "Near-duplicate ratios",
                    f"{n['eda.pairs_r95']} pairs with |r| > 0.95",
                    "Pruned or selected in folds",
                ],
                [
                    "Leakage in the pipeline",
                    f"Shuffled-label PR-AUC {n['diag.shuffled_mean']:.3f}",
                    "Near the base rate: none",
                ],
            ],
            columns=["Check", "Result", "Action"],
        ),
        "T20_leakage_checks",
    )


def _story_part_03(ctx: Context, e: SimpleNamespace) -> None:
    """Section 3: modelling."""
    n = e.n
    ctx.table(
        pd.DataFrame(
            [
                ["PR-AUC", "How well are failures ranked?", "Primary; model choice"],
                ["ROC-AUC", "Overall ranking, comparable across studies", "Secondary"],
                ["Brier score, slope, ECE", "Are the probabilities calibrated?", "Calibration, thresholds"],
                [
                    "Expected cost per 1,000",
                    "What does the lender pay at ratio r?",
                    "Operating decision (RQ3)",
                ],
                ["Recall, precision, F2, MCC", "Who is caught, at what review load?", "Operating point"],
            ],
            columns=["Metric", "Question answered", "Role"],
        ),
        "T21_metric_roles",
    )
    fam = {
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
    rows = []
    for k, label in fam.items():
        nested = f"{n[f'nested.{k}.pr_auc']:.3f}" if f"nested.{k}.pr_auc" in n else "–"
        rows.append(
            [
                label,
                f"{n[f'baseline.{k}.pr_auc']:.3f}",
                f"{n[f'tune.{k}.pr_auc']:.3f}",
                signed(n[f"tune.{k}.gain"]),
                nested,
            ]
        )
    ctx.table(
        pd.DataFrame(rows, columns=["Family", "Default CV", "Tuned CV", "Gain", "Nested CV"]),
        "T22_tuning_summary",
    )


def _story_part_04(ctx: Context, e: SimpleNamespace) -> None:
    """Builds T23_ablation_best, F44_selection_curve, T29_selection_best, F38_ci_vs_failures."""
    cfg, t, fig, pred = e.cfg, e.t, e.fig, e.pred
    wide = pd.read_csv(t / "F2_ablation_main_effects_wide.csv")
    names = {
        "imbalance": "Imbalance handling",
        "outlier": "Outlier handling",
        "selection": "Feature selection",
    }
    lev = {
        "class_weight": "class weight",
        "smote": "SMOTE",
        "none": "none",
        "winsorise": "winsorise",
        "all": "all features",
        "anova": "ANOVA",
        "corr_pruned": "pruned",
        "l1": "L1",
        "mi": "mutual info",
    }
    rows = []
    for factor, g in wide.groupby("Factor", sort=False):
        row = [names.get(factor, factor)]
        for m in ("HGB", "LR", "RF"):
            b = g.loc[g[m].idxmax()]
            row.append(f"{lev.get(b['Level'], b['Level'])} ({b[m]:.3f})")
        rows.append(row)
    ctx.table(
        pd.DataFrame(rows, columns=["Factor", "Boosting (HGB)", "Logistic regression", "Random forest"]),
        "T23_ablation_best",
    )
    g1 = pd.read_csv(t / "G1_selection_study.csv")
    ps.selection_curves(g1, fig("F44_selection_curve"))
    ref = g1[g1["method"] == "all"].set_index("model")
    rows = []
    for mk, mname in (("lr", "Logistic regression"), ("et", "Extra trees")):
        for meth, label in (
            ("anova", "ANOVA"),
            ("mi", "Mutual information"),
            ("l1", "L1"),
            ("tree", "Tree importance"),
        ):
            r = g1[
                (g1["model"] == mk) & (g1["method"] == meth) & pd.to_numeric(g1["k"], errors="coerce").notna()
            ]
            b = r.loc[r["pr_auc_mean"].idxmax()]
            rows.append(
                [
                    mname,
                    label,
                    f"{int(b['k'])} (nearly all)" if int(b["k"]) >= 90 else str(int(b["k"])),
                    f"{b['pr_auc_mean']:.3f} ± {b['pr_auc_sd']:.3f}",
                    signed(b["pr_auc_mean"] - ref.loc[mk, "pr_auc_mean"]),
                    f"{b['fit_seconds'] / ref.loc[mk, 'fit_seconds']:.1f}×",
                ]
            )

    ctx.table(
        pd.DataFrame(
            rows,
            columns=["Model", "Selector", "Best k", "CV PR-AUC", "Δ vs all 94", "Fit time vs all"],
        ),
        "T29_selection_best",
    )
    ps.ci_vs_failures(pred, cfg.seed, 300 if cfg.fast else 500, fig("F38_ci_vs_failures"))


def _story_part_05(ctx: Context, e: SimpleNamespace) -> None:
    """Section 4."""
    t, fig = e.t, e.fig
    ctx.table(pd.read_csv(t / "T11_top_features.csv", dtype=str), "T11_top_features")
    ps.improvements_figure(pd.read_csv(t / "T13_improvements.csv"), fig("F39_improvements"))
    ctx.table(
        pd.DataFrame(
            [
                [
                    "A false alarm harms a healthy firm",
                    "Analyst review of every alert; a route to supply new accounts",
                    "Appendix L",
                ],
                [
                    "A missed failure looks solvent",
                    "Treat scores near the line as a review band; add market data",
                    "Appendix I",
                ],
                [
                    "Group fairness cannot be measured",
                    "Stated as a limitation, not as evidence of fairness",
                    "Appendix L",
                ],
                [
                    "The population drifts",
                    "Re-validate out-of-time; monitor alert rate and calibration",
                    "Appendix L",
                ],
            ],
            columns=["Risk", "Control", "Where"],
        ),
        "T28_responsible_use",
    )


def _story_part_06(ctx: Context, e: SimpleNamespace) -> None:
    """Section 5."""
    n, fig, pred, thr, base = e.n, e.fig, e.pred, e.thr, e.base
    ctx.table(
        pd.DataFrame(
            [
                ["PR-AUC", _ci(n, "test.vote.pr_auc"), f"No skill {base:.3f}"],
                ["ROC-AUC", _ci(n, "test.vote.roc_auc"), "–"],
                ["Brier score", _ci(n, "test.vote.brier", 4), "–"],
                ["Calibration slope", _ci(n, "test.calib_slope", 2), "Ideal 1"],
                [
                    "Recall at 10:1",
                    f"{n['test.r10.recall']:.0%} [{n['test.r10.recall_lo']:.0%}, {n['test.r10.recall_hi']:.0%}]",
                    "–",
                ],
                ["Precision at 10:1", f"{n['test.r10.precision']:.0%}", f"Base rate {base:.1%}"],
                ["Cost saving at 10:1", f"{n['test.r10.saving_pct']:.0f}%", "Against flagging nobody"],
                ["Failures in the riskiest 10%", f"{n['gains.top10_recall']:.0%}", "Gains chart"],
            ],
            columns=["Metric", "Test result", "Reference"],
        ),
        "T24_headline",
    )
    ps.risk_bands(pred, thr, fig("F40_risk_bands"))
    ps.pilot_roadmap(fig("F41_pilot_roadmap"))
    ctx.table(
        pd.DataFrame(
            [
                [
                    "Agree",
                    "Fix the cost ratio r and the 95 ratio definitions",
                    "Sign-off by the credit committee",
                ],
                [
                    "Shadow",
                    "Score one quarter of the portfolio without acting",
                    "Alert rate within two points of expected",
                ],
                [
                    "Compare",
                    "Out-of-time recall, precision and calibration",
                    "Inside the test intervals of Section 4",
                ],
                [
                    "Go live",
                    "Review every alert and log each decision",
                    "A recorded human decision per alert",
                ],
                [
                    "Monitor",
                    "Track alert rate, calibration slope and PR-AUC; recalibrate when a trigger fires",
                    "No trigger breached (Appendix L)",
                ],
            ],
            columns=["Step", "Action", "Proposed pass condition"],
        ),
        "T25_pilot_plan",
    )


def _story_part_07(ctx: Context, e: SimpleNamespace) -> None:
    """Builds T26_data_additions, F42_course_map, F43_shuffled_evidence, T27_challenges."""
    n, fig, base = e.n, e.fig, e.base
    ctx.table(
        pd.DataFrame(
            [
                ["Market prices and volatility", "Early distress in listed firms", "Listed firms only"],
                ["Payment and credit history", "Late payments before failure", "Lender-specific access"],
                ["Governance and ownership", "Control and management risk", "Hard to measure consistently"],
                ["Year and industry identifiers", "Out-of-time and sector checks", "Absent from this file"],
            ],
            columns=["Data to add", "What it could reveal", "Obstacle"],
        ),
        "T26_data_additions",
    )
    ps.shuffled_evidence(
        base,
        float(n["diag.shuffled_mean"]),
        float(n["diag.shuffled_max"]),
        float(n["tune.vote.pr_auc"]),
        fig("F43_shuffled_evidence"),
    )
    ctx.table(
        pd.DataFrame(
            [
                [
                    "Accuracy looked excellent (96.8%) for a useless model",
                    "PR-AUC and cost-based thresholds",
                    "Only 66 test failures",
                ],
                [
                    "22 training columns mix [0, 1] ratios with raw values",
                    "Scale-robust trees; repairs tested",
                    "Explanations need care",
                ],
                [
                    "SMOTE, scaling and selection could leak",
                    "All steps in-fold; tests; shuffled labels",
                    "None found",
                ],
                [
                    "SHAP cannot explain a calibrated ensemble",
                    "SHAP on the boosting member; permutation importance",
                    "SHAP covers one member",
                ],
                [
                    "Selection gains looked larger than they were",
                    "Paired tests at a pre-set k",
                    "Gains not significant",
                ],
            ],
            columns=["Challenge", "How it was met", "Remaining limit"],
        ),
        "T27_challenges",
    )


def _story_part_08(ctx: Context, e: SimpleNamespace) -> None:
    """Builds T30_learning_evidence."""
    cfg, n, base = e.cfg, e.n, e.base
    n_tests = int(re.search(r"(\d+) passed", (cfg.out_dir / "logs" / "pytest.txt").read_text()).group(1))
    evidence = pd.DataFrame(
        [
            [
                "Intro to Machine Learning",
                "Locked the test set; PR-AUC instead of accuracy",
                f"{int(n['test.n_scoring_accesses'])} scoring access; an all-negative model scores "
                f"{float(n['test.allneg_accuracy']):.1%} accuracy",
                "Sections 2.2, 3.2; Appendix C",
            ],
            [
                "Intermediate Machine Learning",
                "Fitted every step inside the folds; wrote leakage tests",
                f"{n_tests} tests pass; shuffled labels score {float(n['diag.shuffled_mean']):.3f} "
                f"against a base rate of {base:.3f}",
                "Sections 2.2, 2.3(d), 4; Appendix C",
            ],
            [
                "Feature Engineering",
                "Treated selection as a hypothesis, not a gain",
                true_minus(
                    f"Mutual information on logistic regression {float(n['seltest.lr_mi.diff']):+.3f} "
                    f"(p = {float(n['seltest.lr_mi.p']):.3f}); ANOVA on extra trees "
                    f"{float(n['seltest.et_anova.diff']):+.3f} (p = {float(n['seltest.et_anova.p']):.3f})"
                ),
                "Sections 2.3, 3.3; Appendix G",
            ],
            [
                "Machine Learning Explainability",
                "Compared permutation importance with SHAP",
                f"{int(n['explain.overlap_top10'])} of the top 10 features shared by both methods",
                "Section 4; Appendix H",
            ],
            [
                "Intro to AI Ethics",
                "Examined who is missed; required human review",
                f"{int(n['err.n_fn'])} of {int(n['test.n_pos'])} test failures missed at 10:1; "
                "no protected attributes, so fairness is unmeasured",
                "Section 4; Appendices I, L",
            ],
        ],
        columns=["Course", "Practice adopted", "Measured evidence", "Where"],
    )
    ctx.table(evidence, "T30_learning_evidence")
    ps.course_map(e.fig("F42_course_map"), evidence)


def _story_part_09(ctx: Context, e: SimpleNamespace) -> None:
    """Appendices."""
    cfg, n, fig = e.cfg, e.n, e.fig
    ctx.table(
        pd.DataFrame(
            [
                [
                    "Test file locked until the freeze",
                    "split.load_test",
                    "test_test_set_locked_before_freeze",
                ],
                [
                    "Editing the frozen file re-locks it",
                    "split.freeze_hash_path",
                    "test_tampered_config_relocks_test_set",
                ],
                ["Every access is logged", "split.load_test", "test_test_set_unlocks_after_freeze_and_logs"],
                [
                    "Fitted steps never learn from prediction data",
                    "pipelines.build_pipeline",
                    "test_fitted_pipeline_unchanged_by_prediction_data",
                ],
                [
                    "SMOTE adds no rows at prediction time",
                    "pipelines.build_pipeline",
                    "test_smote_only_resamples_training_fold",
                ],
                [
                    "Split is stratified, disjoint and deterministic",
                    "split.make_split",
                    "test_split_sizes_and_stratification; test_split_is_disjoint_and_deterministic",
                ],
            ],
            columns=["Control", "Code", "Verified by"],
        ),
        "C3_controls",
        png=False,
    )
    ctx.table(_access_summary(cfg.log_dir / "test_access.log"), "C4_access_summary", png=False)
    ps.test_lock(fig("C3_test_lock"))
    ps.skills_matrix(fig("K2_skills_matrix"))
    ctx.table(
        pd.DataFrame(
            [
                [
                    "Intended users",
                    "Credit-risk analysts and portfolio managers screening listed corporate borrowers",
                ],
                ["Intended use", "Early-warning ranking that prioritises firms for human financial review"],
                [
                    "Decision supported",
                    "Which firms to examine first; the alert line follows the lender's cost ratio",
                ],
                [
                    "Out of scope",
                    "Automatic refusal, pricing or termination; unlisted SMEs; other countries or periods; individuals",
                ],
                ["Population", f"Listed Taiwanese firms, 1999–2009 ({int(n['data.n_rows']):,} records)"],
            ],
            columns=["Aspect", "Specification"],
        ),
        "M3_intended_use",
        png=False,
    )


def _story_part_10(ctx: Context, e: SimpleNamespace) -> None:
    """Builds M4_triggers, M5_card_map, M1_monitoring, M2_scope and 1 more."""
    n, fig = e.n, e.fig
    alerts = float(n["test.r10.alerts"])
    ctx.table(
        pd.DataFrame(
            [
                [
                    "Alert rate per 1,000 firms",
                    f"{alerts:.0f}",
                    "More than two points from expected",
                    "Investigate data and population",
                ],
                ["Calibration slope", _ci(n, "test.calib_slope", 2), "Outside 0.8–1.2", "Recalibrate"],
                [
                    "PR-AUC",
                    f"{n['test.vote.pr_auc']:.3f}",
                    f"Below {n['test.vote.pr_auc_lo']:.3f} (test lower bound)",
                    "Revalidate or retrain",
                ],
            ],
            columns=["Metric", "Test value", "Proposed trigger", "Action"],
        ),
        "M4_triggers",
        png=False,
    )
    ctx.table(
        pd.DataFrame(
            [
                ["Model details", "1", "Frozen configuration hash; Appendix C"],
                ["Intended and out-of-scope use", "2–3", "Section 1.1"],
                ["Training data and licence", "4", "Section 1.2; Appendix A"],
                ["Metrics and intervals", "5", "Section 4; Appendix E"],
                ["Failure modes, limitations, ethics", "6–9", "Sections 4 and 5; Appendix I"],
            ],
            columns=["Model-card item (Mitchell et al., 2019)", "Card section", "Evidence in this report"],
        ),
        "M5_card_map",
        png=False,
    )
    ps.monitoring_triggers(n, fig("M1_monitoring"))
    ps.scope_diagram(fig("M2_scope"))
    ctx.table(
        pd.DataFrame(
            [
                [
                    "Credit analyst",
                    "Review queue; firm detail",
                    "Review alerts; record a decision",
                    "Change thresholds or the model",
                ],
                [
                    "Team leader",
                    "Overview; scenarios; capacity; risk bands",
                    "Choose the cost ratio and capacity",
                    "Edit logged decisions",
                ],
                [
                    "Data owner",
                    "Upload; data checks; feature explorer",
                    "Upload ratios; confirm definitions",
                    "Edit scores",
                ],
                [
                    "Model-risk reviewer",
                    "Model health; governance; missed failures; settings",
                    "Approve triggers; read the audit log",
                    "Alter the frozen model",
                ],
            ],
            columns=["Role", "Screens", "May", "May not"],
        ),
        "N3_roles",
        png=False,
    )


def story_outputs(ctx: Context) -> None:
    """Build the additional main-text and appendix tables and figures from saved results."""
    e = _story_env(ctx)
    _story_part_01(ctx, e)
    _story_part_02(ctx, e)
    _story_part_03(ctx, e)
    _story_part_04(ctx, e)
    _story_part_05(ctx, e)
    _story_part_06(ctx, e)
    _story_part_07(ctx, e)
    _story_part_08(ctx, e)
    _story_part_09(ctx, e)
    _story_part_10(ctx, e)
