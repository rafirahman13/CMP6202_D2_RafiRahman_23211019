"""Post-freeze stages: single test evaluation, explanations, diagnostics and the model card."""

from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold

from config import Config
from src import evaluation as ev
from src import features, plots
from src.context import (
    Context,
    label_of,
    tuned_pipeline,
)
from src.models import FAMILIES
from src.split import load_test
from src.transformers import AnomalyCount
from src.tuning import model_scores, repeated_cv
from src.utils import signed


# =========================================================================== test (once)
def load_frozen(ctx: Context) -> tuple[dict, dict]:
    """Read the frozen configuration and load the finalist models it lists."""
    conf = json.loads(ctx.cfg.final_config_path.read_text(encoding="utf-8"))
    models = {k: joblib.load(ctx.cfg.model_dir / v["file"]) for k, v in conf["finalists"].items()}
    return conf, models


def stage_test(ctx: Context) -> None:
    """The ONLY stage that scores the test set; predictions are saved so later
    analyses reuse them instead of re-scoring."""
    cfg = ctx.cfg
    pred_path = cfg.table_dir / "test_predictions.csv"
    conf, models = load_frozen(ctx)  # frozen configuration and the models fitted at the freeze
    if not pred_path.exists() or ctx.recompute:  # no saved predictions yet, or --recompute
        Xt, yt = load_test(cfg, "final_evaluation")  # guarded: checks config hash, logs access
        preds = pd.DataFrame({"row_id": Xt.index, "y": yt.to_numpy()})
        for k, mdl in models.items():
            preds[k] = model_scores(mdl, Xt)  # score of each finalist
        preds.to_csv(pred_path, index=False)
    preds = pd.read_csv(pred_path)
    ctx.results["test_preds"] = preds
    test_metrics(ctx, conf, preds)
    test_costs(ctx, conf, preds)
    test_curves(ctx, conf, preds)


def test_metrics(ctx: Context, conf: dict, preds: pd.DataFrame) -> None:
    """Test-set metrics with bootstrap confidence intervals."""
    cfg, s = ctx.cfg, ctx.store
    y = preds["y"].to_numpy()
    keys = list(conf["finalists"])
    primary = conf["primary_model"]
    s.set("test.base_rate", y.mean())
    s.set("test.n_pos", int(y.sum()))
    boots = {}
    for name, fn in (
        ("pr_auc", average_precision_score),
        ("roc_auc", ev.roc_auc_score),
        ("brier", lambda a, b: ev.brier_score_loss(a, np.clip(b, 0, 1))),
    ):
        boots[name] = ev.stratified_bootstrap(
            y, {k: preds[k].to_numpy() for k in keys}, fn, cfg.n_bootstrap, cfg.seed
        )
    rows = []
    for k in keys:
        rm = ev.ranking_metrics(y, preds[k].to_numpy())
        t = conf["finalists"][k]["thresholds_by_cost_ratio"][str(cfg.primary_cost_ratio)]  # frozen threshold
        tm = ev.threshold_metrics(y, preds[k].to_numpy(), t)
        row = {"Model": label_of(k) + (" (primary)" if k == primary else "")}
        for name in ("pr_auc", "roc_auc", "brier"):
            lo, hi = ev.ci(boots[name][k])
            d = 4 if name == "brier" else 3
            row[name] = f"{rm[name]:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
            s.set(f"test.{k}.{name}", rm[name], d + 1)
            s.set(f"test.{k}.{name}_lo", lo, d + 1)
            s.set(f"test.{k}.{name}_hi", hi, d + 1)
        row.update({"Recall@10:1": f"{tm['recall']:.3f}", "Precision@10:1": f"{tm['precision']:.3f}"})
        s.set(f"test.{k}.recall_r10", tm["recall"])
        s.set(f"test.{k}.precision_r10", tm["precision"])
        rows.append(row)
        if k != primary:
            diff = boots["pr_auc"][primary] - boots["pr_auc"][k]  # paired: both models use the same resamples
            lo, hi = ev.ci(diff)
            s.set(
                f"test.diff_{k}.pr_auc",
                float(average_precision_score(y, preds[primary]) - average_precision_score(y, preds[k])),
            )
            s.set(f"test.diff_{k}.lo", lo)
            s.set(f"test.diff_{k}.hi", hi)
            s.set(f"test.diff_{k}.p_le0", float((diff <= 0).mean()))  # share where primary is not better
    t9 = pd.DataFrame(rows).rename(
        columns={"pr_auc": "PR-AUC [95% CI]", "roc_auc": "ROC-AUC [95% CI]", "brier": "Brier [95% CI]"}
    )
    ctx.table(t9, "T9_test_metrics", highlight_row=keys.index(primary), col_width_scale=0.85)
    cv_vs_test = pd.DataFrame(
        [
            {
                "Model": label_of(k),
                "CV PR-AUC": conf["finalists"][k]["cv_pr_auc"],
                "Test PR-AUC": s.get(f"test.{k}.pr_auc"),
            }
            for k in keys
        ]
    )
    cv_vs_test.to_csv(cfg.table_dir / "E4_cv_vs_test.csv", index=False)


def cost_row(ctx: Context, y: np.ndarray, p: np.ndarray, t: float, r: int) -> dict:
    """Operating point at a frozen threshold plus bootstrap CIs, and the paired
    saving against the default 0.5 threshold (the H3 test)."""
    cfg, s = ctx.cfg, ctx.store
    m = ev.threshold_metrics(y, p, t)
    cost, allneg = ev.expected_cost(y, p, t, r), ev.expected_cost(y, p, np.inf, r)  # inf threshold flags none
    cost05 = ev.expected_cost(y, p, 0.5, r)
    rng_stats = {
        "cost": lambda a, b: ev.expected_cost(a, b, t, r),
        "gain05": lambda a, b: ev.expected_cost(a, b, 0.5, r) - ev.expected_cost(a, b, t, r),
        "recall": lambda a, b: ev.recall_score(a, (b >= t).astype(int)),
    }
    ci_ = {
        n: ev.ci(ev.stratified_bootstrap(y, {"m": p}, f, cfg.n_bootstrap, cfg.seed)["m"])
        for n, f in rng_stats.items()
    }
    values = {
        "threshold": t,
        "theory_threshold": 1 / (1 + r),  # optimal threshold for perfectly calibrated probabilities
        "recall": m["recall"],
        "precision": m["precision"],
        "f2": m["f2"],
        "mcc": m["mcc"],
        "accuracy": m["accuracy"],
        "alerts": m["alerts_per_1000"],
        "missed": m["missed_per_1000"],
        "tp": m["tp"],
        "fp": m["fp"],
        "fn": m["fn"],
        "cost": cost,
        "cost_lo": ci_["cost"][0],
        "cost_hi": ci_["cost"][1],
        "cost_allneg": allneg,
        "recall_lo": ci_["recall"][0],
        "recall_hi": ci_["recall"][1],
        "cost05": cost05,
        "gain05": cost05 - cost,
        "gain05_lo": ci_["gain05"][0],
        "gain05_hi": ci_["gain05"][1],
        "saving_pct": (1 - cost / allneg) * 100,  # cost reduction versus flagging nobody
        "tp_per_1000": m["tp"] / len(y) * 1000,
    }
    for name, v in values.items():
        s.set(f"test.r{r}.{name}", v)
    return {
        "FN:FP cost": f"{r}:1",
        "Threshold (theory 1/(1+r))": f"{t:.3f} ({1 / (1 + r):.3f})",
        "Recall": f"{m['recall']:.2f}",
        "Precision": f"{m['precision']:.2f}",
        "F2": f"{m['f2']:.2f}",
        "MCC": f"{m['mcc']:.2f}",
        "Alerts /1,000": f"{m['alerts_per_1000']:.0f}",
        "Cost /1,000 [95% CI]": f"{cost:.1f} [{ci_['cost'][0]:.1f}, {ci_['cost'][1]:.1f}]",
        "Cost if flag none": f"{allneg:.1f}",
        "Saving vs 0.5 threshold [95% CI]": f"{cost05 - cost:.1f} [{ci_['gain05'][0]:.1f}, "
        f"{ci_['gain05'][1]:.1f}]",
    }


def test_costs(ctx: Context, conf: dict, preds: pd.DataFrame) -> None:
    """Expected cost per 1,000 firms at the frozen thresholds."""
    cfg, s = ctx.cfg, ctx.store
    y = preds["y"].to_numpy()
    k = conf["primary_model"]
    p = preds[k].to_numpy()
    rows = [
        cost_row(ctx, y, p, conf["finalists"][k]["thresholds_by_cost_ratio"][str(r)], r)
        for r in cfg.cost_ratios
    ]
    s.set("test.allneg_accuracy", 1 - y.mean())
    s.set("test.failures_per_1000", y.mean() * 1000)
    ctx.table(pd.DataFrame(rows), "T10_cost_scenarios", font=7.0)


def test_curves(ctx: Context, conf: dict, preds: pd.DataFrame) -> None:
    """Precision-recall and ROC curves on the test predictions."""
    cfg, s = ctx.cfg, ctx.store
    y = preds["y"].to_numpy()
    pr, roc = {}, {}
    for k in conf["finalists"]:
        p = preds[k].to_numpy()
        prec, rec, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        pr[label_of(k)] = (rec, prec, average_precision_score(y, p))
        roc[label_of(k)] = (fpr, tpr, ev.roc_auc_score(y, p))
    plots.curves(pr, "pr", ctx.fig("F08_pr_curves_test"), base_rate=y.mean())
    plots.curves(roc, "roc", ctx.fig("F09_roc_curves_test"))
    k = conf["primary_model"]
    p = np.clip(preds[k].to_numpy(), 0, 1)
    mp, fp = calibration_curve(y, p, n_bins=8, strategy="quantile")  # 8 equal-count bins
    plots.reliability(
        {"Primary (test)": (mp, fp, p, ev.brier_score_loss(y, p))}, ctx.fig("J2_calibration_test")
    )
    s.set("test.brier_skill", ev.brier_skill(y, p))
    slope, intercept = ev.calibration_slope_intercept(y, p)  # ideal values: slope 1, intercept 0
    boot = ev.stratified_bootstrap(
        y, {"m": p}, lambda a, b: ev.calibration_slope_intercept(a, b)[0], cfg.n_bootstrap // 4, cfg.seed
    )["m"]
    s.set("test.calib_slope", slope)
    s.set("test.calib_slope_lo", ev.ci(boot)[0])
    s.set("test.calib_slope_hi", ev.ci(boot)[1])
    s.set("test.calib_intercept", intercept)
    s.set("test.ece", ev.expected_calibration_error(y, p))


# =========================================================================== explain (post-freeze)
def tree_pipelines_of(model) -> tuple[list, str]:
    """All fitted pipelines ending in the boosting (or bagging) member inside the
    deployed model. A calibrated model holds one copy per calibration fold; SHAP
    is averaged over all copies so it describes the deployed model's member."""
    if isinstance(model, CalibratedClassifierCV):  # one fitted copy per calibration fold
        inner = [tree_pipelines_of(c.estimator)[0][0] for c in model.calibrated_classifiers_]
        return inner, f"boosting member, averaged over {len(inner)} calibration copies"
    if isinstance(model, VotingClassifier):  # prefer the boosting member, else the bagging member
        for name in ("boost", "bag"):
            if name in model.named_estimators_:
                return [model.named_estimators_[name]], f"{name} member"
    return [model], "primary"


def averaged_shap(pipes: list, Xt: pd.DataFrame):
    """SHAP values averaged over model copies (identical preprocessing, same rows)."""
    import shap

    from src import explain

    svs = [explain.shap_values(p, Xt) for p in pipes]
    return shap.Explanation(
        values=np.mean([v.values for v in svs], axis=0),
        base_values=np.mean([v.base_values for v in svs], axis=0),
        data=svs[0].data,
        feature_names=svs[0].feature_names,
    )


def stage_explain(ctx: Context) -> None:
    """Permutation importance and partial dependence for the final model; SHAP for its boosting member."""
    from src import explain

    cfg, s = ctx.cfg, ctx.store
    conf, models = load_frozen(ctx)
    k = conf["primary_model"]
    model = models[k]
    X, y = ctx.train()
    Xt, yt = load_test(cfg, "post_freeze_analysis (read-only: SHAP, permutation, errors)")
    preds = pd.read_csv(cfg.table_dir / "test_predictions.csv")  # saved scores; no re-scoring here
    p = preds[k].to_numpy()
    pipes, part = tree_pipelines_of(model)
    s.set("explain.shap_component", part)
    s.set("explain.n_shap_copies", len(pipes))
    sv = averaged_shap(pipes, Xt)  # SHAP of the boosting member, averaged over its copies
    explain.shap_summary_figure(sv, ctx.fig("F15_shap_summary"))
    shap_imp = explain.mean_abs_shap(sv)
    shap_imp.to_csv(cfg.table_dir / "H1_mean_abs_shap.csv", index=False)
    # "most important" = permutation importance of the whole deployed model (one definition)
    perm = ctx.cache("permutation_test", lambda: explain.permutation_table(model, Xt, yt, cfg.seed))
    perm.to_csv(cfg.table_dir / "H2_permutation_importance_test.csv", index=False)
    plots.bar_importance(perm, ctx.fig("H2_permutation_importance"), "Drop in test PR-AUC when shuffled")
    top_perm = list(perm["feature"])  # features ordered by permutation importance, largest drop first
    explain.pdp_figure(model, X, top_perm[:3], ctx.fig("H3_partial_dependence"))  # top 3, on training data
    for i, f in enumerate(shap_imp["feature"][:5], 1):
        s.set(f"explain.shap_top{i}", f)
    for i, f in enumerate(top_perm[:5], 1):
        s.set(f"explain.perm_top{i}", f)
        s.set(f"explain.perm_top{i}_value", perm.loc[i - 1, "mean"])
    s.set("explain.overlap_top10", len(set(shap_imp["feature"][:10]) & set(top_perm[:10])))  # top-10 overlap
    shap_rank = {f: i + 1 for i, f in enumerate(shap_imp["feature"])}  # 1-based SHAP rank of every feature
    t11 = perm.head(10).copy()
    t11["shap_rank"] = t11["feature"].map(shap_rank)
    t11 = pd.DataFrame(
        {
            "Feature": t11["feature"],
            "Permutation ΔPR-AUC": t11["mean"].map("{:.3f}".format),
            "SD": t11["sd"].map("{:.3f}".format),
            "SHAP rank": t11["shap_rank"],
        }
    )
    ctx.table(t11, "T11_top_features")
    error_analysis(ctx, conf, Xt, yt, p, top_perm[:8], sv)


def error_analysis(ctx: Context, conf: dict, Xt, yt, p, top: list, sv) -> None:
    """Profile of missed failures and false alarms."""
    from src import explain

    cfg, s = ctx.cfg, ctx.store
    X, y = ctx.train()
    t = conf["finalists"][conf["primary_model"]]["thresholds_by_cost_ratio"][str(cfg.primary_cost_ratio)]
    groups = explain.outcome_groups(yt.to_numpy(), (p >= t).astype(int))  # TP/FP/FN/TN per test firm
    prof = explain.error_profile(Xt, groups, X[y == 0], top)  # percentiles within healthy training firms
    prof.to_csv(cfg.table_dir / "I1_error_profile.csv")
    plots.error_profile(prof, ctx.fig("F16_error_profile"))
    fn = groups == "FN"
    s.set("err.n_fn", int(fn.sum()))
    s.set("err.n_fp", int((groups == "FP").sum()))
    s.set("err.fn_median_prob", float(np.median(p[fn])) if fn.any() else 0.0)
    s.set("err.tp_median_prob", float(np.median(p[groups == "TP"])))
    s.set("err.fp_median_prob", float(np.median(p[groups == "FP"])))
    fn_cols = [c for c in prof.columns if c.startswith("FN")]
    tp_cols = [c for c in prof.columns if c.startswith("TP")]
    if fn_cols and tp_cols:
        s.set("err.top_feature", top[0])
        s.set("err.fn_median_pct_top_feature", prof.loc[top[0], fn_cols[0]])
        s.set("err.tp_median_pct_top_feature", prof.loc[top[0], tp_cols[0]])
        # FN "less extreme" than TP = FN median percentile closer to 50 (a typical healthy firm)
        closer = (prof[fn_cols[0]] - 50).abs() < (prof[tp_cols[0]] - 50).abs()
        s.set("err.n_fn_less_extreme", int(closer.sum()))
        s.set("err.n_profile_features", len(top))
    fn_tbl = pd.DataFrame({"row_id": Xt.index[fn], "probability": p[fn]}).sort_values("probability")
    for f in top[:4]:
        fn_tbl[f] = Xt.loc[fn, f].to_numpy()
    fn_tbl.round(4).to_csv(cfg.table_dir / "I2_false_negatives.csv", index=False)
    idx_tp = int(np.argmax(np.where(groups == "TP", p, -1)))  # detected failure with the highest probability
    idx_fn = int(np.argmin(np.where(fn, p, np.inf))) if fn.any() else idx_tp  # lowest-scored missed failure
    from src import explain as ex

    ex.shap_waterfall_figure(sv, idx_tp, ctx.fig("H4_shap_waterfall_tp"))
    ex.shap_waterfall_figure(sv, idx_fn, ctx.fig("H5_shap_waterfall_fn"))
    fp = groups == "FP"
    idx_fp = int(np.argmax(np.where(fp, p, -1))) if fp.any() else idx_tp  # most confident false alarm
    ex.shap_waterfall_figure(sv, idx_fp, ctx.fig("H8_shap_waterfall_fp"))
    s.set("err.fp_max_prob", float(p[idx_fp]))


# =========================================================================== diagnostics (train only)
def primary_uncalibrated(ctx: Context):
    """Uncalibrated copy of the primary model, used only for diagnostics."""
    key = ctx.store.get("final.primary_key")
    pipe = clone(ctx.results["ensemble_pipe"]) if key == "vote" else tuned_pipeline(ctx, key)
    return key, pipe


def stage_diagnostics(ctx: Context) -> None:
    """Learning curve and shuffled-label control."""
    cfg, s = ctx.cfg, ctx.store
    X, y = ctx.train()
    key, pipe = primary_uncalibrated(ctx)
    lc = ctx.cache("learning_curve", lambda: learning_curve(pipe, X, y, cfg))  # PR-AUC vs training size
    lc.to_csv(cfg.table_dir / "F3_learning_curve.csv", index=False)
    plots.learning_curve(lc, ctx.fig("F17_learning_curve"))
    s.set("diag.lc_first", lc["val_mean"].iloc[0])
    s.set("diag.lc_last", lc["val_mean"].iloc[-1])
    s.set("diag.lc_gain_last_step", lc["val_mean"].iloc[-1] - lc["val_mean"].iloc[-2])
    s.set("diag.lc_train_last", lc["train_mean"].iloc[-1])
    s.set("diag.lc_sd_last", lc["val_sd"].iloc[-1])
    if len(lc) > 2:
        s.set("diag.lc_penultimate", lc["val_mean"].iloc[-2])
        s.set("diag.lc_penultimate_frac", lc["frac"].iloc[-2])
        s.set("diag.lc_first_frac", lc["frac"].iloc[0])
    shuf = ctx.cache("shuffled", lambda: features.shuffled_label_scores(pipe, X, y, cfg))  # shuffled labels
    real = ctx.results["tuned"][key].folds["pr_auc"].to_numpy()
    plots.shuffled_control(real, shuf, y.mean(), ctx.fig("F18_shuffled_label_control"))
    s.set("diag.shuffled_mean", shuf.mean())
    s.set("diag.shuffled_max", shuf.max())
    improvements(ctx, key, pipe)


def learning_curve(pipe, X, y, cfg: Config) -> pd.DataFrame:
    """Validation PR-AUC as the training fold is sub-sampled (stratified)."""
    from sklearn.model_selection import train_test_split

    rows = []
    for frac in cfg.learning_curve_fracs:
        val, trn = [], []
        for r in range(cfg.ablation_repeats):
            skf = StratifiedKFold(cfg.cv_folds, shuffle=True, random_state=cfg.seed + r)
            for tr, va in skf.split(X, y):
                if frac < 1:
                    tr, _ = train_test_split(tr, train_size=frac, stratify=y.iloc[tr], random_state=cfg.seed)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
                val.append(average_precision_score(y.iloc[va], model_scores(m, X.iloc[va])))
                trn.append(average_precision_score(y.iloc[tr], model_scores(m, X.iloc[tr])))
        rows.append(
            {
                "frac": frac,
                "n_train": int(len(X) * (cfg.cv_folds - 1) / cfg.cv_folds * frac),
                "val_mean": np.mean(val),
                "val_sd": np.std(val, ddof=1),
                "train_mean": np.mean(trn),
                "train_sd": np.std(trn, ddof=1),
            }
        )
    return pd.DataFrame(rows)


def improvements(ctx: Context, key: str, pipe) -> None:
    """Improvement prototypes on TRAIN CV only (not validated on the test set)."""
    from src.stats_tests import corrected_resampled_ttest

    cfg, s = ctx.cfg, ctx.store
    X, y = ctx.train()
    members = ctx.results["ensemble_members"]
    stack = StackingClassifier(
        [(n, tuned_pipeline(ctx, k)) for n, k in members.items()],
        final_estimator=LogisticRegression(max_iter=2000),
        cv=3,
        stack_method="predict_proba",
    )
    base_key = members["boost"] if key == "vote" else key
    base = tuned_pipeline(ctx, base_key)
    seeds = VotingClassifier(
        [(f"s{i}", clone(base).set_params(model__random_state=cfg.seed + i)) for i in range(5)], voting="soft"
    )
    eng = clone(base)
    eng.steps.insert(1, ("anomaly_count", AnomalyCount()))  # pipeline copy plus anomaly count
    base_label = FAMILIES[base_key].label
    # each prototype is compared with the model it modifies (paired folds)
    options = {
        "Stacking (LR meta-learner)": (stack, key, "Soft-voting ensemble"),
        f"Seed-averaged {base_label} (5 seeds)": (seeds, base_key, base_label),
        f"{base_label} + engineered anomaly count": (eng, base_key, base_label),
    }
    n = len(y)
    rows = []
    for i, (name, (est, ref_key, ref_label)) in enumerate(options.items()):
        res = ctx.cache(f"improve_{i}", lambda e=est: repeated_cv(e, X, y, cfg))
        a = res.folds["pr_auc"].to_numpy()
        ref = ctx.results["tuned"][ref_key].folds["pr_auc"].to_numpy()
        t, p = corrected_resampled_ttest(a, ref, int(n * 0.8), int(n * 0.2))
        rows.append(
            {
                "Option (train CV only)": name,
                "Compared with": ref_label,
                "CV PR-AUC": f"{a.mean():.3f} ± {a.std(ddof=1):.3f}",
                "Δ PR-AUC": signed(a.mean() - ref.mean()),
                "p (corrected)": f"{p:.3f}",
                "Status": "Not adopted; test set not used",
            }
        )
        s.set(f"improve.{i}.name", name)
        s.set(f"improve.{i}.ref", ref_label)
        s.set(f"improve.{i}.pr_auc", a.mean())
        s.set(f"improve.{i}.diff", a.mean() - ref.mean())
        s.set(f"improve.{i}.p", p)
    ctx.table(pd.DataFrame(rows), "T13_improvements", col_width_scale=0.85)


# =========================================================================== model card
def stage_card(ctx: Context) -> None:
    """Write docs/MODEL_CARD.md (Appendix L) from report_numbers.json."""
    from src.report_numbers import write_model_card

    write_model_card(ctx.store.values, ctx.cfg, ctx.cfg.root / "docs" / "MODEL_CARD.md")
    write_access_summary(ctx)


def write_access_summary(ctx: Context) -> None:
    """Readable digest of logs/test_access.log for Appendix C (timestamp, hash prefix, purpose)."""
    log = ctx.cfg.log_dir / "test_access.log"
    if not log.exists():
        return
    lines = []
    for row in log.read_text(encoding="utf-8").splitlines():
        stamp, digest, purpose = row.split("\t")
        lines.append(f"{stamp}  {digest.split('=')[1][:12]}  {purpose.split('=', 1)[1].split(' (')[0]}")
    n_scoring = sum("final_evaluation" in x for x in lines)
    ctx.store.set("test.n_scoring_accesses", n_scoring)
    ctx.store.set("test.n_readonly_accesses", len(lines) - n_scoring)
    (ctx.cfg.log_dir / "test_access_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
