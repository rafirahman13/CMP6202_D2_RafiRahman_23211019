"""Modelling stages: baselines, feature selection, ablation, tuning, nested CV and the freeze."""

from __future__ import annotations

import warnings
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import VotingClassifier

from src import evaluation as ev
from src import features, plots
from src.context import (
    BAGGING,
    BOOSTING,
    Context,
    best_of,
    label_of,
    mean_ci,
    tuned_pipeline,
)
from src.models import FAMILIES, TUNED_FAMILIES
from src.pipelines import describe_pipeline
from src.split import freeze_hash_path
from src.stats_tests import pairwise_model_tests
from src.tuning import _plain, nested_cv, repeated_cv, tune
from src.utils import file_sha256, save_json, signed, timer


# =========================================================================== modelling
def cv_table(results: dict, labels: dict) -> pd.DataFrame:
    """Format repeated-CV results as a table."""
    rows = []
    for k, res in results.items():
        f = res.folds
        rows.append(
            {
                "key": k,
                "Model": labels.get(k, k),
                "PR-AUC": f"{f['pr_auc'].mean():.3f} ± {f['pr_auc'].std(ddof=1):.3f}",
                "ROC-AUC": f"{f['roc_auc'].mean():.3f} ± {f['roc_auc'].std(ddof=1):.3f}",
                "Brier": f"{f['brier'].mean():.4f}" if "brier" in f else "n/a",
                "Fit s/fold": f"{f['fit_seconds'].mean():.2f}",
                "_pr": f["pr_auc"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("_pr", ascending=False)


def stage_baselines(ctx: Context) -> None:
    """Default-setting CV of every family and the no-skill baseline."""
    cfg = ctx.cfg
    X, y = ctx.train()

    def run():
        """Default-setting repeated CV for every family."""
        out = {}
        for k, fam in FAMILIES.items():
            with timer(ctx.log, f"baseline {k}"):
                out[k] = repeated_cv(fam.pipeline(cfg.seed), X, y, cfg, probabilistic=fam.probabilistic)
        return out

    res = ctx.cache("baselines", run)  # cached: reused while data and settings are unchanged
    ctx.results["baselines"] = res
    t = cv_table(res, {k: f.label for k, f in FAMILIES.items()})
    for _, r in t.iterrows():
        ctx.store.set(f"baseline.{r['key']}.pr_auc", r["_pr"])
    ctx.table(t.drop(columns=["key", "_pr"]), "D1_baseline_cv")


def stage_selection(ctx: Context) -> None:
    """Feature-selection study: k sweep, five selectors, PCA and stability."""
    cfg, s = ctx.cfg, ctx.store
    X, y = ctx.train()
    study = ctx.cache("selection_study", lambda: features.selection_study(X, y, cfg))
    stab, freq = ctx.cache(
        "selection_stability", lambda: features.selection_stability(X, y, cfg, cfg.k_features)
    )
    study.to_csv(cfg.table_dir / "G1_selection_study.csv", index=False)
    freq.to_csv(cfg.table_dir / "G2_selection_frequency.csv")
    plots.k_sweep(study, ctx.fig("F10_selection_k_sweep"))
    plots.stability(stab, freq, ctx.fig("F11_selection_stability"))
    for key in ("lr", "et"):
        d = study[study["model"] == key]
        best = d.loc[d["pr_auc_mean"].idxmax()]
        s.set(f"sel.{key}.all", d.loc[d["method"] == "all", "pr_auc_mean"].iloc[0])
        s.set(f"sel.{key}.pruned", d.loc[d["method"] == "corr_pruned", "pr_auc_mean"].iloc[0])
        s.set(f"sel.{key}.best", best["pr_auc_mean"])
        s.set(f"sel.{key}.best_method", f"{best['method']} (k={best['k']})")
        s.set(f"sel.{key}.pca_best", d.loc[d["method"] == "pca", "pr_auc_mean"].max())
        s.set(f"sel.{key}.perm", d.loc[d["method"] == "perm", "pr_auc_mean"].iloc[0])
    for _, r in stab.iterrows():
        s.set(f"stab.{r['method']}.jaccard", r["mean_jaccard"])
        s.set(f"stab.{r['method']}.n_always", int(r["n_always_selected"]))
    s.set("stab.n_features_all4_always", int((freq[["anova", "mi", "l1", "tree"]] == 1).all(axis=1).sum()))
    t = stab.copy()
    t.columns = ["Method", "Features kept", "Mean Jaccard", "Always selected"]
    t["Mean Jaccard"] = t["Mean Jaccard"].map(lambda v: f"{v:.3f}")
    ctx.table(t, "G3_stability_summary")
    selection_tests(ctx)


def _p_text(p: float) -> str:
    """p-value to three decimals, with '<0.001' instead of a misleading 0.000."""
    return "<0.001" if p < 0.0005 else f"{p:.3f}"


def paired_test_table(ctx: Context, variants: dict, prefix: str, name: str) -> pd.DataFrame:
    """Repeated 5x3 CV of each variant on the SAME folds; corrected t-test of each
    variant against the first (reference) one. Returns and stores the table."""
    from src.stats_tests import corrected_resampled_ttest

    cfg, s = ctx.cfg, ctx.store
    X, y = ctx.train()
    res = ctx.cache(name, lambda: {k: repeated_cv(p, X, y, cfg) for k, p in variants.items()})
    keys = list(variants)
    ref = res[keys[0]].folds["pr_auc"].to_numpy()  # the first variant is the reference
    n = len(y)
    rows = []
    for k in keys:
        a = res[k].folds["pr_auc"].to_numpy()
        t, pval = (
            corrected_resampled_ttest(a, ref, int(n * 0.8), int(n * 0.2)) if k != keys[0] else (0.0, 1.0)
        )
        slug = k.split(":")[0]
        s.set(f"{prefix}.{slug}.pr_auc", a.mean())
        s.set(f"{prefix}.{slug}.sd", a.std(ddof=1))
        s.set(f"{prefix}.{slug}.diff", a.mean() - ref.mean())
        s.set(f"{prefix}.{slug}.p", pval)
        rows.append(
            {
                "Variant": k.split(":", 1)[1].strip(),
                "CV PR-AUC (5×3)": f"{a.mean():.3f} ± {a.std(ddof=1):.3f}",
                "Δ vs reference": "reference" if k == keys[0] else signed(a.mean() - ref.mean()),
                "p (corrected)": "—" if k == keys[0] else f"{pval:.3f}",
            }
        )
    return pd.DataFrame(rows)


def selection_tests(ctx: Context) -> None:
    """RQ2 at a PRE-SET k (config.k_features = 30, fixed before any results) to avoid
    the optimism of quoting the best of many k values; paired corrected t-tests."""
    cfg = ctx.cfg
    k = cfg.k_features  # fixed before any results were seen (config.py)
    lr, et = FAMILIES["lr"], FAMILIES["et"]
    variants = {
        "lr_all: Logistic regression, all features (reference)": lr.pipeline(
            cfg.seed, prune=False, select=None
        ),
        f"lr_anova: Logistic regression, ANOVA k={k}": lr.pipeline(
            cfg.seed, prune=False, select="anova", k=k
        ),
        f"lr_mi: Logistic regression, mutual information k={k}": lr.pipeline(
            cfg.seed, prune=False, select="mi", k=k
        ),
        "lr_pruned: Logistic regression, |r|>0.95 pruning": lr.pipeline(cfg.seed, prune=True, select=None),
    }
    t1 = paired_test_table(ctx, variants, "seltest", "selection_tests_lr")
    variants = {
        "et_all: Extra trees, all features (reference)": et.pipeline(cfg.seed),
        f"et_anova: Extra trees, ANOVA k={k}": et.pipeline(cfg.seed, select="anova", k=k),
        "et_pruned: Extra trees, |r|>0.95 pruning": et.pipeline(cfg.seed, prune=True),
    }
    t2 = paired_test_table(ctx, variants, "seltest", "selection_tests_et")
    ctx.table(pd.concat([t1, t2], ignore_index=True), "G4_selection_tests")


def scale_repair_study(ctx: Context) -> None:
    """Can the mixed-scale data issue be corrected for the linear model? Four
    treatments of the default logistic-regression pipeline on the same folds."""
    from sklearn.preprocessing import QuantileTransformer

    from src.transformers import ScaleSplit

    cfg = ctx.cfg
    base = FAMILIES["lr"].pipeline(cfg.seed)
    split = FAMILIES["lr"].pipeline(cfg.seed)
    split.steps.insert(1, ("scale_split", ScaleSplit()))  # add scale-split step at position 1
    quant = FAMILIES["lr"].pipeline(cfg.seed, clip=False)  # no winsorising; the scaler is replaced below
    quant.set_params(
        scale=QuantileTransformer(
            n_quantiles=1000, output_distribution="normal", random_state=cfg.seed
        ).set_output(transform="pandas")
    )
    variants = {
        "winsor: Winsorise 1–99% + standardise (default, reference)": base,
        "none: No winsorising, standardise only": FAMILIES["lr"].pipeline(cfg.seed, clip=False),
        "split: Scale split (flag + in-scale fill) + winsorise": split,
        "quantile: Quantile (rank-to-normal) transform": quant,
    }
    ctx.table(paired_test_table(ctx, variants, "repair", "scale_repair"), "F4_scale_repair")


def stage_ablation(ctx: Context) -> None:
    """Ablation of outlier handling, pruning, selection and imbalance handling."""
    cfg, s = ctx.cfg, ctx.store
    X, y = ctx.train()
    abl = ctx.cache("ablation", lambda: features.ablation_grid(X, y, cfg))  # 60 configurations
    abl.to_csv(cfg.table_dir / "F1_ablation_grid.csv", index=False)
    me = features.main_effects(abl)  # mean PR-AUC per factor level and model
    me.to_csv(cfg.table_dir / "F2_ablation_main_effects.csv", index=False)
    plots.ablation_heatmap(abl, ctx.fig("F12_ablation_heatmap"))
    scale_repair_study(ctx)
    s.set("abl.n_configs", len(abl))
    best = abl.loc[abl["pr_auc_mean"].idxmax()]
    s.set("abl.best_pr_auc", best["pr_auc_mean"])
    s.set("abl.best_config", f"{best['model']}/{best['selection']}/{best['imbalance']}/{best['outlier']}")
    s.set("abl.worst_pr_auc", abl["pr_auc_mean"].min())
    for m in abl["model"].unique():
        d = abl[abl["model"] == m]
        s.set(f"abl.{m}.range", d["pr_auc_mean"].max() - d["pr_auc_mean"].min())
        for factor in ("selection", "imbalance", "outlier"):
            lv = d.groupby(factor)["pr_auc_mean"].mean()  # mean PR-AUC at each level of this factor
            s.set(f"abl.{m}.{factor}_spread", lv.max() - lv.min())
            for level, v in lv.items():
                s.set(f"abl.{m}.{factor}.{level}", v)


def stage_tuning(ctx: Context) -> None:
    """Randomised search per family and re-evaluation on new CV splits."""
    cfg = ctx.cfg
    X, y = ctx.train()

    def run_search():
        """Randomised search for each tuned family."""
        out = {}
        for k in TUNED_FAMILIES:
            fam = FAMILIES[k]
            with timer(ctx.log, f"search {k}"):
                srch = tune(fam.pipeline(cfg.seed), fam.space, X, y, cfg)  # randomised search, 5-fold
            out[k] = {
                "best_params": {p: _plain(v) for p, v in srch.best_params_.items()},
                "best_score": srch.best_score_,
                "best_estimator": clone(srch.best_estimator_),  # unfitted copy, refitted later in CV
                "cv_results": pd.DataFrame(srch.cv_results_)[
                    ["params", "mean_test_score", "std_test_score", "rank_test_score"]
                ],
                "refit_time": srch.refit_time_,
            }
        return out

    ctx.results["searches"] = ctx.cache("searches", run_search)

    def run_eval():
        """Re-evaluate each tuned pipeline on new CV splits."""
        out = {}
        for k in TUNED_FAMILIES:
            out[k] = repeated_cv(tuned_pipeline(ctx, k), X, y, cfg, probabilistic=FAMILIES[k].probabilistic)
        return out

    ctx.results["tuned"] = ctx.cache("tuned_cv", run_eval)
    tuning_summary(ctx)
    ensemble_cv(ctx)


def ensemble_cv(ctx: Context) -> None:
    """Soft-voting ensemble of the best linear, bagging and boosting pipelines."""
    cfg = ctx.cfg
    X, y = ctx.train()
    members = {"lr": "lr", "bag": best_of(ctx, BAGGING), "boost": best_of(ctx, BOOSTING)}
    ctx.results["ensemble_members"] = members
    vote = VotingClassifier([(n, tuned_pipeline(ctx, k)) for n, k in members.items()], voting="soft")
    ctx.results["ensemble_pipe"] = vote
    res = ctx.cache("ensemble_cv", lambda: repeated_cv(vote, X, y, cfg))
    ctx.results["tuned"]["vote"] = res
    ctx.store.set("tune.ensemble_members", ", ".join(FAMILIES[k].label for k in members.values()))
    m, c = mean_ci(res.folds["pr_auc"])
    ctx.store.set("tune.vote.pr_auc", m)
    ctx.store.set("tune.vote.pr_auc_ci", c)
    ctx.store.set("tune.vote.roc_auc", res.folds["roc_auc"].mean())
    ctx.store.set("tune.vote.sd", res.folds["pr_auc"].std(ddof=1))
    ctx.store.set("tune.vote.min", res.folds["pr_auc"].min())
    ctx.store.set("tune.vote.brier", res.folds["brier"].mean(), 5)


def tuning_summary(ctx: Context) -> None:
    """Tuned-versus-default comparison and statistical tests."""
    s = ctx.store
    base, tuned = ctx.results["baselines"], ctx.results["tuned"]
    rows = []
    for k in TUNED_FAMILIES:
        bm, bc = mean_ci(base[k].folds["pr_auc"])  # mean and 95% interval over the CV folds
        tm, tc = mean_ci(tuned[k].folds["pr_auc"])
        rows.append(
            {
                "key": k,
                "label": FAMILIES[k].label,
                "baseline_mean": bm,
                "baseline_ci": bc,
                "tuned_mean": tm,
                "tuned_ci": tc,
                "base_rate": s.get("eda.base_rate"),
                "search_cv": ctx.results["searches"][k]["best_score"],
            }
        )
        s.set(f"tune.{k}.pr_auc", tm)
        s.set(f"tune.{k}.pr_auc_ci", tc)
        s.set(f"tune.{k}.sd", tuned[k].folds["pr_auc"].std(ddof=1))
        s.set(f"tune.{k}.min", tuned[k].folds["pr_auc"].min())
        s.set(f"tune.{k}.roc_auc", tuned[k].folds["roc_auc"].mean())
        s.set(f"tune.{k}.gain", tm - bm)
        s.set(f"tune.{k}.search_best", ctx.results["searches"][k]["best_score"])
    summ = pd.DataFrame(rows)
    ctx.results["tuning_summary"] = summ
    plots.model_comparison(summ, ctx.fig("F07_model_comparison"))
    sp = pd.DataFrame(
        [
            {
                "Model": FAMILIES[k].label,
                "Best parameters (randomised search, 5-fold, PR-AUC)": "; ".join(
                    f"{p.replace('model__', '')}={_short(v)}"
                    for p, v in ctx.results["searches"][k]["best_params"].items()
                ),
            }
            for k in TUNED_FAMILIES
        ]
    )
    ctx.table(sp, "D3_best_params", png=False)
    spaces = pd.DataFrame(
        [
            {
                "Model": FAMILIES[k].label,
                "Search space": "; ".join(
                    f"{p.replace('model__', '')}: {_space(v)}" for p, v in FAMILIES[k].space.items()
                ),
            }
            for k in TUNED_FAMILIES
        ]
    )
    ctx.table(spaces, "D2_search_spaces", png=False)


def _short(v) -> str:
    """Compact text for a search-space bound."""
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def _space(v) -> str:
    """Describe a search space as a set of values or a distribution with its support."""
    if isinstance(v, list):
        return "{" + ", ".join(map(str, v)) + "}"
    name = getattr(v, "dist", None)
    if name is not None:
        a, b = v.support()
        return f"{name.name}({_short(float(a))}, {_short(float(b))})"
    return str(v)


def stage_nested(ctx: Context) -> None:
    """Nested CV for the three finalist families (selection-optimism check)."""
    cfg, s = ctx.cfg, ctx.store
    X, y = ctx.train()
    fams = list(dict.fromkeys(ctx.results["ensemble_members"].values()))  # unique families, order kept

    def run():
        """Nested CV for the selected families."""
        return {k: nested_cv(FAMILIES[k].pipeline(cfg.seed), FAMILIES[k].space, X, y, cfg) for k in fams}

    nested = ctx.cache("nested", run)
    ctx.results["nested"] = nested
    rows = []
    for k, df in nested.items():
        m, sd = df["pr_auc"].mean(), df["pr_auc"].std(ddof=1)
        srch = ctx.results["searches"][k]["best_score"]
        rows.append({"label": FAMILIES[k].label, "search_cv": srch, "nested_mean": m, "nested_sd": sd})
        s.set(f"nested.{k}.pr_auc", m)
        s.set(f"nested.{k}.sd", sd)
        s.set(f"nested.{k}.optimism", srch - m)  # how much the search score overstates the nested estimate
        df.assign(best_params=df["best_params"].astype(str)).to_csv(
            cfg.table_dir / f"E3_nested_{k}.csv", index=False
        )
    plots.nested_gap(pd.DataFrame(rows), ctx.fig("E1_nested_vs_search"))


# =========================================================================== finalise (freeze)
def finalists(ctx: Context) -> dict:
    """At most four frozen candidates: best linear, bagging, boosting, and their soft vote."""
    m = ctx.results["ensemble_members"]
    out = {k: tuned_pipeline(ctx, k) for k in dict.fromkeys(m.values())}
    out["vote"] = clone(ctx.results["ensemble_pipe"])
    assert len(out) <= ctx.cfg.max_finalists
    return out


def compare_models(ctx: Context) -> pd.DataFrame:
    """Corrected resampled t-tests of every tuned model against the best one."""
    cfg = ctx.cfg
    n = len(ctx.train()[1])
    tuned = ctx.results["tuned"]
    folds = pd.DataFrame({k: r.folds["pr_auc"].to_numpy() for k, r in tuned.items()})
    ref = folds.mean().idxmax()  # reference: the model with the best mean fold PR-AUC
    tests = pairwise_model_tests(
        folds, ref, n_train=int(n * (cfg.cv_folds - 1) / cfg.cv_folds), n_test=int(n / cfg.cv_folds)
    )
    tests["comparison"] = tests["comparison"].map(lambda c: " vs ".join(label_of(p) for p in c.split(" vs ")))
    tests.to_csv(cfg.table_dir / "E2_model_tests_raw.csv", index=False)
    pretty = pd.DataFrame(
        {
            "Comparison (best vs other)": tests["comparison"],
            "Mean ΔPR-AUC": tests["mean_diff"].map("{:.3f}".format),
            "t (corrected)": tests["t_corrected"].map("{:.2f}".format),
            "p (corrected)": tests["p_corrected"].map(_p_text),
            "p (Holm)": tests["p_corrected_holm"].map(_p_text),
            "p (Wilcoxon)": tests["p_wilcoxon"].map(_p_text),
            "Cohen's dz": tests["cohens_dz"].map("{:.2f}".format),
        }
    )
    ctx.table(pretty, "E2_model_tests", png=False)
    for _, r in tests.iterrows():
        key = r["comparison"].split(" vs ")[1]
        ctx.store.set(f"ttest.{key}.p", r["p_corrected"])
        ctx.store.set(f"ttest.{key}.p_holm", r["p_corrected_holm"])
        ctx.store.set(f"ttest.{key}.dz", r["cohens_dz"])
        ctx.store.set(f"ttest.{key}.diff", r["mean_diff"])
    ctx.store.set("ttest.reference", label_of(ref))
    ctx.store.set("ttest.n_sig_holm", int((tests["p_corrected_holm"] < 0.05).sum()))
    ctx.store.set("ttest.n_sig_uncorrected", int((tests["p_corrected"] < 0.05).sum()))
    return tests


def calibration_choice(ctx: Context, key: str, pipe) -> tuple[str, dict]:
    """Pre-registered rule: adopt the calibration method with the lowest CV
    Brier score unless it lowers mean PR-AUC by more than 0.01."""
    cfg = ctx.cfg
    X, y = ctx.train()
    res = {"none": ctx.results["tuned"][key]}
    for method in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(clone(pipe), method=method, cv=cfg.inner_folds)
        res[method] = ctx.cache(f"calib_{key}_{method}", lambda c=cal: repeated_cv(c, X, y, cfg))
    base_pr = res["none"].summary()[0]
    ok = {m: r for m, r in res.items() if r.summary()[0] >= base_pr - 0.01}
    chosen = min(ok, key=lambda m: ok[m].folds["brier"].mean())
    for m, r in res.items():
        ctx.store.set(f"calib.{m}.brier", r.folds["brier"].mean(), 5)
        ctx.store.set(f"calib.{m}.pr_auc", r.summary()[0])
        ctx.store.set(f"calib.{m}.brier_skill", ev.brier_skill(y.to_numpy(), r.oof_mean))
    ctx.store.set("calib.chosen", chosen)
    return chosen, res


def stage_finalise(ctx: Context) -> None:
    """Compare finalists, calibrate them and freeze thresholds and configuration."""
    cfg, s = ctx.cfg, ctx.store
    X, y = ctx.train()
    compare_models(ctx)
    fin = finalists(ctx)
    tuned = ctx.results["tuned"]
    primary = max(fin, key=lambda k: tuned[k].summary()[0])  # pre-specified rule: highest mean CV PR-AUC
    s.set("final.primary", label_of(primary))
    s.set("final.primary_key", primary)
    s.set("final.finalists", ", ".join(label_of(k) for k in fin))
    chosen, cal_res = calibration_choice(ctx, primary, fin[primary])
    curves = {}
    for m, r in cal_res.items():
        mp, fp = calibration_curve(y, np.clip(r.oof_mean, 0, 1), n_bins=10, strategy="quantile")
        curves[{"none": "Uncalibrated", "sigmoid": "Platt (sigmoid)", "isotonic": "Isotonic"}[m]] = (
            mp,
            fp,
            r.oof_mean,
            r.folds["brier"].mean(),
        )
    plots.reliability(curves, ctx.fig("F13_calibration_oof"))
    if chosen != "none":
        fin[primary] = CalibratedClassifierCV(fin[primary], method=chosen, cv=cfg.inner_folds)
    oof = {k: (cal_res[chosen] if k == primary else tuned[k]).oof_mean for k in fin}
    ctx.results["oof"] = oof
    thresholds = {k: {r: ev.optimal_threshold(y.to_numpy(), oof[k], r) for r in cfg.cost_ratios} for k in fin}
    f2_thr = {k: ev.fbeta_threshold(y.to_numpy(), oof[k]) for k in fin}
    oof_cost_outputs(ctx, primary, oof[primary], thresholds[primary])
    if cfg.final_config_path.exists() and not ctx.recompute:  # an existing freeze is kept unless --recompute
        ctx.log.info("configuration already frozen; not re-freezing (use --recompute to redo)")
        return
    freeze(ctx, fin, primary, chosen, thresholds, f2_thr)


def oof_cost_outputs(ctx: Context, key: str, oof: np.ndarray, thr: dict) -> None:
    """Out-of-fold cost curves and scenario tables."""
    cfg, s = ctx.cfg, ctx.store
    y = ctx.train()[1].to_numpy()
    curves = {r: ev.cost_curve(y, oof, r) for r in cfg.cost_ratios}
    plots.cost_curves(curves, thr, ctx.fig("F14_cost_curves_oof"))
    rows = []
    for r in cfg.cost_ratios:
        m = ev.threshold_metrics(y, oof, thr[r])
        cost = ev.expected_cost(y, oof, thr[r], r)
        rows.append({"ratio": r, **m, "cost": cost, "cost_allneg": r * y.mean() * 1000})
        s.set(f"oof.r{r}.threshold", thr[r], 4)
        s.set(f"oof.r{r}.recall", m["recall"])
        s.set(f"oof.r{r}.precision", m["precision"])
        s.set(f"oof.r{r}.alerts", m["alerts_per_1000"], 1)
        s.set(f"oof.r{r}.cost", cost, 1)
    pd.DataFrame(rows).to_csv(cfg.table_dir / "J1_oof_cost_scenarios.csv", index=False)
    flat = ev.cost_curve(y, oof, cfg.primary_cost_ratio)[1]
    s.set("oof.cost_range_primary_ratio", float(np.nanmax(flat) - np.nanmin(flat)), 1)


def freeze(ctx: Context, fin: dict, primary: str, calib: str, thr: dict, f2_thr: dict) -> None:
    """Fit finalists on the full training set, save them, then write and hash
    final_config.json. Only after this can src.split.load_test open the test set."""
    cfg = ctx.cfg
    X, y = ctx.train()
    models = {}
    for k, pipe in fin.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = clone(pipe).fit(X, y)  # final fit on the full training set
        path = cfg.model_dir / f"{k}.joblib"
        joblib.dump(fitted, path, compress=3)  # saved model; its SHA-256 goes into the configuration
        models[k] = {
            "label": label_of(k),
            "file": path.name,
            "sha256": file_sha256(path),
            "pipeline": describe_pipeline(pipe) if hasattr(pipe, "steps") else type(pipe).__name__,
            "calibration": calib if k == primary else "none",
            "thresholds_by_cost_ratio": {str(r): t for r, t in thr[k].items()},
            "f2_threshold": f2_thr[k],
            "cv_pr_auc": ctx.results["tuned"][k].summary()[0],
        }
        if k in ctx.results["searches"]:
            models[k]["best_params"] = ctx.results["searches"][k]["best_params"]
    conf = {
        "frozen_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": cfg.seed,
        "raw_data_sha256": file_sha256(cfg.raw_csv),
        "train_sha256": file_sha256(cfg.processed_dir / "02_train.csv"),
        "primary_model": primary,
        "primary_cost_ratio": cfg.primary_cost_ratio,
        "selection_rule": "highest mean repeated 5x3 CV PR-AUC among finalists",
        "finalists": models,
    }
    save_json(conf, cfg.final_config_path)  # writes the frozen configuration
    digest = file_sha256(cfg.final_config_path)  # load_test compares the file with this recorded hash
    freeze_hash_path(cfg).write_text(f"{digest}  final_config.json\n", encoding="utf-8")
    ctx.store.set("final.config_sha256", digest)
    ctx.store.set("final.frozen_utc", conf["frozen_utc"])
    ctx.log.info("configuration frozen: %s", digest[:12])
