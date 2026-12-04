"""Supplementary figures built only from saved tables, caches, training data and saved predictions.

Nothing here fits a model or reads the locked test file: the test-set figures use
``outputs/tables/test_predictions.csv`` (written once by the scoring stage).
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import evaluation as ev
from src.plots import (
    BLUE,
    GREY,
    LGREY,
    MID,
    NAVY,
    PALE,
    SEQUENTIAL,
    SKY,
    TEXT,
    save_fig,
    shorten,
)


def _pm(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Split strings such as '0.432 ± 0.092' into mean and SD."""
    parts = s.astype(str).str.split("±", expand=True)
    return parts[0].astype(float), parts[1].astype(float)


def _first_float(s: pd.Series) -> pd.Series:
    """Extract the first number from each string, e.g. "0.40 [0.3, 0.5]" gives 0.40."""
    return s.astype(str).str.extract(r"(-?\d+\.?\d*)")[0].astype(float)


# ------------------------------------------------------------------ main report
def leakage_redundancy(eff: pd.DataFrame, corr_abs: np.ndarray, path: Path) -> Path:
    """(a) ranked |Cliff's δ| of every feature; (b) distribution of pairwise |r|."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    d = np.sort(eff["abs_delta"].to_numpy())[::-1]
    ax.bar(np.arange(1, len(d) + 1), d, color=BLUE, width=0.85)
    ax.bar(1, d[0], color=NAVY, width=0.85)
    ax.axhline(1.0, color=NAVY, ls="--", lw=1)
    ax.text(len(d), 1.02, "perfect separation (δ = 1)", ha="right", va="bottom", fontsize=7, color=NAVY)
    ax.annotate(
        f"max {d[0]:.2f}",
        (1, d[0]),
        (12, d[0] + 0.08),
        fontsize=7,
        arrowprops={"arrowstyle": "-", "color": GREY},
    )
    ax.set_ylim(0, 1.18)
    ax.set_xlabel("Features, ranked")
    ax.set_ylabel("|Cliff's δ|")
    ax.set_title("(a) Class separation per feature", loc="left")
    ax = axes[1]
    ax.hist(corr_abs, bins=np.linspace(0, 1, 26), color=MID, edgecolor="white")
    ax.axvline(0.95, color=NAVY, ls="--", lw=1)
    n = int((corr_abs > 0.95).sum())
    ax.text(
        0.94, ax.get_ylim()[1] * 0.92, f"{n} pairs\nabove 0.95", ha="right", va="top", fontsize=7, color=NAVY
    )
    ax.set_yscale("log")
    ax.set_xlabel("|Pearson r| between feature pairs")
    ax.set_ylabel("Number of pairs (log)")
    ax.set_title("(b) Pairwise correlation", loc="left")
    fig.tight_layout()
    return save_fig(fig, path)


def roc_vs_pr(d1: pd.DataFrame, base_rate: float, path: Path) -> Path:
    """Default-setting ROC-AUC and PR-AUC side by side for every family (training CV)."""
    d = d1[~d1["Model"].str.contains("Dummy")].copy()
    d["pr"], _ = _pm(d["PR-AUC"])
    d["roc"], _ = _pm(d["ROC-AUC"])
    d = d.sort_values("pr")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.hlines(y, d["pr"], d["roc"], color=LGREY, lw=2, zorder=1)
    ax.scatter(d["roc"], y, color=MID, s=34, zorder=2, label="ROC-AUC")
    ax.scatter(d["pr"], y, color=NAVY, s=34, zorder=2, label="PR-AUC")
    ax.axvline(base_rate, color=NAVY, ls=":", lw=1)
    ax.axvline(0.5, color=MID, ls=":", lw=1)
    ax.text(base_rate + 0.01, len(d) - 0.35, f"PR no-skill {base_rate:.3f}", fontsize=7, color=NAVY, va="top")
    ax.text(0.51, -0.8, "ROC no-skill 0.5", fontsize=7, color=BLUE, va="bottom")
    ax.set_yticks(y, d["Model"])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.9, len(d) - 0.2)
    ax.set_xlabel("Score (repeated 5×3 CV on the training set)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.grid(axis="y", visible=False)
    return save_fig(fig, path)


def alert_composition(pred: pd.DataFrame, thresholds: dict[str, float], path: Path) -> Path:
    """Per 1,000 test firms: failures caught, false alarms and failures missed at each cost ratio."""
    n = len(pred)
    scale = 1000 / n
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    labels = list(thresholds)
    for i, lab in enumerate(labels):
        thr = thresholds[lab]
        flag = pred["vote"] >= thr
        tp = int((flag & (pred["y"] == 1)).sum()) * scale
        fp = int((flag & (pred["y"] == 0)).sum()) * scale
        fn = int((~flag & (pred["y"] == 1)).sum()) * scale
        ax.bar(i, tp, color=NAVY, width=0.55, label="Failures caught" if i == 0 else None)
        ax.bar(i, fp, bottom=tp, color=SKY, width=0.55, label="False alarms" if i == 0 else None)
        ax.text(
            i,
            tp + fp + 2,
            f"{tp + fp:.0f} alerts\n{fn:.0f} failures missed",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
        ax.text(i, tp / 2, f"{tp:.0f}", ha="center", va="center", color="white", fontsize=7.5)
    ax.set_xticks(range(len(labels)), [f"{lab}" for lab in labels])
    ax.set_xlabel("Cost ratio (missed failure : false alarm)")
    ax.set_ylabel("Firms per 1,000 test firms")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    return save_fig(fig, path)


def cost_summary(t10: pd.DataFrame, path: Path) -> Path:
    """Expected cost per 1,000 test firms: the model against flagging nobody."""
    rows = []
    for _, r in t10.iterrows():
        nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", r["Cost /1,000 [95% CI]"])]
        rows.append((r["FN:FP cost"], nums[0], nums[1], nums[2], float(r["Cost if flag none"])))
    d = pd.DataFrame(rows, columns=["r", "cost", "lo", "hi", "none"])
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    w = 0.36
    ax.bar(x - w / 2, d["none"], w, color=SKY, label="Flag nobody")
    ax.bar(x + w / 2, d["cost"], w, color=NAVY, label="Model at the cost-optimal threshold")
    ax.errorbar(
        x + w / 2,
        d["cost"],
        yerr=[d["cost"] - d["lo"], d["hi"] - d["cost"]],
        fmt="none",
        ecolor=TEXT,
        capsize=3,
        lw=1,
    )
    for xi, c, hi, nn in zip(x, d["cost"], d["hi"], d["none"], strict=False):
        ax.text(xi + w / 2, hi + 12, f"−{(1 - c / nn):.0%}", ha="center", fontsize=7.5, color=NAVY)
    ax.set_xticks(x, d["r"])
    ax.set_xlabel("Cost ratio (missed failure : false alarm)")
    ax.set_ylabel("Expected cost per 1,000 firms\n(units of one false alarm)")
    ax.set_ylim(0, d["none"].max() * 1.12)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    return save_fig(fig, path)


# -------------------------------------------------------------------- appendix A
def unique_values(dd: pd.DataFrame, path: Path) -> Path:
    """Distinct-value counts per feature."""
    d = dd.sort_values("n_unique").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    low = d["n_unique"] <= 2
    ax.scatter(d.index[~low], d.loc[~low, "n_unique"], color=BLUE, s=12, label="Continuous ratios")
    ax.scatter(
        d.index[low], d.loc[low, "n_unique"], color=NAVY, s=40, marker="D", label="Constant or binary flag"
    )
    for i in d.index[low]:
        ax.annotate(
            shorten(d.loc[i, "feature"], 26),
            (i, d.loc[i, "n_unique"]),
            (i + 4, d.loc[i, "n_unique"] * 2.6),
            fontsize=7,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Features, sorted by number of distinct values")
    ax.set_ylabel("Distinct values (log)")
    ax.legend(frameon=False, loc="lower right")
    return save_fig(fig, path)


def range_overview(dd: pd.DataFrame, path: Path) -> Path:
    """Feature value ranges on a log scale, flagging scale anomalies."""
    d = dd.sort_values("max").reset_index(drop=True)
    big = d["max"] > 1.0
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.scatter(
        d.index[~big], d.loc[~big, "max"].clip(lower=1e-3), color=BLUE, s=12, label="Maximum within [0, 1]"
    )
    ax.scatter(
        d.index[big],
        d.loc[big, "max"],
        color=NAVY,
        s=22,
        label=f"Maximum above 1 ({int(big.sum())} features)",
    )
    ax.axhline(1.0, color=GREY, ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Features, sorted by maximum value")
    ax.set_ylabel("Maximum value (log)")
    ax.legend(frameon=False, loc="upper left")
    return save_fig(fig, path)


# -------------------------------------------------------------------- appendix B
def volcano(eff: pd.DataFrame, path: Path) -> Path:
    """Cliff's delta against Holm-adjusted significance."""
    y = -np.log10(eff["p_holm"].clip(lower=1e-300))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    sig = eff["p_holm"] < 0.05
    ax.scatter(eff.loc[~sig, "cliffs_delta"], y[~sig], color=LGREY, s=16, label="Holm p ≥ 0.05")
    ax.scatter(eff.loc[sig, "cliffs_delta"], y[sig], color=BLUE, s=16, label="Holm p < 0.05")
    for v in (-0.474, 0.474):
        ax.axvline(v, color=GREY, ls=":", lw=0.8)
    ax.axhline(-np.log10(0.05), color=GREY, ls="--", lw=0.8)
    ax.text(
        0.48,
        ax.get_ylim()[1] * 0.97,
        "dotted lines: large effect |δ| ≥ 0.474",
        fontsize=7,
        color=GREY,
        va="top",
    )
    top = eff.iloc[0]
    ax.annotate(
        shorten(top["feature"], 30),
        (top["cliffs_delta"], -np.log10(max(top["p_holm"], 1e-300))),
        (8, -2),
        textcoords="offset points",
        fontsize=7,
        va="top",
    )
    ax.set_xlabel("Cliff's δ (negative: lower in bankrupt firms)")
    ax.set_ylabel("−log10 Holm-adjusted p")
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.88))
    return save_fig(fig, path)


def pca_scree(var_ratio: np.ndarray, path: Path) -> Path:
    """Variance explained by each principal component."""
    cum = np.cumsum(var_ratio)
    k90, k95 = int(np.searchsorted(cum, 0.90) + 1), int(np.searchsorted(cum, 0.95) + 1)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.bar(np.arange(1, len(var_ratio) + 1), var_ratio, color=SKY, label="Per component")
    ax.plot(np.arange(1, len(cum) + 1), cum, color=NAVY, lw=2, label="Cumulative")
    for k, lab in ((k90, "90%"), (k95, "95%")):
        ax.axvline(k, color=GREY, ls=":", lw=0.8)
        ax.text(k + 0.6, 0.45 if lab == "90%" else 0.3, f"{k} components\nfor {lab}", fontsize=7)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Share of variance")
    ax.set_ylim(0, 1.03)
    ax.legend(frameon=False, loc="center right")
    return save_fig(fig, path)


# -------------------------------------------------------------------- appendix C
def access_timeline(log_path: Path, path: Path) -> Path:
    """Test-file accesses over time from the access log."""
    rows = [ln.rstrip("\n").split("\t") for ln in log_path.read_text().splitlines() if ln.strip()]
    ts = pd.to_datetime([r[0] for r in rows], utc=True)
    scoring = np.array(["final_evaluation" in r[2] for r in rows])
    order = np.argsort(ts.values)
    ts, scoring = ts[order], scoring[order]
    hours = (ts - ts[0]).total_seconds() / 3600
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.step(hours, np.cumsum(scoring), where="post", color=NAVY, lw=2, label="Scoring (final evaluation)")
    ax.step(
        hours, np.cumsum(~scoring), where="post", color=MID, lw=2, label="Read-only (explanations, errors)"
    )
    ax.axvline(0, color=GREY, ls="--", lw=0.8)
    ax.text(0.2, ax.get_ylim()[1] * 0.97, "first access\n(after the freeze)", fontsize=7, va="top")
    ax.set_xlabel("Hours since the first test access")
    ax.set_ylabel("Cumulative test-file accesses")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.3))
    return save_fig(fig, path)


def tests_by_area(pytest_log: Path, path: Path) -> Path:
    """Unit tests grouped by area, from the pytest log."""
    names = {
        "test_metrics": "Metrics and statistics",
        "test_no_leakage": "Leakage and test lock",
        "test_reproducibility": "Reproducibility",
        "test_split": "Split",
        "test_transformers": "Pipeline steps",
    }
    counts: dict[str, int] = {v: 0 for v in names.values()}
    for ln in pytest_log.read_text().splitlines():
        m = re.match(r"tests/(test_\w+)\.py::\S+ PASSED", ln)
        if m and m.group(1) in names:
            counts[names[m.group(1)]] += 1
    s = pd.Series(counts).sort_values()
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    ax.barh(s.index, s.values, color=BLUE)
    for i, v in enumerate(s.values):
        ax.text(v + 0.1, i, str(v), va="center", fontsize=8)
    ax.set_xlabel(f"Unit tests passed ({int(s.sum())} in total)")
    ax.set_xlim(0, s.max() + 1)
    ax.grid(axis="y", visible=False)
    return save_fig(fig, path)


# -------------------------------------------------------------------- appendix D
def time_vs_pr(d1: pd.DataFrame, path: Path) -> Path:
    """Fit time against PR-AUC for each model family."""
    d = d1[~d1["Model"].str.contains("Dummy")].copy()
    d["pr"], _ = _pm(d["PR-AUC"])
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.scatter(d["Fit s/fold"], d["pr"], color=NAVY, s=36)
    offs = {
        "Extra trees": (-6, -12),
        "XGBoost": (6, -4),
        "LightGBM": (6, 3),
        "k-nearest neighbours": (0, -14),
        "SVM (RBF)": (8, 3),
    }
    for _, r in d.iterrows():
        ha = {"Extra trees": "right", "k-nearest neighbours": "center"}.get(r["Model"], "left")
        ax.annotate(
            r["Model"],
            (r["Fit s/fold"], r["pr"]),
            textcoords="offset points",
            xytext=offs.get(r["Model"], (6, 2)),
            fontsize=7,
            ha=ha,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Training time per fold (seconds, log)")
    ax.set_ylabel("Default PR-AUC (5×3 CV)")
    ax.set_xlim(0.05, 20)
    ax.set_ylim(0.222, 0.445)
    return save_fig(fig, path)


def search_scores(searches: dict, labels: dict[str, str], path: Path) -> Path:
    """Distribution of random-search scores per family."""
    order = sorted(searches, key=lambda k: searches[k]["best_score"])
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    rng = np.random.default_rng(0)
    for i, k in enumerate(order):
        sc = np.asarray(searches[k]["cv_results"]["mean_test_score"], dtype=float)
        ax.scatter(sc, i + rng.uniform(-0.18, 0.18, len(sc)), color=SKY, s=14, zorder=2)
        ax.scatter(sc.max(), i, color=NAVY, s=40, zorder=3)
    ax.set_yticks(range(len(order)), [labels.get(k, k) for k in order])
    ax.set_xlabel("Mean inner-CV PR-AUC of each of the 20 candidates (best in navy)")
    ax.grid(axis="y", visible=False)
    return save_fig(fig, path)


# -------------------------------------------------------------------- appendix E
def advantage_over_models(tests: pd.DataFrame, path: Path) -> Path:
    """Best model's PR-AUC advantage over each other model."""
    d = tests.copy()
    d["other"] = d["comparison"].str.split(" vs ").str[1]
    d = d.sort_values("mean_diff")
    y = np.arange(len(d))
    sig = d["p_corrected_holm"] < 0.05
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.hlines(y, 0, d["mean_diff"], color=LGREY, lw=2)
    ax.scatter(
        d.loc[~sig, "mean_diff"],
        y[~sig.to_numpy()],
        s=40,
        facecolor="white",
        edgecolor=NAVY,
        zorder=3,
        label="Holm p ≥ 0.05",
    )
    ax.scatter(d.loc[sig, "mean_diff"], y[sig.to_numpy()], s=40, color=NAVY, zorder=3, label="Holm p < 0.05")
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(y, d["other"])
    ax.set_xlabel("Mean PR-AUC advantage of the soft-voting ensemble (15 paired folds)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    return save_fig(fig, path)


def cv_vs_test(e4: pd.DataFrame, path: Path) -> Path:
    """Cross-validated versus test PR-AUC per model."""
    d = e4.sort_values("Test PR-AUC").reset_index(drop=True)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.hlines(y, d["CV PR-AUC"], d["Test PR-AUC"], color=LGREY, lw=2)
    ax.scatter(d["CV PR-AUC"], y, color=MID, s=40, zorder=3, label="Cross-validation (training set)")
    ax.scatter(d["Test PR-AUC"], y, color=NAVY, s=40, zorder=3, label="Test set")
    ax.set_yticks(y, d["Model"])
    ax.set_xlabel("PR-AUC")
    ax.set_xlim(0.3, 0.6)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    return save_fig(fig, path)


# -------------------------------------------------------------------- appendix F
def ablation_main_effects(me: pd.DataFrame, path: Path) -> Path:
    """Main effect of each ablation factor."""
    names = {"hgb": "Hist. gradient boosting", "lr": "Logistic regression", "rf": "Random forest"}
    cols = {"hgb": NAVY, "lr": MID, "rf": GREY}
    factors = [
        ("imbalance", "Imbalance handling"),
        ("outlier", "Outliers"),
        ("selection", "Feature selection"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7), sharey=True, gridspec_kw={"width_ratios": [2, 2, 5]})
    for ax, (f, title) in zip(axes, factors, strict=False):
        sub = me[me["factor"] == f]
        levels = list(dict.fromkeys(sub["level"]))
        for m in names:
            s = sub[sub["model"] == m].set_index("level").loc[levels]
            ax.scatter(
                np.arange(len(levels)) + {"hgb": -0.12, "lr": 0, "rf": 0.12}[m],
                s["pr_auc_mean"],
                color=cols[m],
                label=names[m],
                s=30,
            )
        ax.set_xticks(range(len(levels)), levels, rotation=30, ha="right", fontsize=7)
        ax.set_xlim(-0.5, len(levels) - 0.5)
        ax.set_title(title, fontsize=8, loc="left")
    axes[0].set_ylabel("Mean PR-AUC (5×2 CV)")
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, frameon=False, fontsize=7.5, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save_fig(fig, path)


def scale_repair(f4: pd.DataFrame, path: Path) -> Path:
    """PR-AUC of each mixed-scale correction for logistic regression."""
    m, sd = _pm(f4["CV PR-AUC (5×3)"])
    d = pd.DataFrame(
        {
            "v": f4["Variant"].str.replace(r" \(default, reference\)", "", regex=True),
            "m": m,
            "sd": sd,
            "ref": f4["Δ vs reference"] == "reference",
        }
    )
    d = d.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.errorbar(d["m"], d.index, xerr=d["sd"], fmt="none", ecolor=LGREY, capsize=3, lw=1.5, zorder=1)
    ax.scatter(d["m"], d.index, color=[NAVY if r else MID for r in d["ref"]], s=46, zorder=3)
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_yticks(d.index, [shorten(v, 52) for v in d["v"]])
    ax.set_xlabel("Logistic-regression PR-AUC (mean ± SD, 5×3 CV); default in navy")
    ax.grid(axis="y", visible=False)
    return save_fig(fig, path)


# -------------------------------------------------------------------- appendix G
def selection_forest(g4: pd.DataFrame, path: Path) -> Path:
    """Forest plot of paired PR-AUC differences from feature selection."""
    d = g4[g4["Δ vs reference"] != "reference"].copy()
    d["delta"] = d["Δ vs reference"].str.replace("−", "-").astype(float)
    d["p"] = pd.to_numeric(d["p (corrected)"], errors="coerce")
    d = d.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.hlines(d.index, 0, d["delta"], color=LGREY, lw=2)
    ax.scatter(d["delta"], d.index, color=[NAVY if p < 0.05 else MID for p in d["p"]], s=40, zorder=3)
    for i, r in d.iterrows():
        right = r["delta"] >= 0
        ax.text(
            r["delta"] + (0.0015 if right else -0.0015),
            i,
            f"p = {r['p']:.3f}",
            fontsize=7,
            va="center",
            ha="left" if right else "right",
        )
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlim(-0.045, 0.06)
    ax.set_yticks(d.index, d["Variant"], fontsize=7.5)
    ax.set_xlabel("Change in CV PR-AUC against all features (corrected t-test p shown)")
    ax.grid(axis="y", visible=False)
    return save_fig(fig, path)


def selector_overlap(freq: pd.DataFrame, path: Path, cut: float = 0.5) -> Path:
    """Overlap of features chosen by the different selectors."""
    labels = {
        "anova": "ANOVA",
        "mi": "Mutual info.",
        "l1": "L1",
        "tree": "Tree",
        "corr_pruned": "|r| pruning",
    }
    cols = list(labels)
    sets = {c: set(freq.index[freq[c] >= cut]) for c in cols}
    m = np.array([[len(sets[a] & sets[b]) / max(len(sets[a] | sets[b]), 1) for b in cols] for a in cols])
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    im = ax.imshow(m, cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), [labels[c] for c in cols], rotation=30, ha="right")
    ax.set_yticks(range(len(cols)), [labels[c] for c in cols])
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(
                j,
                i,
                f"{m[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if m[i, j] > 0.55 else TEXT,
            )
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Jaccard overlap")
    return save_fig(fig, path)


# -------------------------------------------------------------------- appendix H
def shap_bar(h1: pd.DataFrame, path: Path) -> Path:
    """Bar chart of mean absolute SHAP values."""
    d = h1.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.barh([shorten(f, 40) for f in d["Feature"]], d["Mean |SHAP|"], color=BLUE)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xlabel("Mean |SHAP| (log-odds, XGBoost member, test set)")
    ax.grid(axis="y", visible=False)
    return save_fig(fig, path)


def rank_agreement(shap_all: pd.DataFrame, perm: pd.DataFrame, path: Path) -> Path:
    """SHAP rank against permutation-importance rank."""
    m = shap_all.merge(perm, on="feature")
    m["r_shap"] = m["shap"].rank(ascending=False)
    m["r_perm"] = m["perm"].rank(ascending=False)
    rho = m[["r_shap", "r_perm"]].corr(method="spearman").iloc[0, 1]
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    ax.scatter(m["r_shap"], m["r_perm"], color=BLUE, s=22, alpha=0.8)
    lim = max(m["r_shap"].max(), m["r_perm"].max())
    ax.plot([1, lim], [1, lim], color=GREY, ls="--", lw=0.8)
    ax.text(
        1.2, lim * 0.9, f"Spearman ρ = {rho:.2f}\n(n = {len(m)} features)", ha="left", va="top", fontsize=8
    )
    ax.set_xlabel("Rank by mean |SHAP|")
    ax.set_ylabel("Rank by permutation importance")
    ax.set_xscale("log")
    ax.set_yscale("log")
    return save_fig(fig, path)


# -------------------------------------------------------------------- appendix I
def score_distribution(pred: pd.DataFrame, thresholds: dict[str, float], path: Path) -> Path:
    """Distribution of test scores by class with the frozen thresholds."""
    p = pred["vote"].clip(1e-4, 1 - 1e-4)
    logit = np.log(p / (1 - p))
    bins = np.linspace(logit.min(), logit.max(), 30)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.hist(logit[pred["y"] == 0], bins=bins, color=SKY, label=f"Healthy (n = {int((pred['y'] == 0).sum())})")
    ax.hist(
        logit[pred["y"] == 1],
        bins=bins,
        color=NAVY,
        alpha=0.9,
        label=f"Bankrupt (n = {int((pred['y'] == 1).sum())})",
    )
    ax.set_yscale("log")
    top = ax.get_ylim()[1]
    for lab, t in thresholds.items():
        x = np.log(t / (1 - t))
        ax.axvline(x, color=GREY, ls=":", lw=1)
        ax.text(x, top * 0.8, lab, rotation=90, fontsize=7, va="top", ha="right", color=GREY)
    ticks = np.array([0.001, 0.01, 0.05, 0.2, 0.5, 0.9])
    ax.set_xticks(np.log(ticks / (1 - ticks)), [f"{t:g}" for t in ticks])
    ax.set_xlabel("Predicted probability (logit scale), test set")
    ax.set_ylabel("Firms (log)")
    ax.legend(frameon=False, loc="center right")
    return save_fig(fig, path)


def pair_plot(X: pd.DataFrame, y: pd.Series, eff: pd.DataFrame, path: Path, n: int = 5) -> Path:
    """Pair plot of the most separating, least redundant training features, coloured by class.

    Features are taken in order of |Cliff's delta| and skipped when |r| > 0.9 with one already
    chosen, so the panels show different information rather than five copies of one ratio.
    Values are winsorised at the 1st and 99th percentiles for display only.
    """
    chosen = distinct_features(X, eff, n)
    D = X[chosen].clip(X[chosen].quantile(0.01), X[chosen].quantile(0.99), axis=1)
    fig, axes = plt.subplots(n, n, figsize=(6.8, 6.4))
    bad = (y == 1).to_numpy()
    for i, ci in enumerate(chosen):
        for j, cj in enumerate(chosen):
            ax = axes[i, j]
            if i == j:
                bins = np.histogram_bin_edges(D[ci], bins=24)
                ax.hist(D.loc[~bad, ci], bins=bins, color=SKY, density=True, alpha=0.9)
                ax.hist(D.loc[bad, ci], bins=bins, color=NAVY, density=True, alpha=0.7)
            else:
                ax.scatter(D.loc[~bad, cj], D.loc[~bad, ci], s=2, color=SKY, alpha=0.35, rasterized=True)
                ax.scatter(D.loc[bad, cj], D.loc[bad, ci], s=3, color=NAVY, alpha=0.7, rasterized=True)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(textwrap.fill(ci, 18), fontsize=5.8)
            if i == n - 1:
                ax.set_xlabel(textwrap.fill(cj, 18), fontsize=5.8)
    fig.legend(
        handles=[
            plt.Line2D([], [], marker="o", ls="", color=SKY, label="Healthy"),
            plt.Line2D([], [], marker="o", ls="", color=NAVY, label="Bankrupt"),
        ],
        loc="upper right",
        fontsize=7,
        frameon=False,
        ncol=2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return save_fig(fig, path)


def distinct_features(X: pd.DataFrame, eff: pd.DataFrame, n: int, r_max: float = 0.9) -> list[str]:
    """First n features by |Cliff's delta| whose |r| with every earlier pick is at most r_max."""
    corr = X.corr().abs()
    chosen: list[str] = []
    for name in eff["feature"]:
        if all(corr.loc[name, c] <= r_max for c in chosen):
            chosen.append(name)
        if len(chosen) == n:
            break
    return chosen


def _wrap(name: str, width: int = 22) -> str:
    """Wrap a long feature name over several lines for an axis label."""
    return textwrap.fill(name, width)


def failure_rate_deciles(X: pd.DataFrame, y: pd.Series, feats: list[str], path: Path) -> Path:
    """Failure rate (%) in each decile of a feature, training firms only."""
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for f, c, m in zip(feats, (NAVY, BLUE, MID), ("o", "s", "^"), strict=False):
        dec = pd.qcut(X[f].rank(method="first"), 10, labels=False)
        rate = y.groupby(dec).mean() * 100
        ax.plot(np.arange(1, 11), rate.to_numpy(), marker=m, ms=4, lw=1.4, color=c, label=shorten(f, 46))
    ax.axhline(y.mean() * 100, color=GREY, ls="--", lw=0.9)
    ax.text(10, y.mean() * 100 + 0.6, "base rate", ha="right", fontsize=7, color=GREY)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Decile of the feature (1 = lowest values, 10 = highest)")
    ax.set_ylabel("Failure rate (%)")
    ax.legend(frameon=False, fontsize=7)
    return save_fig(fig, path)


def class_boxplots(X: pd.DataFrame, y: pd.Series, feats: list[str], path: Path) -> Path:
    """Box plots of leading features by class; values winsorised at the 1st and 99th percentiles."""
    D = X[feats].clip(X[feats].quantile(0.01), X[feats].quantile(0.99), axis=1)
    fig, axes = plt.subplots(1, len(feats), figsize=(6.6, 2.8))
    for ax, f in zip(np.atleast_1d(axes), feats, strict=False):
        data = [D.loc[y == 0, f], D.loc[y == 1, f]]
        bp = ax.boxplot(
            data, widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": "white", "lw": 1.4}
        )
        for patch, c in zip(bp["boxes"], (SKY, NAVY), strict=False):
            patch.set(facecolor=c, edgecolor=GREY, lw=0.8)
        for line in bp["whiskers"] + bp["caps"]:
            line.set(color=GREY, lw=0.8)
        ax.set_xticks([1, 2], ["Healthy", "Failed"], fontsize=7)
        ax.set_title(_wrap(f, 20), fontsize=7, color=NAVY)
        ax.tick_params(axis="y", labelsize=7)
        span = float(D[f].max() - D[f].min())
        if span < 0.01:  # a near-constant feature: say so, because the axis magnifies tiny differences
            ax.set_xlabel(f"narrow axis: range {span:.4f}", fontsize=6.5, color=GREY)
    fig.tight_layout()
    return save_fig(fig, path)


def histogram_grid(X: pd.DataFrame, y: pd.Series, feats: list[str], path: Path) -> Path:
    """Class-conditional histograms (density) of leading features, winsorised for display."""
    D = X[feats].clip(X[feats].quantile(0.01), X[feats].quantile(0.99), axis=1)
    cols = 3
    rows = int(np.ceil(len(feats) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.8, 2.1 * rows))
    for ax, f in zip(axes.ravel(), feats, strict=False):
        bins = np.histogram_bin_edges(D[f], bins=25)
        ax.hist(D.loc[y == 0, f], bins=bins, density=True, color=SKY)
        ax.hist(D.loc[y == 1, f], bins=bins, density=True, color=NAVY, alpha=0.75)
        ax.set_title(_wrap(f, 26), fontsize=7, color=NAVY)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=7)
    for ax in axes.ravel()[len(feats) :]:
        ax.axis("off")
    axes.ravel()[0].legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=SKY, label="Healthy"),
            plt.Rectangle((0, 0), 1, 1, color=NAVY, alpha=0.75, label="Failed"),
        ],
        frameon=False,
        fontsize=7,
    )
    fig.tight_layout()
    return save_fig(fig, path)


def fold_scores(base: dict, labels: dict[str, str], base_rate: float, path: Path) -> Path:
    """Fold-by-fold default PR-AUC of every family (15 paired folds), ordered by median."""
    rows = {labels.get(k, k): v.folds["pr_auc"].to_numpy() for k, v in base.items() if k in labels}
    order = sorted(rows, key=lambda k: np.median(rows[k]))
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    bp = ax.boxplot(
        [rows[k] for k in order],
        vert=False,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "lw": 1.4},
    )
    for patch in bp["boxes"]:
        patch.set(facecolor=BLUE, edgecolor=GREY, lw=0.8)
    for line in bp["whiskers"] + bp["caps"]:
        line.set(color=GREY, lw=0.8)
    rng = np.random.default_rng(0)
    for i, k in enumerate(order, 1):
        ax.scatter(rows[k], i + rng.uniform(-0.15, 0.15, len(rows[k])), s=6, color=NAVY, alpha=0.7, zorder=3)
    ax.axvline(base_rate, color=GREY, ls="--", lw=0.9)
    ax.text(base_rate, len(order) + 0.45, "no-skill", fontsize=7, color=GREY, ha="center")
    ax.set_yticks(range(1, len(order) + 1), order, fontsize=8)
    ax.set_xlabel("PR-AUC per fold (15 stratified folds, default settings)")
    return save_fig(fig, path)


def bootstrap_pr(y: np.ndarray, score: np.ndarray, n_boot: int, seed: int, base_rate: float, path: Path):
    """Distribution of test PR-AUC over stratified bootstrap resamples with its 95% interval."""
    boots = ev.stratified_bootstrap(y, {"m": score}, average_precision_score, n_boot, seed)["m"]
    lo, hi = ev.ci(boots)
    point = float(average_precision_score(y, score))
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.hist(boots, bins=40, color=SKY, edgecolor="white", lw=0.4)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.16)  # head-room so the label sits above the bars
    top = ax.get_ylim()[1]
    ax.axvspan(lo, hi, color=BLUE, alpha=0.18)
    ax.axvline(point, color=NAVY, lw=1.6)
    ax.axvline(base_rate, color=GREY, ls="--", lw=0.9)
    ax.text(point, top * 0.99, f" test PR-AUC {point:.3f}", fontsize=8, color=NAVY, va="top")
    ax.text(
        lo, top * 0.72, f"95% interval\n{lo:.3f}–{hi:.3f} ", fontsize=7.5, color=TEXT, ha="right", va="top"
    )
    ax.text(base_rate, top * 0.5, " no-skill", fontsize=7, color=GREY, rotation=90, va="top")
    ax.set_xlabel(f"PR-AUC of {n_boot:,} stratified bootstrap resamples of the test set")
    ax.set_ylabel("Resamples")
    return save_fig(fig, path), float(lo), float(hi)


def confusion_panels(pred: pd.DataFrame, thresholds: dict[str, float], path: Path) -> Path:
    """Confusion matrices of the frozen ensemble at each cost ratio (test set)."""
    y = pred["y"].to_numpy()
    fig, axes = plt.subplots(1, len(thresholds), figsize=(6.8, 2.3))
    for ax, (lab, t) in zip(np.atleast_1d(axes), thresholds.items(), strict=False):
        flag = pred["vote"].to_numpy() >= t
        m = np.array(
            [
                [np.sum(~flag & (y == 0)), np.sum(flag & (y == 0))],
                [np.sum(~flag & (y == 1)), np.sum(flag & (y == 1))],
            ]
        )
        ax.imshow(np.log1p(m), cmap=SEQUENTIAL, vmin=0, vmax=np.log1p(m.max()) * 1.15)
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{m[i, j]:,}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if np.log1p(m[i, j]) > np.log1p(m.max()) * 0.55 else TEXT,
                )
        ax.set_xticks([0, 1], ["No alert", "Alert"], fontsize=7)
        ax.set_yticks([0, 1], ["Healthy", "Failed"], fontsize=7)
        ax.set_title(f"{lab} (threshold {t:.3f})", fontsize=8, color=NAVY)
        ax.grid(False)
    fig.tight_layout()
    return save_fig(fig, path)


def gains_chart(pred: pd.DataFrame, thr10: float, path: Path) -> dict:
    """Share of failures found against share of firms reviewed, ranked by predicted risk (test set)."""
    order = np.argsort(-pred["vote"].to_numpy(), kind="stable")
    y = pred["y"].to_numpy()[order]
    frac = np.arange(1, len(y) + 1) / len(y)
    found = np.cumsum(y) / y.sum()
    n_alert = int((pred["vote"] >= thr10).sum())
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    ax.plot(frac * 100, found * 100, color=NAVY, lw=1.8, label="Soft-voting ensemble")
    ax.plot([0, 100], [0, 100], color=GREY, ls="--", lw=0.9, label="Random order")
    k10 = int(round(0.10 * len(y)))
    ax.scatter([10], [found[k10 - 1] * 100], color=BLUE, zorder=3, s=26)
    ax.annotate(
        f"top 10% of firms: {found[k10 - 1] * 100:.0f}% of failures",
        (10, found[k10 - 1] * 100),
        (26, found[k10 - 1] * 100 - 6),
        fontsize=7.5,
        arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.7},
    )
    ax.scatter(
        [n_alert / len(y) * 100], [found[n_alert - 1] * 100], color=SKY, edgecolor=NAVY, zorder=3, s=30
    )
    ax.annotate(
        f"10:1 alerts ({n_alert / len(y) * 100:.1f}%): {found[n_alert - 1] * 100:.0f}%",
        (n_alert / len(y) * 100, found[n_alert - 1] * 100),
        (26, found[n_alert - 1] * 100 - 20),
        fontsize=7.5,
        arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.7},
    )
    ax.set_xlabel("Firms reviewed, highest predicted risk first (% of test firms)")
    ax.set_ylabel("Failures found (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, loc="lower right")
    save_fig(fig, path)
    return {
        "top10_recall": float(found[k10 - 1]),
        "alert_share": n_alert / len(y),
        "alert_recall": float(found[n_alert - 1]),
    }


def precision_at_k(pred: pd.DataFrame, per: int, path: Path) -> Path:
    """Precision and recall among the k highest-risk test firms, for k up to a review capacity."""
    order = np.argsort(-pred["vote"].to_numpy(), kind="stable")
    y = pred["y"].to_numpy()[order]
    k = np.arange(10, 301)
    hits = np.cumsum(y)[k - 1]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.plot(k, hits / k * 100, color=NAVY, lw=1.6, label="Precision (alerts that are failures)")
    ax.plot(k, hits / y.sum() * 100, color=MID, lw=1.6, label="Recall (failures found)")
    ax.axhline(y.mean() * 100, color=GREY, ls="--", lw=0.9)
    ax.text(300, y.mean() * 100 + 2, "base rate", ha="right", fontsize=7, color=GREY)
    ax.set_xlabel(f"Number of firms reviewed (k highest-risk of {len(y):,} test firms)")
    ax.set_ylabel("%")
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, loc="center right")
    return save_fig(fig, path)


def saving_vs_default(t10: pd.DataFrame, path: Path) -> Path:
    """Cost saving per 1,000 firms from cost-based thresholds against the default 0.5 threshold."""
    col = "Saving vs 0.5 threshold [95% CI]"
    vals = []
    for v in t10[col]:
        m = re.match(r"\s*(-?[\d.]+)\s*\[\s*(-?[\d.]+),\s*(-?[\d.]+)\]", str(v))
        vals.append([float(g) for g in m.groups()])
    v = np.array(vals)
    labels = list(t10["FN:FP cost"])
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.bar(labels, v[:, 0], color=BLUE, width=0.55)
    ax.errorbar(
        labels, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=NAVY, capsize=3, lw=1
    )
    ax.axhline(0, color=GREY, lw=0.8)
    for i, m in enumerate(v[:, 0]):
        ax.text(
            i,
            v[i, 2] + 8,
            f"{int(np.floor(m + 0.5)):d}" if abs(m) >= 1 else f"{m:.1f}",
            ha="center",
            fontsize=8,
            color=NAVY,
        )
    ax.set_xlabel("Cost of a missed failure relative to a false alarm")
    ax.set_ylabel("Cost units saved per 1,000 firms")
    ax.set_ylim(min(v[:, 1].min() - 10, -10), v[:, 2].max() * 1.12)
    return save_fig(fig, path)


# ---------------------------------------------------------------------------- Sections 1.1, 1.2, 2.3 and 3.1
def _box(ax, x, y, w, h, text, fc=PALE, ec=BLUE, bold=False, fs=7.0, tc=TEXT) -> None:
    """Draw a rounded, labelled box on a diagram axis."""
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=fc, ec=ec, lw=1.0)
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=tc,
        fontweight="bold" if bold else "normal",
        linespacing=1.25,
    )


def _arrow(ax, x0, y0, x1, y1) -> None:
    """Draw an arrow from (x0, y0) to (x1, y1) on a diagram axis."""
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "-|>", "color": NAVY, "lw": 1.1})


def decision_workflow(path: Path) -> Path:
    """Where the model sits in the lender's review workflow and what each error type costs."""
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    w, h, y = 0.17, 0.34, 0.58
    xs = [0.02 + i * 0.2 for i in range(5)]
    labels = [
        "Borrower ratios\n(95 financial\nratios per firm)",
        "Model scores\neach firm\n(probability of\nfailure)",
        "Firms ranked by\nrisk (decision 1:\nwho to review first)",
        "Alert cut-off from\ncost ratio r (decision\n2: how many alerts)",
        "Analyst review,\nthen credit\ndecision",
    ]
    for i, (x, lab) in enumerate(zip(xs, labels, strict=True)):
        dark = i in (1, 3)
        _box(ax, x, y, w, h, lab, fc=NAVY if dark else PALE, tc="white" if dark else TEXT)
        if i:
            _arrow(ax, xs[i - 1] + w, y + h / 2, x, y + h / 2)
    _box(
        ax,
        0.12,
        0.04,
        0.36,
        0.26,
        "Missed failure (false negative):\nunrecovered loan, cost r",
        fc="white",
        ec=NAVY,
    )
    _box(
        ax, 0.52, 0.04, 0.36, 0.26, "False alarm (false positive):\nanalyst time, cost 1", fc="white", ec=NAVY
    )
    cx = xs[3] + w / 2
    ax.plot([0.30, 0.30, cx], [0.30, 0.44, 0.44], color=NAVY, lw=1.1)
    ax.plot([0.70, 0.70], [0.30, 0.44], color=NAVY, lw=1.1)
    _arrow(ax, cx, 0.44, cx, 0.57)
    ax.text(0.40, 0.465, "the two costs set the alert cut-off", fontsize=7, color=GREY, style="italic")
    return save_fig(fig, path)


_GROUP_RULES = (
    ("Other (flags, GNP ratio, credit interval)", ("flag", "gnp", "no-credit")),
    ("Per-share measures", ("per share", "eps")),
    ("Growth rates", ("growth",)),
    ("Cash-flow measures", ("cash flow", "cfo", "cash reinvestment")),
    ("Activity and turnover", ("turnover", "collection days", "per person", "inventory and accounts")),
    (
        "Liquidity",
        (
            "current ratio",
            "quick",
            "working capital",
            "working capitcal",  # sic: spelling used by the source column name
            "current assets",
            "cash/",
            "inventory/",
        ),
    ),
    (
        "Leverage and solvency",
        (
            "debt",
            "liabilit",
            "net worth",
            "equity",
            "borrowing",
            "interest",
            "leverage",
            "long-term fund",
            "paid-in",
        ),
    ),
    (
        "Profitability and returns",
        ("roa", "margin", "profit", "income", "expense", "tax", "retained", "return", "rate"),
    ),
)


def feature_group(name: str) -> str:
    """Financial dimension of a ratio, grouped by keywords in its name (the author's grouping)."""
    low = name.lower()
    for group, keys in _GROUP_RULES:
        if any(k in low for k in keys):
            return group
    return "Other (flags, GNP ratio, credit interval)"


def feature_groups_figure(names: list[str], mixed: set[str], path: Path) -> Path:
    """Number of the 95 ratios in each financial dimension; mixed-scale columns are shaded darker."""
    df = pd.DataFrame({"g": [feature_group(n) for n in names], "mixed": [n in mixed for n in names]})
    order = df.groupby("g").size().sort_values()
    ok = df[~df.mixed].groupby("g").size().reindex(order.index, fill_value=0)
    bad = df[df.mixed].groupby("g").size().reindex(order.index, fill_value=0)
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ypos = np.arange(len(order))
    ax.barh(ypos, ok.to_numpy(), color=SKY, label="ratio on a [0, 1] scale")
    ax.barh(
        ypos,
        bad.to_numpy(),
        left=ok.to_numpy(),
        color=NAVY,
        label="mixed-scale column (raw values up to 10^10)",
    )
    for yp, tot in zip(ypos, order.to_numpy(), strict=True):
        ax.text(tot + 0.3, yp, str(tot), va="center", fontsize=8, color=TEXT)
    ax.set_yticks(ypos)
    ax.set_yticklabels(order.index, fontsize=8)
    ax.set_xlabel("Number of columns (95 in total)")
    ax.set_xlim(0, order.max() + 3)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    return save_fig(fig, path)


def fold_stratification(y: pd.Series, folds: int, repeats: int, seed: int, path: Path) -> Path:
    """Failures per validation fold with and without stratification (same seeds)."""
    from sklearn.model_selection import KFold, StratifiedKFold

    rows = []
    for r in range(repeats):
        for kind, splitter in (
            ("Stratified (used)", StratifiedKFold(folds, shuffle=True, random_state=seed + r)),
            ("Plain random folds", KFold(folds, shuffle=True, random_state=seed + r)),
        ):
            for _, va in splitter.split(np.zeros(len(y)), y):
                rows.append((kind, int(y.iloc[va].sum())))
    df = pd.DataFrame(rows, columns=["kind", "n"])
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    rng = np.random.default_rng(seed)
    for i, (kind, c) in enumerate((("Stratified (used)", NAVY), ("Plain random folds", MID))):
        v = df.loc[df.kind == kind, "n"].to_numpy()
        ax.scatter(
            v + rng.uniform(-0.12, 0.12, len(v)),
            np.full(len(v), i) + rng.uniform(-0.12, 0.12, len(v)),
            s=26,
            color=c,
            alpha=0.85,
        )
        ax.text(v.max() + 1.2, i, f"range {v.min()}–{v.max()}", va="center", fontsize=8, color=TEXT)
    ax.axvline(float(y.sum()) / folds, color=GREY, ls="--", lw=0.9)
    ax.text(float(y.sum()) / folds + 0.3, 1.62, "equal share", ha="left", fontsize=7, color=GREY)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Stratified (used)", "Plain random folds"])
    ax.set_ylim(-0.5, 1.85)
    ax.set_xlabel(f"Failed firms in a validation fold ({folds} folds x {repeats} repeats, training set)")
    return save_fig(fig, path)


def model_funnel(stages: list[tuple[str, str]], path: Path) -> Path:
    """Narrowing from model families to the frozen model; each stage is (headline, detail)."""
    n = len(stages)
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    h = 1.0 / n
    cmap = [SKY, MID, MID, BLUE, BLUE, NAVY]
    for i, (head, detail) in enumerate(stages):
        w = 0.98 - 0.075 * i
        y = 1.0 - (i + 1) * h + 0.012
        dark = i >= n - 2
        _box(
            ax,
            (1 - w) / 2,
            y,
            w,
            h - 0.024,
            f"{head}: {detail}",
            fc=cmap[min(i, len(cmap) - 1)],
            ec="white",
            tc="white" if dark else TEXT,
            fs=7.2,
        )
    return save_fig(fig, path)
