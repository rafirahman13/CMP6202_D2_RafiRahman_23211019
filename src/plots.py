"""Figure and table-image generation.

One consistent style for every figure: the report palette (navy, blue, light blue, grey and one
burnt-orange accent), Calibri-compatible font (Carlito), light grid, 300 dpi PNG, readable at A4
print size. Series that share a chart also differ in line style or marker, so they stay
distinguishable without relying on colour. Tables are rendered as images by ``table_png``;
the CSV of the same table is saved alongside so the table image and the appendix use
identical numbers.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: figures render without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Report palette (same colours as the document formatting)
NAVY = "#1F3864"
BLUE = "#2E75B6"
MID = "#6CA8D8"
SKY = "#9DC3E6"
PALE = "#E8F0F8"
GREY = "#7F7F7F"
LGREY = "#BFBFBF"
ACCENT = NAVY  # highlight colour for the class or event of interest (darkest blue)
CREAM = "#FBF3E0"
TEXT = "#333333"
PALETTE = [NAVY, BLUE, MID, GREY, SKY, "#4D4D4D", LGREY, TEXT]
OKABE_ITO = PALETTE  # kept as an alias for older notebooks
ORANGE = VERMILLION = ACCENT
GREEN = MID
PURPLE = GREY
YELLOW = CREAM
BLACK = TEXT
LINESTYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D"]
SEQUENTIAL = LinearSegmentedColormap.from_list("report_seq", [PALE, SKY, BLUE, NAVY])
SHAP_CMAP = LinearSegmentedColormap.from_list("report_shap", [SKY, BLUE, NAVY])
DIVERGING = SEQUENTIAL  # darker = higher percentile
DPI = 300


def set_style() -> None:
    """Apply the report's matplotlib style (navy/blue palette)."""
    plt.rcParams.update(
        {
            "font.family": ["Carlito", "DejaVu Sans"],
            "font.size": 10,
            "text.color": TEXT,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": LGREY,
            "axes.titlecolor": NAVY,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#D9D9D9",
            "grid.alpha": 0.6,
            "grid.linewidth": 0.5,
            "axes.facecolor": "white",
            "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
            "savefig.bbox": "tight",
            "savefig.dpi": DPI,
        }
    )


def save_fig(fig, path: Path) -> Path:
    """Save a figure as PNG and close it; returns the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return path


def true_minus(text: str) -> str:
    """Typeset a hyphen-minus in front of a digit as a true minus sign (U+2212)."""
    text = re.sub(r"(^|[\s(\[=±,;:|/])-(?=\d)", lambda m: m.group(1) + "\u2212", text)
    return re.sub(r"(?<=\w)'(?=\w)", "\u2019", text)


def shorten(name: str, n: int = 38) -> str:
    """Fit a long UCI feature name into an axis label without losing any of it.

    Names up to ``n`` characters are returned unchanged; longer ones are split
    into balanced lines instead of being cut, so every label stays complete.
    """
    if len(name) <= n:
        return name
    for width in range(-(-len(name) // 2), len(name) + 1):
        lines = textwrap.wrap(name, width=width, break_long_words=False)
        if len(lines) <= 2:
            return "\n".join(lines)
    return name


# --------------------------------------------------------------------------- tables
def _fit_widths(natural: list[int], budget: float, floor: int = 6) -> list[int]:
    """Water-filling: cap the widest columns so the total fits the character budget."""
    if sum(natural) <= budget:
        return natural
    lo, hi = floor, max(natural)
    while lo < hi:  # largest cap c with sum(min(n, c)) <= budget
        mid = (lo + hi + 1) // 2
        if sum(min(n, mid) for n in natural) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return [max(min(n, lo), min(n, floor)) for n in natural]


TABLE_FONT = "Carlito"  # metric-compatible with Calibri, used by the report body


def table_png(
    df: pd.DataFrame,
    path: Path,
    title: str | None = None,
    col_width_scale: float = 1.0,
    font: float = 9.0,
    highlight_row: int | None = None,
    max_width_in: float = 6.3,
) -> Path:
    """Render a DataFrame as a print-ready table image with word-wrapped cells."""
    import textwrap

    cells = [[str(c) for c in df.columns]] + df.astype(str).values.tolist()
    cells = [
        [true_minus(c.replace("capitcal", "capital")) for c in row] for row in cells
    ]  # display only: the dataset spells "Working capitcal"; the CSV files keep the original name
    ncol = len(cells[0])
    font = max(
        font, 9.0
    )  # table text is set at body-table size (images are drawn at print size, 6.3 in wide)
    char_w = font * 0.0070  # inches per character (Carlito, conservative so text never overflows)
    pad = 0.12
    natural = [max(len(r[j]) for r in cells) for j in range(ncol)]
    budget = (max_width_in - pad * ncol) / char_w
    widths = _fit_widths(natural, budget)
    # never break a word mid-way: every column is at least as wide as its longest word (bold header allowance)
    for j in range(ncol):
        longest = max(len(w) for r in cells for w in r[j].split()) if any(r[j].split() for r in cells) else 4
        widths[j] = max(
            widths[j], min(natural[j], int(longest * (1.12 if len(cells[0][j]) >= longest else 1.0)) + 1)
        )
    wrapped = [
        [textwrap.fill(c, width=max(widths[j], 4), break_long_words=True) for j, c in enumerate(r)]
        for r in cells
    ]
    col_in = [w * char_w + pad for w in widths]
    line_h = font / 72 * 1.32
    row_h = [max(c.count("\n") + 1 for c in r) * line_h + 0.07 for r in wrapped]
    title_h = 0.28 if title else 0.0
    W, H = sum(col_in), sum(row_h) + title_h
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    if title:
        ax.text(
            0.02,
            title_h / 2,
            title,
            family=TABLE_FONT,
            fontsize=font + 1,
            weight="bold",
            va="center",
            color="#333333",
        )
    y = title_h
    for i, (r, h) in enumerate(zip(wrapped, row_h, strict=False)):
        x = 0.0
        fc = (
            "#D6E4F0"
            if i == 0
            else (
                CREAM
                if highlight_row is not None and i - 1 == highlight_row
                else ("#EDF2F9" if i % 2 == 0 else "white")
            )
        )
        for j, c in enumerate(r):
            ax.add_patch(plt.Rectangle((x, y), col_in[j], h, facecolor=fc, edgecolor="#B4C6E7", lw=0.5))
            ax.text(
                x + 0.06,
                y + h / 2,
                c,
                family=TABLE_FONT,
                fontsize=font,
                va="center",
                ha="left",
                linespacing=1.15,
                color="#1F3864" if i == 0 else "#333333",
                weight="bold" if i == 0 else "normal",
            )
            x += col_in[j]
        y += h
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- EDA
def class_balance(y_train: pd.Series, y_test: pd.Series, path: Path) -> Path:
    """Class counts in the training and test sets."""
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    parts = {"Train (70%)": y_train, "Test (30%)": y_test}
    for i, (_lab, y) in enumerate(parts.items()):
        n1, n0 = int(y.sum()), int((1 - y).sum())
        ax.barh(i, n0, color=SKY, label="Non-bankrupt" if i == 0 else None)
        ax.barh(i, n1, left=n0, color=VERMILLION, label="Bankrupt" if i == 0 else None)
        ax.text(
            n0 + n1 + 40,
            i,
            f"{n1} bankrupt / {n0 + n1} firms ({n1 / (n0 + n1):.2%})",
            va="center",
            fontsize=8,
        )
    ax.set_yticks(range(len(parts)), list(parts))
    ax.set_xlim(0, 6400)
    ax.set_xlabel("Number of firms")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="y", visible=False)
    return save_fig(fig, path)


def accuracy_paradox(table: pd.DataFrame, path: Path) -> Path:
    """Grouped bars: metric values of trivial classifiers (accuracy looks excellent)."""
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    metrics = list(table.columns)
    x = np.arange(len(metrics))
    w = 0.8 / len(table)
    for i, (name, row) in enumerate(table.iterrows()):
        bars = ax.bar(x + i * w - 0.4 + w / 2, row.values, w, label=name, color=PALETTE[i])
        for b, v in zip(bars, row.values, strict=False):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score (train, 5-fold CV)")
    ax.legend(frameon=False, loc="upper right")
    return save_fig(fig, path)


def effect_sizes(eff: pd.DataFrame, X: pd.DataFrame, y: pd.Series, path: Path, top: int = 15) -> Path:
    """Cliff's delta of the most separating features (class distributions are in F26)."""
    top_eff = eff.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    colors = [NAVY if d > 0 else MID for d in top_eff["cliffs_delta"]]
    ax.barh([shorten(f, 50) for f in top_eff["feature"]], top_eff["cliffs_delta"], color=colors)
    ax.tick_params(axis="y", labelsize=7)
    ax.axvline(0, color=GREY, lw=0.6)
    for t in (-0.474, 0.474):
        ax.axvline(t, color=GREY, ls=":", lw=0.8)
    ax.set_xlabel("Cliff's δ (failed vs healthy firms)")
    return save_fig(fig, path)


def correlation_heatmap(corr: pd.DataFrame, path: Path, n_high: int) -> Path:
    """Clustered correlation heat map of the training features."""
    import scipy.cluster.hierarchy as sch

    link = sch.linkage(1 - corr.abs().to_numpy()[np.triu_indices(len(corr), 1)], "average")
    order = sch.leaves_list(link)
    c = corr.iloc[order, order]
    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    im = ax.imshow(c.abs(), cmap=SEQUENTIAL, vmin=0, vmax=1)
    labels = [shorten(n, 46) for n in c.columns]
    ax.set_xticks(range(len(c)), labels, rotation=90, fontsize=5.5)
    ax.set_yticks(range(len(c)), labels, fontsize=5.5)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("|Pearson r|")
    ax.set_title(
        f"Clustered |r| for the 30 most class-separating features "
        f"(train: {n_high} pairs with |r| > 0.95 overall)",
        fontsize=8.5,
        loc="left",
    )
    return save_fig(fig, path)


def skew_and_scale(
    skew_before: pd.Series, skew_after: pd.Series, anomalies: pd.DataFrame, path: Path
) -> Path:
    """Skewness before and after winsorising, and mixed-scale features."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.8), gridspec_kw={"width_ratios": [1, 1.0]})
    fig.subplots_adjust(wspace=0.95)
    bins = np.logspace(-2, 2.1, 30)
    a1.hist(skew_before.abs().clip(lower=0.01), bins=bins, alpha=0.8, color=GREY, label="Raw")
    a1.hist(skew_after.abs().clip(lower=0.01), bins=bins, alpha=0.8, color=BLUE, label="Winsorised 1–99%")
    a1.set(xscale="log", ylim=(0, 21), yticks=range(0, 21, 4))
    a1.set_xlabel("|Skewness| per feature (log scale)")
    a1.set_ylabel("Number of features")
    a1.set_title("(a) Skewness before/after clipping", loc="left")
    a1.legend(frameon=True, loc="upper left", fontsize=7)
    top = anomalies.head(12).iloc[::-1]
    a2.barh([shorten(f, 30) for f in top["feature"]], top["pct_above_1"], color=MID)
    a2.set_xlabel("% of train firms with value > 1\n(remaining values lie in [0, 1])")
    a2.set_title("(b) Mixed-scale features (max ≈ 10¹⁰)", loc="left")
    a2.tick_params(axis="y", labelsize=6.5)
    return save_fig(fig, path)


def pipeline_diagram(path: Path) -> Path:
    """Schematic of the split and the leakage-safe, in-fold pipeline."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(-4, 46)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec=NAVY, fs=6.4, bold=False) -> None:
        """Draw a labelled rounded box on the pipeline diagram."""
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec=ec, lw=0.8)
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            weight="bold" if bold else "normal",
        )

    def arrow(x1, y1, x2, y2, color=NAVY, ls="-") -> None:
        """Draw an arrow between two points on the pipeline diagram."""
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, color=color, lw=0.9, ls=ls
            )
        )

    box(0.5, 18, 14, 10, "Raw UCI data\n6,819 × 96\nread-only,\nSHA-256 hashed", "#F2F2F2", fs=6.2)
    box(19, 30, 20, 9, "TRAIN 70%\n4,773 firms\n154 bankrupt", PALE, fs=6.4, bold=True)
    box(19, 7, 20, 9, "TEST 30% (locked)\n2,046 firms\n66 bankrupt", CREAM, fs=6.4, bold=True)
    arrow(15, 24, 18.6, 33)
    arrow(15, 22, 18.6, 12)
    ax.text(5.5, 30.5, "stratified split\nseed 42", fontsize=5.8, ha="center")
    box(43, 26, 56.5, 18.5, "", "#F5F8FC", ec=BLUE)
    ax.text(
        44,
        42.3,
        "Repeated stratified 5-fold CV on TRAIN: all steps re-fitted inside each fold",
        fontsize=5.6,
        color=BLUE,
        weight="bold",
    )
    steps = [
        "Drop\nconstant",
        "Winsorise\n1–99%",
        "Prune\n|r|>0.95",
        "Select\nk best\n(4 ways)",
        "Scale",
        "SMOTE\n(fit only)",
        "Model",
    ]
    for i, st in enumerate(steps):
        box(44.2 + i * 7.9, 28.5, 6.0, 10.5, st, "white", fs=5.2)
        if i:
            arrow(44.2 + i * 7.9 - 1.5, 33.7, 44.2 + i * 7.9 - 0.4, 33.7)
    arrow(39.5, 34.5, 42.6, 34.5)
    box(
        43,
        7,
        27,
        12,
        "Randomised search, nested CV,\nOOF thresholds per cost ratio,\ncalibration",
        PALE,
        fs=6.0,
    )
    box(
        74,
        7,
        25.5,
        12,
        "Freeze final_config.json\n(SHA-256), then ONE\ntest evaluation",
        CREAM,
        fs=6.0,
        bold=True,
    )
    arrow(71, 25.5, 60, 19.4)
    arrow(70.4, 13, 73.6, 13)
    ax.plot([29, 29, 86.5], [6.6, 1.5, 1.5], color=NAVY, ls="--", lw=0.9)
    arrow(86.5, 1.5, 86.5, 6.6, color=NAVY, ls="--")
    ax.text(
        30,
        -2.8,
        "Test file readable only after the frozen-config hash is verified " "(src/split.py, load_test)",
        fontsize=5.8,
        color=NAVY,
    )
    return save_fig(fig, path)


# --------------------------------------------------------------------------- modelling
def model_comparison(summary: pd.DataFrame, path: Path) -> Path:
    """Mean CV PR-AUC with 95% t-intervals for baseline vs tuned pipelines."""
    s = summary.sort_values("tuned_mean")
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    yv = np.arange(len(s))
    ax.errorbar(
        s["baseline_mean"],
        yv + 0.15,
        xerr=s["baseline_ci"],
        fmt="o",
        color=GREY,
        ms=4,
        capsize=2,
        label="Default settings",
    )
    ax.errorbar(
        s["tuned_mean"], yv - 0.15, xerr=s["tuned_ci"], fmt="D", color=BLUE, ms=4, capsize=2, label="Tuned"
    )
    ax.axvline(s["base_rate"].iloc[0], color=NAVY, ls="--", lw=0.9, label="No-skill (base rate)")
    ax.set_yticks(yv, s["label"])
    ax.set_xlabel("PR-AUC, 5-fold CV × 3 repeats on train (mean ± 95% CI)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    return save_fig(fig, path)


def curves(curve_data: dict, kind: str, path: Path, base_rate: float | None = None) -> Path:
    """PR or ROC curves for several models; curve_data[name] = (x, y, auc)."""
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    for i, (name, (x, y_, auc)) in enumerate(curve_data.items()):
        ax.plot(x, y_, color=PALETTE[i], ls=LINESTYLES[i % 4], lw=1.6, label=f"{name} ({auc:.3f})")
    if kind == "pr":
        ax.axhline(base_rate, color=GREY, ls="--", lw=0.9, label=f"No skill ({base_rate:.3f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
    else:
        ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=0.9, label="No skill (0.500)")
        ax.set_xlabel("False-positive rate")
        ax.set_ylabel("True-positive rate (recall)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=7, loc="upper right" if kind == "pr" else "lower right")
    return save_fig(fig, path)


def k_sweep(study: pd.DataFrame, path: Path) -> Path:
    """PR-AUC against the number of selected features."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, (key, title) in zip(
        axes, (("lr", "(a) Logistic regression"), ("et", "(b) Extra trees")), strict=False
    ):
        d = study[study["model"] == key]
        all_score = d.loc[d["method"] == "all", "pr_auc_mean"].iloc[0]
        for i, m in enumerate(("anova", "mi", "l1", "tree")):
            dm = d[d["method"] == m].copy()
            dm["k"] = dm["k"].astype(int)
            dm = dm.sort_values("k")
            ax.errorbar(
                dm["k"],
                dm["pr_auc_mean"],
                yerr=dm["pr_auc_sd"] / np.sqrt(10),
                marker=MARKERS[i % 4],
                ms=3.5,
                lw=1.3,
                ls=LINESTYLES[i % 4],
                capsize=1.5,
                color=PALETTE[i],
                label=m.upper() if m != "tree" else "Tree",
            )
        ax.axhline(all_score, color=GREY, ls="--", lw=0.9, label="All features")
        pr = d.loc[d["method"] == "corr_pruned", "pr_auc_mean"]
        if len(pr):
            ax.axhline(pr.iloc[0], color=NAVY, ls=":", lw=1.2, label="|r|>0.95 pruned")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Number of selected features k")
    axes[0].set_ylabel("CV PR-AUC (mean ± s.e.)")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    return save_fig(fig, path)


def stability(summary: pd.DataFrame, freq: pd.DataFrame, path: Path, top: int = 15) -> Path:
    """Selection stability (Jaccard) and selection frequency."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 4.1), gridspec_kw={"width_ratios": [0.7, 1.2]})
    fig.subplots_adjust(wspace=1.05)
    s = summary.set_index("method")
    a1.bar(s.index, s["mean_jaccard"], color=[PALETTE[i] for i in range(len(s))])
    a1.set_ylim(0, 1)
    a1.set_ylabel("Mean pairwise Jaccard across folds")
    a1.set_title("(a) Selection stability", loc="left")
    a1.tick_params(axis="x", rotation=30)
    cols = [c for c in ("anova", "mi", "l1", "tree") if c in freq.columns]
    f = freq[cols]
    f = f.loc[f.mean(axis=1).sort_values(ascending=False).index[:top]]
    im = a2.imshow(f.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    a2.set_yticks(range(len(f)), [shorten(n, 48) for n in f.index], fontsize=5.8)
    a2.set_xticks(range(len(cols)), [c.upper() for c in cols])
    a2.grid(False)
    a2.set_title("(b) Selection frequency (k=30)", loc="left")
    fig.colorbar(im, ax=a2, fraction=0.04)
    return save_fig(fig, path)


def ablation_heatmap(abl: pd.DataFrame, path: Path) -> Path:
    """Heat map of the preprocessing ablation grid."""
    piv = abl.pivot_table(
        index=["selection", "outlier"], columns=["model", "imbalance"], values="pr_auc_mean"
    )
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    im = ax.imshow(piv.to_numpy(), cmap=SEQUENTIAL, aspect="auto")
    ax.set_xticks(
        range(piv.shape[1]), [f"{m.upper()}\n{i.replace('_', ' ')}" for m, i in piv.columns], fontsize=7
    )
    ax.set_yticks(range(piv.shape[0]), [f"{s.replace('_', ' ')} / {o}" for s, o in piv.index], fontsize=7)
    ax.grid(False)
    for (r, c), v in np.ndenumerate(piv.to_numpy()):
        ax.text(
            c,
            r,
            f"{v:.3f}",
            ha="center",
            va="center",
            fontsize=6.3,
            color="white" if v > np.nanmean(piv.to_numpy()) else TEXT,
        )
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("CV PR-AUC (5×2)")
    ax.set_xlabel("Model / imbalance handling")
    ax.set_ylabel("Feature selection / outlier handling")
    return save_fig(fig, path)


def reliability(curves_: dict, path: Path) -> Path:
    """Reliability diagram; curves_[name] = (mean_pred, frac_pos, counts, brier)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.3, 1]})
    lim = max(max(np.max(v[0]), np.max(v[1])) for v in curves_.values()) * 1.15
    a1.plot([0, lim], [0, lim], color=GREY, ls="--", lw=0.9, label="Perfect calibration")
    a1.set_xlim(0, lim)
    a1.set_ylim(0, lim)
    for i, (name, (mp, fp, cnt, b)) in enumerate(curves_.items()):
        a1.plot(
            mp,
            fp,
            marker=MARKERS[i % 4],
            ms=3.5,
            lw=1.4,
            ls=LINESTYLES[i % 4],
            color=PALETTE[i],
            label=f"{name} (Brier {b:.4f})",
        )
        a2.hist(cnt, bins=20, range=(0, 1), alpha=0.6, color=PALETTE[i], label=name)
    a1.set_xlabel("Mean predicted probability")
    a1.set_ylabel("Observed bankruptcy rate")
    a1.set_title("(a) Reliability (quantile bins)", loc="left")
    a1.legend(frameon=False, fontsize=6.5)
    a2.set_yscale("log")
    a2.set_xlabel("Predicted probability")
    a2.set_ylabel("Firms (log scale)")
    a2.set_title("(b) Distribution of predictions", loc="left")
    return save_fig(fig, path)


def cost_curves(curves_: dict, chosen: dict, path: Path) -> Path:
    """Expected cost per 1,000 firms vs threshold, one line per cost ratio."""
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, (ratio, (thr, cost)) in enumerate(curves_.items()):
        m = np.isfinite(thr)
        ax.plot(thr[m], cost[m], color=PALETTE[i], ls=LINESTYLES[i % 4], lw=1.5, label=f"FN:FP = {ratio}:1")
        t = chosen[ratio]
        ax.axvline(t, color=PALETTE[i], ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlim(0.003, 1.0)
    ticks = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_xlabel("Decision threshold on predicted probability (log scale)")
    ax.set_ylabel("Expected cost per 1,000 firms\n(false-alarm units, OOF on train)")
    ax.legend(frameon=False, fontsize=7)
    return save_fig(fig, path)


def learning_curve(lc: pd.DataFrame, path: Path) -> Path:
    """Learning curve with confidence band."""
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.errorbar(
        lc["n_train"],
        lc["val_mean"],
        yerr=lc["val_sd"],
        marker="o",
        ms=4,
        capsize=2,
        color=NAVY,
        label="Validation PR-AUC",
    )
    ax.errorbar(
        lc["n_train"],
        lc["train_mean"],
        yerr=lc["train_sd"],
        marker="s",
        ms=4,
        capsize=2,
        ls="--",
        color=MID,
        label="Training PR-AUC",
    )
    ax.set_xlabel("Training firms per fold")
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    return save_fig(fig, path)


def shuffled_control(real: np.ndarray, shuffled: np.ndarray, base_rate: float, path: Path) -> Path:
    """Real versus shuffled-label scores against the base rate."""
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    ax.scatter(
        shuffled, np.zeros_like(shuffled) + 0.1, color=GREY, s=30, marker="s", label="Shuffled labels (runs)"
    )
    ax.scatter(real, np.zeros_like(real) - 0.1, color=BLUE, s=12, alpha=0.6, label="Real labels (CV folds)")
    ax.axvline(base_rate, color=NAVY, ls="--", lw=0.9, label=f"Base rate {base_rate:.3f}")
    ax.set_yticks([0.1, -0.1], ["Shuffled", "Real"])
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlabel("PR-AUC")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    return save_fig(fig, path)


def error_profile(profile: pd.DataFrame, path: Path) -> Path:
    """Median percentile rank (vs non-bankrupt train firms) of top features by outcome group."""
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    im = ax.imshow(profile.to_numpy(), cmap=DIVERGING, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(profile.shape[1]), profile.columns, fontsize=7.5)
    ax.set_yticks(range(profile.shape[0]), [shorten(i, 40) for i in profile.index], fontsize=7)
    ax.grid(False)
    for (r, c), v in np.ndenumerate(profile.to_numpy()):
        ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color="white" if v > 55 else TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("Median percentile vs healthy train firms")
    return save_fig(fig, path)


def bar_importance(imp: pd.DataFrame, path: Path, xlabel: str, top: int = 15) -> Path:
    """Horizontal bar chart of feature importances."""
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.barh(
        [shorten(f, 44) for f in d["feature"]],
        d["mean"],
        xerr=d.get("sd"),
        color=BLUE,
        error_kw={"lw": 0.8, "capsize": 1.5, "ecolor": NAVY},
    )
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", labelsize=7)
    return save_fig(fig, path)


def nested_gap(df: pd.DataFrame, path: Path) -> Path:
    """Search score versus nested-CV score per model."""
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    x = np.arange(len(df))
    ax.bar(x - 0.18, df["search_cv"], 0.36, color=GREY, label="Best inner search score (optimistic)")
    ax.bar(
        x + 0.18,
        df["nested_mean"],
        0.36,
        yerr=df["nested_sd"],
        color=BLUE,
        ecolor=NAVY,
        capsize=2,
        label="Nested CV (unbiased)",
    )
    ax.set_xticks(x, df["label"])
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, max(df["search_cv"].max(), (df["nested_mean"] + df["nested_sd"]).max()) * 1.35)
    ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=2)
    return save_fig(fig, path)
