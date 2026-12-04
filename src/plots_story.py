"""Diagrams and result figures for the main text and appendices (saved results only).

Nothing here fits a model or opens the locked test file: result figures use the saved
``test_predictions.csv`` and ``report_numbers.json``; diagrams are drawn from the study design.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.plots import BLUE, GREY, LGREY, MID, NAVY, PALE, SKY, TEXT, save_fig, true_minus
from src.plots_extra import _arrow, _box
from src.utils import signed


def _canvas(w: float, h: float):
    """Create an empty unit-square canvas for hand-drawn diagrams."""
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def _table_diagram(path: Path, heads: list[str], rows: list[list[str]], widths: list[float], size=(6.4, 2.9)):
    """Rows of boxes linked by arrows: a compact 'column → column' diagram."""
    fig, ax = _canvas(*size)
    gap = 0.03
    n = len(rows)
    top, bottom = 0.86, 0.02
    rh = (top - bottom - (n - 1) * 0.025) / n
    xs = [0.01]
    for w in widths[:-1]:
        xs.append(xs[-1] + w + gap)
    for x, w, h in zip(xs, widths, heads, strict=True):
        ax.text(x + w / 2, 0.93, h, ha="center", va="center", fontsize=8, color=NAVY, fontweight="bold")
    for i, row in enumerate(rows):
        y = top - rh - i * (rh + 0.025)
        for j, (x, w, text) in enumerate(zip(xs, widths, row, strict=True)):
            dark = j == 0
            _box(
                ax,
                x,
                y,
                w,
                rh,
                text,
                fc=NAVY if dark else PALE,
                tc="white" if dark else TEXT,
                fs=6.8,
                bold=dark,
            )
            if j:
                _arrow(ax, xs[j - 1] + widths[j - 1], y + rh / 2, x, y + rh / 2)
    return save_fig(fig, path)


# ------------------------------------------------------------------ section 1.2 and 2.1
def rq_map(path: Path) -> Path:
    """Research questions, hypotheses, experiments, the result that would falsify each and where it is answered."""
    rows = [
        [
            "RQ1\nWhich model family\nranks failure risk best,\nand is the gap real?",
            "H1: boosting ≥ bagging\n> linear; gaps small\nrelative to CV noise",
            "Nine families, tuning,\nnested CV, paired\ntests",
            "Falsified if corrected\nt-test and bootstrap CIs\nseparate the families",
            "Sections 3.1,\n3.3 and 4",
        ],
        [
            "RQ2\nDoes feature selection\nor pruning help? Which\nfeatures stay stable?",
            "H2: selection helps the\nlinear model more\nthan the trees",
            "Selectors inside folds,\n60-pipeline ablation",
            "Falsified if paired tests\nat k = 30 show no gain\nbeyond CV noise",
            "Section 3.3;\nAppendices F, G",
        ],
        [
            "RQ3\nHow do thresholds, cost\nand calibration change\nwith the cost ratio r?",
            "H3: thresholds track\n1/(1+r) and cut cost\nversus the 0.5 default",
            "Out-of-fold\nthresholds, frozen,\nthen tested",
            "Falsified if the CI of\nthe saving versus 0.5\nincludes zero (r > 1)",
            "Section 4;\nAppendix J",
        ],
    ]
    return _table_diagram(
        path,
        ["Question", "Hypothesis", "Experiment", "Falsification test", "Answered in"],
        rows,
        [0.19, 0.18, 0.17, 0.19, 0.12],
        (6.8, 3.0),
    )


def eda_plan(path: Path) -> Path:
    """The four EDA questions, the evidence gathered, the modelling decision each drives and where it is answered."""
    rows = [
        [
            "(a) Imbalance and\nmetric distortion",
            "Class counts and\ntrivial classifiers",
            "PR-AUC and cost;\nstratified folds",
            "Sections 1.3, 2.3;\nAppendix B",
        ],
        [
            "(b) Separating and\ncollinear features",
            "Cliff's δ, Holm tests,\nclustered |r|",
            "Pruning and selection\nstudy (RQ2)",
            "Section 2.3;\nAppendix B",
        ],
        [
            "(c) Heavy tails and\noutlier handling",
            "Skewness before and\nafter winsorising;\nscale audit",
            "Scale-robust trees;\nanomaly-count feature",
            "Section 2.3;\nAppendices A, F",
        ],
        [
            "(d) Leakage and\nredundant columns",
            "Integrity audit,\nseparation and |r| checks",
            "In-fold selection;\ndrop constant column",
            "Section 2.3;\nAppendices A, C",
        ],
    ]
    return _table_diagram(
        path,
        ["EDA question", "Evidence gathered", "Modelling decision", "Answered in"],
        rows,
        [0.23, 0.24, 0.24, 0.17],
        (6.6, 3.0),
    )


# ------------------------------------------------------------------ section 3.4
def ci_vs_failures(pred: pd.DataFrame, seed: int, n_boot: int, path: Path) -> Path:
    """Width of the bootstrap interval of test PR-AUC when only a share of the test failures is used."""
    y, p = pred["y"].to_numpy(), pred["vote"].to_numpy()
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    rows = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        sp = rng.choice(pos, int(round(len(pos) * frac)), replace=False)
        sn = rng.choice(neg, int(round(len(neg) * frac)), replace=False)
        vals = []
        for _ in range(n_boot):
            idx = np.r_[rng.choice(sp, len(sp)), rng.choice(sn, len(sn))]
            vals.append(average_precision_score(y[idx], p[idx]))
        point = average_precision_score(y[np.r_[sp, sn]], p[np.r_[sp, sn]])
        lo, hi = np.percentile(vals, [2.5, 97.5])
        rows.append((len(sp), point, lo, hi))
    d = pd.DataFrame(rows, columns=["n", "pr", "lo", "hi"])
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    ax.errorbar(
        d["n"],
        d["pr"],
        yerr=[d["pr"] - d["lo"], d["hi"] - d["pr"]],
        fmt="o-",
        color=NAVY,
        capsize=4,
        lw=1.2,
        ms=5,
    )
    for n, _pr, lo, hi in d.itertuples(index=False):
        ax.text(n, hi + 0.012, f"width {hi - lo:.2f}", ha="center", fontsize=7.5, color=NAVY)
    ax.set_xticks(d["n"])
    ax.set_xlabel("Failures in the evaluated subsample of the test set")
    ax.set_ylabel("Test PR-AUC with\n95% bootstrap interval")
    ax.set_xlim(d["n"].min() - 6, d["n"].max() + 6)
    ax.set_ylim(max(0, d["lo"].min() - 0.05), d["hi"].max() + 0.07)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save_fig(fig, path)


# ------------------------------------------------------------------ section 4 (improvements)
def improvements_figure(t13: pd.DataFrame, path: Path) -> Path:
    """Change in CV PR-AUC for each improvement prototype against one fold standard deviation."""
    d = t13.copy()
    d["delta"] = d["Δ PR-AUC"].astype(str).str.replace("−", "-", regex=False).astype(float)
    d["sd"] = d["CV PR-AUC"].astype(str).str.split("±").str[1].astype(float)
    d["p"] = d["p (corrected)"].astype(float)
    d["label"] = d["Option (train CV only)"].str.replace(r"\s*\(.*?\)", "", regex=True)
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    y = np.arange(len(d))[::-1]
    for yi, r in zip(y, d.itertuples(index=False), strict=True):
        ax.barh(yi, 2 * r.sd, left=-r.sd, height=0.55, color=PALE, edgecolor=LGREY)
        ax.plot(r.delta, yi, "o", color=NAVY, ms=6)
        ax.text(
            r.sd + 0.006,
            yi,
            true_minus(f"Δ = {signed(r.delta)}, p = {r.p:.3f}"),
            va="center",
            fontsize=7.5,
            color=TEXT,
        )
    ax.axvline(0, color=GREY, lw=1)
    ax.set_yticks(y, d["label"])
    ax.set_xlabel("Change in CV PR-AUC; band = ± 1 fold SD")
    ax.set_xlim(-0.14, 0.21)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return save_fig(fig, path)


def selection_curves(g1: pd.DataFrame, path: Path) -> Path:
    """PR-AUC against the number of features kept, one line per selector, for the linear and tree model."""
    names = {"anova": "ANOVA", "mi": "Mutual information", "l1": "L1", "tree": "Tree importance"}
    marks = {"anova": "o", "mi": "s", "l1": "^", "tree": "D"}
    cols = {"anova": NAVY, "mi": BLUE, "l1": GREY, "tree": MID}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
    for ax, (key, title) in zip(axes, (("lr", "Logistic regression"), ("et", "Extra trees")), strict=True):
        d = g1[g1["model"] == key]
        ref = float(d.loc[d["method"] == "all", "pr_auc_mean"].iloc[0])
        for m in names:
            r = d[(d["method"] == m) & pd.to_numeric(d["k"], errors="coerce").notna()].copy()
            r["k"] = r["k"].astype(int)
            r = r.sort_values("k")
            ax.plot(r["k"], r["pr_auc_mean"], marker=marks[m], ms=4, lw=1.4, color=cols[m], label=names[m])
        ax.axhline(ref, color=TEXT, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([5, 10, 20, 45, 93], ["5", "10", "20", "45", "93"])
        ax.set_xlabel("Features kept (k)")
        ax.set_title(f"{title} (dashed: all 94 = {ref:.3f})", fontsize=9, color=NAVY)
    axes[0].set_ylabel("CV PR-AUC (mean of 10 folds, 5×2)")
    axes[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    return save_fig(fig, path)


# ------------------------------------------------------------------ section 5.1 and appendix L
def _wilson(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for k events out of n (default 95%)."""
    ph = k / np.maximum(n, 1)
    den = 1 + z**2 / np.maximum(n, 1)
    centre = (ph + z**2 / (2 * np.maximum(n, 1))) / den
    half = z * np.sqrt(ph * (1 - ph) / np.maximum(n, 1) + z**2 / (4 * np.maximum(n, 1) ** 2)) / den
    return centre - half, centre + half


def band_table(pred: pd.DataFrame, thr: dict[str, float]) -> pd.DataFrame:
    """Firms, failures and observed failure rate in the five risk bands set by the frozen thresholds."""
    p, y = pred["vote"].to_numpy(), pred["y"].to_numpy()
    cuts = [0.0, thr["20:1"], thr["10:1"], thr["5:1"], thr["1:1"], 1.01]
    names = ["Low", "Watch", "Elevated", "High", "Very high"]
    rows = []
    for name, lo, hi in zip(names, cuts[:-1], cuts[1:], strict=True):
        m = (p >= lo) & (p < hi)
        rows.append((name, lo, int(m.sum()), int(y[m].sum())))
    d = pd.DataFrame(rows, columns=["band", "from", "firms", "failures"])
    d["rate"] = d["failures"] / d["firms"].clip(lower=1)
    d["lo"], d["hi"] = _wilson(d["failures"].to_numpy(float), d["firms"].to_numpy(float))
    return d


def risk_bands(pred: pd.DataFrame, thr: dict[str, float], path: Path) -> Path:
    """Firms per risk band (left) and the failure rate observed in each band (right)."""
    d = band_table(pred, thr)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    cols = [LGREY, SKY, MID, BLUE, NAVY]
    x = np.arange(len(d))
    axes[0].bar(x, d["firms"], color=cols)
    for xi, n in zip(x, d["firms"], strict=True):
        axes[0].text(xi, n, f"{n:,}", ha="center", va="bottom", fontsize=7)
    edges = [thr["20:1"], thr["10:1"], thr["5:1"], thr["1:1"]]
    ranges = [
        f"<{edges[0]:.3f}",
        f"{edges[0]:.3f}–\n{edges[1]:.3f}",
        f"{edges[1]:.3f}–\n{edges[2]:.3f}",
        f"{edges[2]:.3f}–\n{edges[3]:.3f}",
        f"≥{edges[3]:.3f}",
    ]
    ticks = [f"{b}\n{r}" for b, r in zip(d["band"], ranges, strict=True)]
    axes[0].set_xticks(x, ticks, fontsize=6.5)
    axes[0].set_ylabel("Test firms")
    axes[0].set_yscale("log")
    axes[0].set_ylim(5, 6000)
    axes[0].set_title("(a) Firms per band", fontsize=9, loc="left")
    axes[1].bar(x, d["rate"] * 100, color=cols)
    axes[1].errorbar(
        x,
        d["rate"] * 100,
        yerr=[(d["rate"] - d["lo"]) * 100, (d["hi"] - d["rate"]) * 100],
        fmt="none",
        ecolor=TEXT,
        capsize=3,
        lw=1,
    )
    base = pred["y"].mean() * 100
    axes[1].axhline(base, color=GREY, ls="--", lw=1)
    axes[1].text(-0.4, base + 3, f"base {base:.1f}%", ha="left", fontsize=6.5, color=GREY)
    axes[1].set_xticks(x, ticks, fontsize=6.5)
    axes[1].set_ylabel("Observed failure rate (%)")
    axes[1].set_title("(b) Failure rate (95% Wilson interval)", fontsize=9, loc="left")
    for a in axes:
        a.grid(axis="x", visible=False)
    fig.tight_layout()
    return save_fig(fig, path)


def pilot_roadmap(path: Path) -> Path:
    """Staged pilot: each step, the pass condition that opens the next one, and what happens on failure."""
    fig, ax = _canvas(6.8, 2.9)
    steps = [
        "1  Agree\ncost ratio r and\n95 definitions",
        "2  Shadow mode\nfor one quarter;\nscores logged",
        "3  Compare\nout-of-time recall,\nprecision, calibration",
        "4  Go live:\nreview every alert\nand log each decision",
        "5  Monitor: alert rate,\ncalibration slope,\nPR-AUC; recalibrate",
    ]
    passes = [
        "Sign-off by the\ncredit committee",
        "Alert rate within\ntwo points of expected",
        "Inside the test\nintervals of Section 4",
        "A recorded human\ndecision per alert",
        "No trigger breached\n(Appendix L)",
    ]
    w, y, h = 0.178, 0.60, 0.34
    xs = [0.012 + i * 0.1975 for i in range(5)]
    for i, (x, lab, ok) in enumerate(zip(xs, steps, passes, strict=True)):
        dark = i in (1, 3)
        _box(ax, x, y, w, h, lab, fc=NAVY if dark else PALE, tc="white" if dark else TEXT, fs=6.4)
        if i:
            _arrow(ax, xs[i - 1] + w, y + h / 2, x, y + h / 2)
        _arrow(ax, x + w / 2, y, x + w / 2, y - 0.07)
        _box(ax, x, 0.27, w, 0.26, "Pass condition:\n" + ok, fc="white", ec=NAVY, fs=6.2)
    ax.text(
        0.012,
        0.12,
        "If a pass condition fails: retrain, revise the cost ratio or stop; the decision is recorded.",
        fontsize=7,
        color=GREY,
        va="center",
    )
    return save_fig(fig, path)


# ------------------------------------------------------------------ section 5.2 and appendix K
def course_map(path: Path, evidence: pd.DataFrame) -> Path:
    """Each Kaggle Learn course, the project decision it changed, the measured evidence and where it is."""
    import textwrap

    def wrap(text: str, width: int) -> str:
        """Wrap text to a width without splitting long words."""
        return "\n".join(textwrap.wrap(text, width, break_long_words=False))

    decisions = [
        "Locked test set;\nPR-AUC, not accuracy",
        "Every fitted step in the\nfold; shuffled labels",
        "Features as hypotheses:\nselection, no PCA",
        "Permutation importance\nand SHAP, with caveats",
        "Model card; every\nalert reviewed",
    ]
    rows = [
        [
            wrap(str(r["Course"]), 15),
            dec,
            wrap(str(r["Measured evidence"]), 36),
            str(r["Where"]).replace("; ", ";\n"),
        ]
        for (_, r), dec in zip(evidence.iterrows(), decisions, strict=True)
    ]
    return _table_diagram(
        path,
        ["Kaggle Learn course", "Decision it changed", "Measured evidence", "Where"],
        rows,
        [0.16, 0.19, 0.30, 0.22],
        (6.8, 4.4),
    )


def shuffled_evidence(
    base_rate: float, shuf_mean: float, shuf_max: float, real_cv: float, path: Path
) -> Path:
    """Real labels against permuted labels and the no-skill value (PR-AUC, training CV)."""
    labels = ["No skill\n(base rate)", "Shuffled labels\n(bar: mean; whisker: max)", "Real labels\n(CV)"]
    vals = [base_rate, shuf_mean, real_cv]
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    ax.bar(labels, vals, color=[LGREY, SKY, NAVY], width=0.55)
    ax.errorbar(
        [1], [shuf_mean], yerr=[[0], [shuf_max - shuf_mean]], fmt="none", ecolor=TEXT, capsize=7, lw=1.2
    )
    for i, v in enumerate(vals):
        if i == 1:  # label above the whisker, naming both the mean and the maximum
            ax.text(
                i, shuf_max + 0.02, f"mean {v:.3f}, max {shuf_max:.3f}", ha="center", fontsize=8, color=TEXT
            )
        else:
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8, color=TEXT)
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, real_cv * 1.25)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save_fig(fig, path)


def skills_matrix(path: Path) -> Path:
    """Competencies taken from the five courses and where the project uses them (● main, ○ supporting)."""
    courses = ["Intro to\nML", "Intermediate\nML", "Feature\nEng.", "ML\nExplain.", "AI\nEthics"]
    step = 1.5
    rows = [
        ("Hold-out evaluation", [2, 1, 0, 0, 0], "Sections 2.2, 4"),
        ("Tree models and boosting", [2, 1, 0, 0, 0], "Section 3.1"),
        ("Pipelines and cross-validation", [0, 2, 0, 0, 0], "Section 3.3"),
        ("Leakage control", [0, 2, 0, 0, 0], "Section 2.3(d); Appendix C"),
        ("Feature construction", [0, 0, 2, 0, 0], "Sections 2.3(c), 3.4"),
        ("Feature selection", [0, 0, 2, 0, 0], "Section 3.3; Appendix G"),
        ("Permutation importance", [0, 0, 0, 2, 0], "Section 4; Appendix H"),
        ("SHAP values", [0, 0, 0, 2, 0], "Section 4; Appendix H"),
        ("Fairness and documentation", [0, 0, 0, 0, 2], "Section 4; Appendix L"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    ax.set_xlim(-3.1, len(courses) * step + 3.0)
    ax.set_ylim(len(rows) + 0.2, -1.6)
    ax.axis("off")
    for j, c in enumerate(courses):
        ax.text(
            j * step + 0.6, -1.0, c, ha="center", va="center", fontsize=7.5, color=NAVY, fontweight="bold"
        )
    ax.text(
        len(courses) * step + 0.3,
        -1.0,
        "Where used",
        ha="left",
        va="center",
        fontsize=7.5,
        color=NAVY,
        fontweight="bold",
    )
    for i, (name, marks, where) in enumerate(rows):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, xmin=0, xmax=1, color=PALE, zorder=0)
        ax.text(-3.0, i, name, ha="left", va="center", fontsize=7.5, color=TEXT)
        for j, m in enumerate(marks):
            if m == 2:
                ax.plot(j * step + 0.6, i, "o", color=NAVY, ms=7)
            elif m == 1:
                ax.plot(j * step + 0.6, i, "o", mfc="white", mec=NAVY, ms=7)
        ax.text(len(courses) * step + 0.3, i, where, ha="left", va="center", fontsize=7, color=GREY)
    ax.text(-3.0, len(rows) + 0.05, "● main source   ○ supporting", fontsize=7, color=GREY, va="center")
    return save_fig(fig, path)


# ------------------------------------------------------------------ appendix C and L
def test_lock(path: Path) -> Path:
    """States of the test file: locked, frozen, unlocked and logged; editing the frozen file re-locks it."""
    fig, ax = _canvas(6.6, 2.3)
    labels = [
        "1  Locked\nload_test() raises\nTestSetLockedError",
        "2  Freeze\nwrite final_config.json\nand its SHA-256",
        "3  Unlocked\none scoring access,\nthen read-only analyses",
        "4  Logged\ntime, hash prefix\nand purpose",
    ]
    w, h, y = 0.215, 0.42, 0.5
    xs = [0.015 + i * 0.245 for i in range(4)]
    for i, (x, lab) in enumerate(zip(xs, labels, strict=True)):
        dark = i in (0, 2)
        _box(ax, x, y, w, h, lab, fc=NAVY if dark else PALE, tc="white" if dark else TEXT, fs=6.8)
        if i:
            _arrow(ax, xs[i - 1] + w, y + h / 2, x, y + h / 2)
    _box(
        ax,
        0.28,
        0.04,
        0.44,
        0.26,
        "Edit the frozen file: the hash no longer\nmatches and the test file locks again",
        fc="white",
        ec=NAVY,
        fs=6.8,
    )
    _arrow(ax, xs[2] + w / 2, y, xs[2] + w / 2, 0.30)
    ax.plot([0.28, xs[0] + w / 2], [0.17, 0.17], color=NAVY, lw=1.1)
    _arrow(ax, xs[0] + w / 2, 0.17, xs[0] + w / 2, y)
    return save_fig(fig, path)


def monitoring_triggers(n: dict, path: Path) -> Path:
    """Proposed monitoring triggers (design proposals) against the values observed on the test set."""
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 3.0))
    alerts = float(n["test.r10.alerts"])
    panels = [
        ("Alert rate (per 1,000 firms)", alerts, None, None, alerts - 20, alerts + 20),
        (
            "Calibration slope",
            float(n["test.calib_slope"]),
            float(n["test.calib_slope_lo"]),
            float(n["test.calib_slope_hi"]),
            0.8,
            1.2,
        ),
        (
            "PR-AUC (alarm if below the lower bound)",
            float(n["test.vote.pr_auc"]),
            float(n["test.vote.pr_auc_lo"]),
            float(n["test.vote.pr_auc_hi"]),
            float(n["test.vote.pr_auc_lo"]),
            None,
        ),
    ]
    for ax, (title, val, lo, hi, tlo, thi) in zip(axes, panels, strict=True):
        span = [v for v in (lo, hi, tlo, thi, val) if v is not None]
        pad = (max(span) - min(span)) * 0.25 or 1
        xmin, xmax = min(span) - pad, max(span) + pad
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(0, 1)
        ax.axvspan(tlo if tlo is not None else xmin, thi if thi is not None else xmax, color=PALE)
        for t in (tlo, thi):
            if t is not None:
                ax.axvline(t, color=NAVY, ls="--", lw=1)
        if lo is not None:
            ax.plot([lo, hi], [0.5, 0.5], color=NAVY, lw=2)
        ax.plot(val, 0.5, "o", color=NAVY, ms=6)
        ax.set_yticks([])
        ax.set_title(title, fontsize=8, loc="left", color=TEXT, pad=2)
        ax.tick_params(labelsize=7)
        ax.grid(False)
    axes[-1].set_xlabel(
        "Shaded: no action needed (proposed triggers); dot and bar: test value and 95% interval", fontsize=7
    )
    fig.tight_layout(h_pad=0.5)
    return save_fig(fig, path)


def scope_diagram(path: Path) -> Path:
    """Intended and out-of-scope uses of the model, from the model card."""
    fig, ax = _canvas(6.4, 2.5)
    ax.text(0.25, 0.94, "Intended use", ha="center", fontsize=8.5, color=NAVY, fontweight="bold")
    ax.text(0.75, 0.94, "Out of scope", ha="center", fontsize=8.5, color=NAVY, fontweight="bold")
    left = [
        "Rank firms for human financial review",
        "Set the alert line from the lender's cost ratio r",
        "Monitor alert rate and calibration over time",
    ]
    right = [
        "Automatic refusal, pricing or termination",
        "Unlisted SMEs, other countries or periods",
        "Any decision about individuals",
    ]
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        y = 0.62 - i * 0.28
        _box(ax, 0.02, y, 0.46, 0.22, a, fc=PALE, fs=7)
        _box(ax, 0.52, y, 0.46, 0.22, b, fc="white", ec=NAVY, fs=7)
    return save_fig(fig, path)
