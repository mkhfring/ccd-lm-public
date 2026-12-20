"""
Figures for the IST paper (25 Nov 2026), built from eval/*.csv so that they update with the data.
Writes vector PDFs (and PNG previews) to <paper repo>/images/:
  fig_seeds.pdf      forest plot: KD-pj - SFT-r per training seed (strict F1 and PR-AUC, 95% intervals)
  fig_cost.pdf       median generated tokens per pair (log scale), share of generations at the limit
  fig_prevalence.pdf precision and false alarms at 1% clone prevalence
  fig_hardneg.pdf    false-positive rate on original vs hard negatives
  fig_threshold.pdf  strict F1 at the natural decision point vs a threshold tuned on validation data
Colour follows the kind of condition in every figure (validated palette, see the dataviz method):
label-only (SFT-r, CLS) blue, trace-first KD orange, label-first KD violet, SFT-a aqua, base/prompted grey.
Usage: python paper/make_figures.py [--out DIR]
"""
import argparse, csv, pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.scale import FuncScale  # noqa: E402,F401
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent.parent
EVAL = HERE / "eval"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#ffffff"
BLUE, ORANGE, AQUA, VIOLET, GREY, GREY2 = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8986", "#52514e"
TESTS = [("test_same_Java_Python", "Java–Python SD"), ("test_different_Java_Python", "Java–Python DD"),
         ("test_different_Rust_Ruby", "Rust–Ruby DD")]
SHAPES = ["o", "s", "^"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "figure.dpi": 150})

# model key -> (label, colour, filled marker?)
MODELS = {
    "base-phi": ("Phi-3 base", GREY, True), "base-phi/gp": ("Phi-3 base, guided prompt", GREY, False),
    "kd-pj-phi": ("Phi-3 KD-pj", ORANGE, True), "sft-r-pj-phi": ("Phi-3 SFT-r", BLUE, True),
    "sft-a-pj-phi": ("Phi-3 SFT-a", AQUA, True),
    "base-qwen": ("Qwen base", GREY, True), "base-qwen/gp": ("Qwen base, guided prompt", GREY, False),
    "kd-pj-qwen": ("Qwen KD-pj (full-seq)", ORANGE, False), "sft-r-pj-qwen": ("Qwen SFT-r (full-seq)", BLUE, False),
    "kd-pj-qwen-ao": ("Qwen KD-pj (answer-only)", ORANGE, True), "sft-r-pj-qwen-ao": ("Qwen SFT-r (answer-only)", BLUE, True),
    "sft-a-pj-qwen-ao": ("Qwen SFT-a (answer-only)", AQUA, True), "cls-qwen-pj-s42": ("Qwen CLS", BLUE, False),
    "kd-pj-qwen-lf-ao": ("Qwen KD-lf (label first)", VIOLET, True),
    "kd-pj-qwen-q32-ao": ("Qwen KD-q32 (Qwen3-32B)", ORANGE, False), "sft-r-pj-qwen-q32-ao": ("Qwen SFT-r-q32 (Qwen3-32B)", BLUE, False),
    "qwen3-4b": ("Qwen3-4B (off-the-shelf)", GREY2, False), "unixcoder-pj-ps": ("UniXcoder (encoder)", GREY2, True),
}


def rows(name):
    return list(csv.DictReader(open(EVAL / name)))


def style(ax, xlabel=None):
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK)


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def dot(ax, x, y, key, ms=5.5, zorder=3):
    _, c, filled = MODELS[key]
    ax.plot(x, y, "o", ms=ms, mfc=c if filled else SURF, mec=c, mew=1.4, zorder=zorder)


# --------------------------------------------------------------------------- seeds (forest)
def fig_seeds(out):
    C = [r for r in rows("seed_contrasts.csv") if r["family"].startswith("G-seed")]
    order = [("KD-pj Phi", "Phi-3"), ("KD-pj-AO Qwen", "Qwen (answer-only)")]
    labels, keys = [], []
    for fam, stu in order:
        for s in ("s42", "s43", "s44"):
            labels.append(f"{stu}, seed {s[1:]}")
            keys.append(f"{fam} {s}")
    y = np.arange(len(keys))[::-1] + np.repeat([0.5, 0], 3)  # small gap between students
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.9), sharey=True)
    for row, (met, title) in enumerate([("f1", "Δ strict F1 (KD-pj − SFT-r)"), ("pr_auc", "Δ PR-AUC (KD-pj − SFT-r)")]):
        for col, (t, tl) in enumerate(TESTS):
            ax = axes[row, col]
            for yi, k in zip(y, keys):
                r = next(x for x in C if x["test"] == t and x["a"] == k)
                d, lo, hi = float(r[f"d_{met}"]), float(r[f"d_{met}_lo"]), float(r[f"d_{met}_hi"])
                sig = hi < 0 or lo > 0
                ax.plot([lo, hi], [yi, yi], color=INK2, lw=1.2, solid_capstyle="round", zorder=2)
                ax.plot(d, yi, "o", ms=5.5, mfc=INK if sig else SURF, mec=INK, mew=1.2, zorder=3)
            ax.axvline(0, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
            ax.set_xlim(-0.5, 0.12)
            style(ax, title if col == 1 else None)
            if row == 0:
                ax.set_title(tl, fontsize=8.5, color=INK)
            ax.set_yticks(y)
            ax.set_yticklabels(labels)
    handles = [Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="interval excludes 0"),
               Line2D([], [], marker="o", ls="", mfc=SURF, mec=INK, label="interval includes 0 (tie)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out, "fig_seeds")


# --------------------------------------------------------------------------- cost (bar chart)
def fig_cost(out):
    M = rows("metrics.csv")
    spec = [("base-phi", "paper", "force"), ("kd-pj-phi", "paper", "force"), ("sft-r-pj-phi", "train", "gen_lenient"),
            ("base-qwen", "paper", "force"), ("kd-pj-qwen", "paper", "force"), ("sft-r-pj-qwen", "train", "gen_lenient"),
            ("kd-pj-qwen-ao", "paper", "force"), ("sft-r-pj-qwen-ao", "train", "gen_lenient")]
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    y = np.arange(len(spec))[::-1]
    for yi, (k, pr, rule) in zip(y, spec):
        meds, caps = [], []
        for t, _ in TESTS:
            r = next(x for x in M if x["model"] == k and x["prompt"] == pr and x["rule"] == rule and x["test"] == t)
            meds.append(float(r["gen_tokens_median"])); caps.append(100 * float(r["gen_capped_share"]))
        v = float(np.median(meds))
        _, c, filled = MODELS[k]
        ax.barh(yi, v, height=0.62, color=c if filled else SURF, edgecolor=c, linewidth=1.3, zorder=3)
        lab = f"{v:,.0f}" + (f"   ({min(caps):.1f}–{max(caps):.1f}% reach the limit)" if max(caps) >= 1 else "")
        ax.text(v + 14, yi, lab, va="center", fontsize=7.5, color=INK2)
    ax.set_xlim(0, 1550)
    ax.set_xticks([0, 250, 500, 750, 1000])
    ax.set_xticklabels(["0", "250", "500", "750", "1,000"])
    ax.set_yticks(y)
    ax.set_yticklabels([MODELS[k][0] for k, _, _ in spec])
    style(ax, "Median generated tokens per test pair (median over the three test files)")
    fig.tight_layout()
    save(fig, out, "fig_cost")


# --------------------------------------------------------------------------- prevalence (line chart)
def fig_prevalence(out):
    M, L = rows("metrics.csv"), rows("r17_r11_metrics.csv")
    spec = [("base-qwen", "paper", "force", "Qwen base", GREY, "-"),
            ("base-qwen", "gp", "force", "Qwen base, guided prompt", GREY, (0, (4, 2))),
            ("kd-pj-qwen-ao", "paper", "force", "KD-pj (answer-only)", ORANGE, "-"),
            ("kd-pj-qwen-lf-ao", "train", "gen_first", "KD-lf (label first)", VIOLET, "-"),
            ("sft-r-pj-qwen-ao", "train", "gen_lenient", "SFT-r (answer-only)", BLUE, "-"),
            ("sft-a-pj-qwen-ao", "train", "gen_lenient", "SFT-a (answer-only)", AQUA, "-")]
    pis = np.array([0.5, 0.2, 0.1, 0.05, 0.02, 0.01])
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.9), sharey=True)
    for ax, (t, tl) in zip(axes, TESTS):
        for k, pr, rule, lab, c, ls in spec:
            if k == "kd-pj-qwen-lf-ao":
                r = next(x for x in L if x["model"] == k and x["rule"] == rule and x["test"] == t)
                tpr, fpr = float(r["recall"]) * float(r["coverage"]), float(r["fpr"])
            else:
                r = next(x for x in M if x["model"] == k and x["prompt"] == pr and x["rule"] == rule and x["test"] == t)
                tpr, fpr = float(r["tpr_strict"]), float(r["fpr_strict"])
            prec = pis * tpr / (pis * tpr + (1 - pis) * fpr) if (tpr or fpr) else np.zeros_like(pis)
            ax.plot(pis, prec, color=c, ls=ls, lw=2, marker="o", ms=3.6, mfc=c, mec=SURF, mew=0.8, label=lab,
                    zorder=3, clip_on=False)
        ax.set_xscale("log")
        ax.set_xlim(0.55, 0.009)
        ax.set_xticks(pis)
        ax.set_xticklabels(["50%", "20%", "10%", "5%", "2%", "1%"])
        ax.minorticks_off()
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_title(tl, fontsize=8.5, color=INK)
    axes[0].set_ylabel("Expected precision")
    axes[1].set_xlabel("Clone prevalence among candidate pairs")
    h, lbl = axes[0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, out, "fig_prevalence")


# --------------------------------------------------------------------------- hard negatives
def fig_hardneg(out):
    H = rows("round2_hardneg.csv")
    order = ["base-phi", "kd-pj-phi", "sft-r-pj-phi", "sft-a-pj-phi", "base-qwen", "kd-pj-qwen-ao", "kd-pj-qwen-lf-ao",
             "sft-r-pj-qwen-ao", "sft-a-pj-qwen-ao", "cls-qwen-pj-s42", "kd-pj-qwen-q32-ao", "sft-r-pj-qwen-q32-ao", "qwen3-4b"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.6), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, pair in zip(axes, ("Java-Python", "Rust-Ruby")):
        for yi, k in zip(y, order):
            r = next(x for x in H if x["model"] == k and x["pair"] == pair)
            a, b = float(r["fpr_orig"]), float(r["fpr_hard"])
            c = MODELS[k][1]
            ax.plot([a, b], [yi, yi], color=c, lw=1.6, alpha=0.7, solid_capstyle="round", zorder=2)
            ax.plot(a, yi, "o", ms=5, mfc=SURF, mec=c, mew=1.3, zorder=3, clip_on=False)
            ax.plot(b, yi, "o", ms=5.5, mfc=c, mec=c, mew=1.3, zorder=4, clip_on=False)
        ax.set_xscale("function", functions=(np.sqrt, np.square))
        ax.set_xlim(0, 0.7)
        ax.set_xticks([0, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6])
        ax.set_xticklabels(["0", ".01", ".05", ".10", ".20", ".40", ".60"])
        ax.set_title(pair.replace("-", "–"), fontsize=8.5, color=INK)
        style(ax, "False-positive rate (√ scale)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([MODELS[k][0] for k in order])
    handles = [Line2D([], [], marker="o", ls="", mfc=SURF, mec=INK, label="original negatives"),
               Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="hard negatives")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.6, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, out, "fig_hardneg")


# --------------------------------------------------------------------------- threshold
def fig_threshold(out):
    T = rows("round2_thresholds.csv")
    nat_override = {("base-phi", "same_Java_Python"): 0.693, ("sft-r-pj-phi", "same_Java_Python"): 0.857}  # = Table 5 rounding
    order = ["base-phi", "kd-pj-phi", "sft-r-pj-phi", "base-qwen", "kd-pj-qwen-ao", "kd-pj-qwen-lf-ao", "sft-r-pj-qwen-ao",
             "cls-qwen-pj-s42", "kd-pj-qwen-q32-ao", "sft-r-pj-qwen-q32-ao"]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 3.3), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, (t, tl) in zip(axes, TESTS):
        tt = t[5:]
        for yi, k in zip(y, order):
            r = next(x for x in T if x["model"] == k)
            a = nat_override.get((k, tt), float(r[f"{tt}_f1_natural"])); b = float(r[f"{tt}_f1_tuned"])
            c = MODELS[k][1]
            ax.annotate("", xy=(b, yi), xytext=(a, yi), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.3, alpha=0.75,
                                                                          shrinkA=3, shrinkB=3, mutation_scale=7), zorder=2)
            ax.plot(a, yi, "o", ms=5, mfc=SURF, mec=c, mew=1.3, zorder=3)
            ax.plot(b, yi, "o", ms=5.5, mfc=c, mec=c, mew=1.3, zorder=4)
        ax.set_xlim(0.45, 1.0)
        ax.set_title(tl, fontsize=8.5, color=INK)
        style(ax, "Strict F1" if t == TESTS[1][0] else None)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([MODELS[k][0] for k in order])
    handles = [Line2D([], [], marker="o", ls="", mfc=SURF, mec=INK, label="natural decision point"),
               Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="threshold tuned on validation data")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.6, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, out, "fig_threshold")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/path/to/workspace/standing-on-the-shoulder-of-gients/images")
    out = pathlib.Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig_seeds, fig_cost, fig_prevalence, fig_hardneg, fig_threshold):
        f(out)
