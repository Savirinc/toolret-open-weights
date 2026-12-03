#!/usr/bin/env python3
"""Draw the three figures. Usage: python make_figures.py <out dir with bootstrap.json> <clone path> <figures dir>

fig_gain_by_slice  from bootstrap.json (computed by per_question_bootstrap.py)
fig_stages         from the paper's tab:stages values as read from main.tex (stored in bootstrap.json, and equal to the recomputed ones)
fig_overlap        from <clone>/slices/dedup-summary.json (per-subset exact and near-copy counts)
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, CLONE, FIG = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(FIG, exist_ok=True)
res = json.load(open(os.path.join(OUT, "bootstrap.json")))

INK, MUTED, GRID = "#1a1a1a", "#555555", "#d9d9d9"
DARK, LIGHT = "#1f3a5f", "#e69f00"      # dark blue / light orange: far apart in lightness, so distinct in greyscale
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "xtick.labelsize": 8, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.titlesize": 9,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "hatch.linewidth": 0.6})
SHORT = {"question alone, all tools": "Question alone\nall tools", "question alone, per category": "Question alone\nper category",
         "question alone, per source dataset": "Question alone\nper source dataset",
         "with instruction, all tools": "With instruction\nall tools", "with instruction, per category": "With instruction\nper category",
         "with instruction, per source dataset": "With instruction\nper source dataset"}


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.03, **kw)
    plt.close(fig)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2.5, width=0.6)


def fig_gain():
    settings = res["settings"]
    look = {(sl, r["setting"], r["system"]): r for sl in ("out_of_domain", "in_domain") for r in res[sl]["rows"]}
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.7), sharey=True, sharex=True)
    off = 0.17
    for ax, system, head in zip(axes, ("Embedder", "Reranker"), ("Embedder fine-tuned", "Reranker fine-tuned")):
        ax.axvline(0, color=INK, lw=0.9, zorder=1)
        for i in range(len(settings)):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f4f4f4", zorder=0, lw=0)
        for sl, dy, col, mk, face, lab in (("out_of_domain", -off, DARK, "o", DARK, "Out of domain (32 subsets, 4,852 questions)"),
                                           ("in_domain", off, LIGHT, "s", "white", "In domain (3 subsets, 1,707 questions)")):
            rows = [look[(sl, s, system)] for s in settings]
            x = [r["diff"] for r in rows]
            err = [[r["diff"] - r["lo"] for r in rows], [r["hi"] - r["diff"] for r in rows]]
            ax.errorbar(x, [i + dy for i in range(len(settings))], xerr=err, fmt=mk, color=col, mfc=face, mec=col, mew=1.3,
                        ms=5, elinewidth=1.3, capsize=2.5, capthick=1.0, zorder=3, label=lab)
        ax.text(0.5, 1.02, head, transform=ax.transAxes, ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.xaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        clean(ax)
    axes[0].set_yticks(range(len(settings)))
    axes[0].set_yticklabels([SHORT[s] for s in settings])
    axes[0].set_ylim(len(settings) - 0.5, -0.5)
    axes[0].set_xlim(-3, 10.5)
    axes[0].set_xticks(range(-2, 11, 2))
    axes[1].tick_params(axis="y", length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(wspace=0.08, bottom=0.2)
    mid = (axes[0].get_position().x0 + axes[1].get_position().x1) / 2
    fig.text(mid, 0.105, "Change in full-pipeline nDCG@10 against neither model fine-tuned (points), with 95% interval",
             ha="center", va="center", fontsize=8.5)
    fig.legend(h, l, loc="center", ncol=2, frameon=False, bbox_to_anchor=(mid, 0.035), handletextpad=0.3, columnspacing=1.5)
    save(fig, "fig_gain_by_slice")


def fig_stages():
    names = ["BM25", "Dense", "Fused", "Fused + reranker"]
    cols = ["#d6dde6", "#9fb3c8", "#5f7f9f", DARK]           # one hue, light to dark, in pipeline order
    hatch = ["", "", "", ""]
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    w = 0.2
    for j, n in enumerate(names):
        y = [r["paper"][j] for r in res["stages"]]
        xs = [i + (j - 1.5) * w for i in range(6)]
        ax.bar(xs, y, width=w - 0.02, color=cols[j], edgecolor=INK, lw=0.4, hatch=hatch[j], label=n, zorder=2)
        if j == 3:
            for x, v in zip(xs, y):
                ax.text(x, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(6))
    ax.set_xticklabels([SHORT[r["setting"]].split("\n")[1].capitalize().replace("source dataset", "source\ndataset") for r in res["stages"]], fontsize=8.5)
    tr = ax.get_xaxis_transform()
    for x0, x1, lab in ((-0.42, 2.42, "Question alone"), (2.58, 5.42, "With instruction")):
        ax.plot([x0, x1], [-0.2, -0.2], transform=tr, color=MUTED, lw=0.7, clip_on=False)
        ax.text((x0 + x1) / 2, -0.23, lab, transform=tr, ha="center", va="top", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("nDCG@10")
    ax.set_ylim(0, 88)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    clean(ax)
    ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.03), handlelength=1.2, columnspacing=1.2, handletextpad=0.4)
    save(fig, "fig_stages")


def overlap_counts():
    per = json.load(open(os.path.join(CLONE, "slices/dedup-summary.json")))["per_subset"]
    rows = []
    for key, name in (("toolbench", "ToolBench"), ("apigen", "APIGen"), ("toolace", "ToolACE")):
        v = per[key]
        rows.append((name, v["questions"], v["matched_R1"], v["matched_any"] - v["matched_R1"]))
    rest = [v for k, v in per.items() if k not in ("toolbench", "apigen", "toolace")]
    rows.append(("Other 32 subsets", sum(v["questions"] for v in rest), sum(v["matched_R1"] for v in rest),
                 sum(v["matched_any"] - v["matched_R1"] for v in rest)))
    return rows


def fig_overlap():
    rows = overlap_counts()
    assert [r[2] for r in rows] == [744, 22, 2, 0], rows                       # paper: 768 exact
    assert sum(r[2] + r[3] for r in rows[:3]) == 1393 and rows[3][2] + rows[3][3] == 9, rows   # paper: 1,393 + 9
    fig, ax = plt.subplots(figsize=(6.5, 2.2))
    ys = range(len(rows))
    ex = [r[2] for r in rows]; nr = [r[3] for r in rows]
    ax.barh(ys, ex, height=0.6, color=DARK, edgecolor=INK, lw=0.4, label="Exact copy in the training set", zorder=2)
    ax.barh(ys, nr, left=ex, height=0.6, color="#f3d08a", edgecolor=INK, lw=0.4, hatch="////", label="Near copy only", zorder=2)
    for y, r in zip(ys, rows):
        parts = f"{r[2]:,} exact + {r[3]:,} near = {r[2] + r[3]:,} of {r[1]:,} questions"
        ax.text(r[2] + r[3] + 12, y, parts, va="center", ha="left", fontsize=8)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1650)
    ax.set_xlabel("Test questions with a copy in the training set")
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    clean(ax)
    ax.legend(frameon=False, loc="lower right", handlelength=1.4)
    save(fig, "fig_overlap")
    return rows


fig_gain(); fig_stages()
print("overlap rows (name, questions, exact, near only):", fig_overlap())
