"""Figures for the paper. Values for E11-E14 come from jeval_v2/EXPERIMENT_LOG.md; Figure 1b and Figure 5 come
from capstone/analysis/*.json, computed from the saved E11 files by capstone/analysis/e11_settings_check.py.
Run: python capstone/figures/make_figures.py   (writes fig*.pdf and fig*.png next to this file)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
ANALYSIS = HERE.parent / "analysis"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "lines.linewidth": 1.0, "lines.markersize": 4, "legend.frameon": False, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "savefig.dpi": 300, "pdf.fonttype": 42})
C = plt.rcParams["axes.prop_cycle"].by_key()["color"]  # matplotlib default cycle
FULL, HALF = 5.5, 2.7  # inches: text width and half of it


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}")
    plt.close(fig)


def forest(ax, labels, est, lo, hi, color="k", marker="o", offset=0.0, label=None):
    y = np.arange(len(labels))[::-1] + offset
    est, lo, hi = map(np.asarray, (est, lo, hi))
    ax.errorbar(est, y, xerr=[est - lo, hi - est], fmt=marker, color=color, ms=3.5, capsize=2, elinewidth=0.8,
                label=label)
    ax.set_yticks(np.arange(len(labels))[::-1], labels)


# Figure 1. E11: (a) paired F1 differences; (b) top-two cosine gap, segments where the rules agree vs disagree
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 1.9), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.55})
rows = [("EPE $-$ cosine", .0031, -.0083, .0119), ("EPE $-$ random", .0052, -.0080, .0153),
        ("cosine $-$ random", .0021, -.0109, .0163), ("EPE $-$ first", .0046, -.0094, .0178)]
forest(a, *zip(*rows))
a.axvline(0, color="0.5", lw=0.6, ls="--")
a.set_xlabel(r"$\Delta$ mean token F1 (95% CI)")
a.set_title("(a) Selection rules", loc="left")
gaps = json.loads((ANALYSIS / "e11_gaps.json").read_text())
for agree, col, name in ((True, C[0], "rules agree"), (False, C[1], "rules disagree")):
    g = np.sort([r["gap"] for r in gaps if r["gap"] is not None and r["agree"] == agree])
    b.step(g, np.arange(1, len(g) + 1) / len(g), where="post", color=col, label=f"{name} ($n$={len(g)})")
b.set_xscale("log")
b.set_xlabel(r"top-two cosine gap $d(c_2)-d(c_1)$")
b.set_ylabel("cumulative share")
b.set_title("(b) Disagreements are near-ties", loc="left")
b.legend(loc="upper left")
save(fig, "fig1_e11")

# Figure 2. E12: lens agreement with the final label by layer (Qwen3-8B, 36 layers)
layers = [20, 24, 25, 26, 28, 30, 32, 34, 36]
fig, ax = plt.subplots(figsize=(HALF + 0.4, 2.0))
for (name, ys), col, m in zip([("J-lens, answer position", [.69, .93, .88, .89, .88, .89, .86, .94, 1.]),
                               ("J-lens, all targets", [.08, .09, .53, .72, .72, .92, .81, .92, 1.]),
                               ("logit lens", [.04, .06, .15, .20, .34, .78, .80, .95, 1.])], C, "os^"):
    ax.plot(layers, ys, marker=m, color=col, label=name, ms=3)
ax.set_xlabel("layer")
ax.set_ylabel("agreement with final label")
ax.set_ylim(0, 1.03)
ax.set_xticks(layers)
ax.legend(loc="lower right")
save(fig, "fig2_e12")

# Figure 3. E13: effect of appending the rule sentence, paired by rule (28 rules)
labels = ["kept: fact", "kept: hedged fact", "yes: fact", "yes: hedged fact"]
fig, ax = plt.subplots(figsize=(HALF + 0.4, 1.9))
forest(ax, labels, [.116, .112, .183, .304], [.036, .045, .049, .165], [.196, .188, .313, .442],
       color=C[0], offset=0.12, label="made-up object")
forest(ax, labels, [.085, .089, .112, .174], [.045, .018, .031, .076], [.138, .152, .196, .286],
       color=C[1], marker="s", offset=-0.12, label="real object")
ax.axvline(0, color="0.5", lw=0.6, ls="--")
ax.set_xlabel(r"$\Delta$ share of compressions (95% CI)")
ax.legend(loc="upper right")
save(fig, "fig3_e13")

# Figure 4. E14: needed-turn AUC by signal (leave-one-conversation-out); no interval was logged for layer 0
rows = [("compressor's keeping", .470, .443, .490), ("surface features", .748, .735, .764),
        ("tf-idf words", .756, .738, .774), ("probe, layer 0", .835, .835, .835), ("probe, layer 15", .871, .853, .890)]
fig, ax = plt.subplots(figsize=(HALF + 0.4, 1.8))
forest(ax, *zip(*rows))
ax.axvline(0.5, color="0.5", lw=0.6, ls="--")
ax.set_xlabel("AUC, needed vs. not needed (95% CI)")
ax.set_xlim(0.4, 0.92)
save(fig, "fig4_e14")

# Figure 5 (appendix). E11 best-of-k using the first k samples, no length band
check = json.loads((ANALYSIS / "e11_settings_check.json").read_text())
ks = sorted(int(k) for k in check["best_of_k"])
dist = [check["best_of_k"][str(k)]["mean_cosine_distance_of_cosine_pick"] for k in ks]
agree = [check["best_of_k"][str(k)]["cosine_epe_agree"] for k in ks]
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 1.7), gridspec_kw={"wspace": 0.4})
a.plot(ks, dist, marker="o", color="k", ms=3)
a.set_xlabel("candidates $k$")
a.set_ylabel("mean cosine distance of pick")
a.set_title("(a) Diminishing returns", loc="left")
b.plot(ks, agree, marker="o", color="k", ms=3)
b.set_xlabel("candidates $k$")
b.set_ylabel("cosine/EPE same pick")
b.set_title("(b) Agreement falls with $k$", loc="left")
for ax in (a, b):
    ax.set_xticks(ks)
save(fig, "fig5_best_of_k")
print("wrote", sorted(p.name for p in HERE.glob("fig*.p*")))
