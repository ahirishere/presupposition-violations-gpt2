"""Figures 1-11."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .circuit import STAGE1, STAGE2, label  # noqa: E402
from .stats import stars  # noqa: E402

RED, ORANGE, GRAY, GREEN, PURPLE, BLUE = (
    "#D62728", "#FF7F0E", "#7F7F7F", "#2CA02C", "#9467BD", "#1F77B4")
STYLE = {
    "font.family": "serif", "font.size": 11, "axes.labelsize": 12,
    "axes.titlesize": 13, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.1,
    "axes.spines.top": False, "axes.spines.right": False,
}
EDGE = {"edgecolor": "black", "linewidth": 0.5}
S1, S2 = [label(h) for h in STAGE1], [label(h) for h in STAGE2]


def _stars(p):
    return stars(p) or "ns"


def figure_1(d):
    fig, ax = plt.subplots(figsize=(10, 6))
    cats = ["cessation", "continuation", "habitual"]
    means = [d[c]["mean"] for c in cats]
    sems = [d[c]["sem"] for c in cats]
    ax.bar([c.title() for c in cats], means, color=[RED, ORANGE, GRAY],
           edgecolor="black", linewidth=1, yerr=sems, capsize=5)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Effect (log-probability difference)")
    ax.set_title("Behavioral Effects by Verb Category", fontweight="bold")
    for i, c in enumerate(cats):
        ax.annotate(_stars(d[c]["p"]), (i, means[i] + sems[i] + 0.1), ha="center",
                    fontsize=14, fontweight="bold")
        ax.annotate(f"d={d[c]['d']:.2f}", (i, means[i] - sems[i] - 0.3), ha="center",
                    fontsize=9, style="italic")
    top = max(means) + max(sems) + 0.5
    for right, y, key in ((1, top, "cessation_vs_continuation"),
                          (2, top + 0.4, "cessation_vs_habitual")):
        ax.plot([0, 0, right, right], [y, y + 0.15, y + 0.15, y], "k-", lw=1)
        ax.text(right / 2, y + 0.15, _stars(d[key]["p"]), ha="center", va="bottom", fontsize=10)
    ax.set_ylim(min(means) - 1, top + 1)

    box = "STATISTICAL TESTS\n" + "=" * 30 + "\n\n"
    for c in cats:
        box += (f"{c.title()} vs 0:\n  t({d[c]['n'] - 1}) = {d[c]['t']:.2f}, "
                f"p = {d[c]['p']:.2e}\n  Cohen's d = {d[c]['d']:.2f}\n\n")
    for name, key in (("Cessation vs Continuation", "cessation_vs_continuation"),
                      ("Cessation vs Habitual", "cessation_vs_habitual")):
        box += (f"{name}:\n  t = {d[key]['t']:.2f}, p = {d[key]['p']:.2e}\n"
                f"  Cohen's d = {d[key]['d']:.2f}\n\n")
    ax.text(1.02, 0.98, box[:-1], transform=ax.transAxes, fontsize=8, va="top",
            family="monospace",
            bbox={"boxstyle": "round", "facecolor": "lightyellow", "alpha": 0.8})
    fig.tight_layout()
    return fig


def figure_2(heads):
    fig, ax = plt.subplots(figsize=(7, 5))
    names = sorted(S1, key=lambda h: -heads[h]["recovery"])
    values = [heads[h]["recovery"] for h in names]
    ax.bar(names, values, color=BLUE, **EDGE)
    for i, v in enumerate(values):
        ax.annotate(f"{v:.1f}%", (i, v + 0.3), ha="center", fontsize=9)
    ax.set(ylabel="Recovery (%)", xlabel="Attention Head",
           title="Stage 1 Individual Head Recoveries")
    fig.tight_layout()
    return fig


def figure_3(d):
    fig, ax = plt.subplots(figsize=(6, 5))
    values = [d["sum"], d["combined"]]
    ax.bar(["Sum of\nIndividual", "Combined\n(Actual)"], values,
           color=[ORANGE, GREEN], width=0.5, **EDGE)
    for i, v in enumerate(values):
        ax.annotate(f"{v:.1f}%", (i, v + 1), ha="center", fontsize=12, fontweight="bold")
    ax.annotate("", xy=(1, d["combined"]), xytext=(0, d["sum"]),
                arrowprops={"arrowstyle": "->", "color": "black", "lw": 2,
                            "connectionstyle": "arc3,rad=0.3"})
    ax.text(0.5, sum(values) / 2, f"+{d['gain']:.1f}%\nsynergy", ha="center",
            fontsize=10, style="italic")
    ax.set(ylabel="Total Recovery (%)", title=f"Superadditivity: {d['ratio']:.2f}× ratio")
    fig.tight_layout()
    return fig


def figure_4(d):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(1, len(d["random"]) + 1)
    ax.bar([0], [d["circuit"]], color=BLUE, edgecolor="black", linewidth=1,
           yerr=[d["circuit_sem"]], capsize=5, label="Identified Circuit", width=0.4)
    ax.bar(x, d["random"], color=ORANGE, alpha=0.6, width=0.4, **EDGE)
    ax.axhline(d["random_mean"], color=ORANGE, linestyle="--", linewidth=2,
               label=f"Random mean: {d['random_mean']:.1f}%")
    ax.set_xticks([0, *x], ["Circuit", *(f"R{i}" for i in x)])
    ax.set_ylabel("Recovery (%)")
    ax.set_title("Circuit vs Random Head Sets (Same Size)", fontweight="bold")
    ax.legend()
    ax.text(0.5, 0.95, f"Circuit vs Random: p = {d['p']:.4f}", transform=ax.transAxes,
            ha="center", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def figure_5(values, errors):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(["Necessity\n(Patch OUT of presup)", "Sufficiency\n(Patch INTO control)"],
           values, color=[BLUE, ORANGE], yerr=errors, capsize=5, **EDGE)
    notes = ["Removing circuit\nremoves effect", "Adding circuit\ninduces effect"]
    for i, v in enumerate(values):
        ax.annotate(f"{v:.1f}%", (i, v + errors[i] + 2), ha="center", fontsize=12,
                    fontweight="bold")
        ax.text(i, v / 2, notes[i], ha="center", fontsize=10, style="italic", color="white")
    ax.set_ylabel("Effect Magnitude (%)")
    ax.set_title("Bidirectional Causation: Necessity AND Sufficiency", fontsize=14,
                 fontweight="bold")
    fig.tight_layout()
    return fig


def figure_6(heads):
    fig, ax = plt.subplots(figsize=(6, 5))
    names = sorted(S2, key=lambda h: heads[h]["dla"])
    values = [heads[h]["dla"] for h in names]
    ax.barh(names, values, color=RED, **EDGE)
    ax.axvline(0, color="black", linewidth=0.5)
    for i, v in enumerate(values):
        ax.annotate(f"{v:.2f}", (v - 0.3, i), va="center", fontsize=9)
    ax.set(xlabel="Direct Logit Attribution (DLA)", title="Stage 2 Head DLA Values")
    fig.tight_layout()
    return fig


def figure_7(d):
    fig, ax = plt.subplots(figsize=(7, 5))
    x, width = np.arange(len(S2)), 0.35
    for shift, side, name, color in ((-1, "presup", "Presupposition", RED),
                                     (1, "control", "Control", GREEN)):
        ax.bar(x + shift * width / 2, [d[h][side] for h in S2], width, label=name,
               color=color, edgecolor="black")
    ax.set_xticks(x, S2)
    ax.set(ylabel="Attention to Verb/Gerund (%)", xlabel="Stage 2 Head",
           title="Stage 2 Differential Attention Patterns")
    ax.legend()
    fig.tight_layout()
    return fig


LABEL_OFFSETS = {
    "L11.H10": (10, 10), "L16.H12": (-12, -16), "L16.H1": (8, 8), "L15.H3": (8, -12),
    "L16.H13": (10, 8), "L9.H16": (10, 8), "L14.H12": (12, 6), "L24.H19": (14, 14),
    "L24.H2": (10, -14), "L19.H5": (-24, 6), "L18.H13": (12, 10), "L23.H13": (10, 8)}


def figure_8(heads):
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    for name in S1 + S2:
        color, marker = (BLUE, "o") if name in S1 else (RED, "s")
        x, y = heads[name]["recovery"], heads[name]["dla"]
        dx, dy = LABEL_OFFSETS[name]
        ax.scatter(x, y, c=color, marker=marker, s=115, edgecolors="black",
                   linewidth=0.6, alpha=0.9, zorder=3)
        ax.annotate(name, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx >= 0 else "right", va="bottom" if dy >= 0 else "top",
                    fontsize=8.5, color=color, clip_on=False, zorder=4,
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8, "alpha": 0.75,
                                "shrinkA": 0, "shrinkB": 6})
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.7, alpha=0.5, zorder=1)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.7, alpha=0.5, zorder=1)
    ax.set(xlabel="Patching Recovery (%)", ylabel="Direct Logit Attribution (DLA)")
    fig.suptitle("Two-Stage Dissociation: DLA vs Patching Recovery", y=0.98)
    ax.legend(handles=[Patch(color=BLUE, label="Stage 1 (Feature Writers)"),
                       Patch(color=RED, label="Stage 2 (Output Suppressors)")],
              loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    ax.grid(alpha=0.16, linewidth=0.5)
    xs, ys = ([heads[h][k] for h in S1 + S2] for k in ("recovery", "dla"))
    ax.set_xlim(min(xs) - 0.8, max(xs) + 1.0)
    ax.set_ylim(min(ys) - 0.25, max(ys) + 0.22)
    fig.text(0.5, 0.015, "Stage 1 heads cluster at high recovery with near-zero DLA; Stage 2 "
             "heads cluster at low recovery with strongly negative DLA.",
             ha="center", fontsize=9.5, style="italic")
    fig.tight_layout(rect=[0, 0.05, 1, 0.89])
    return fig


def figure_9(d):
    grid, roles = d["grid"], d["roles"]
    n_layers, n_pos = grid.shape
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(1, 3, width_ratios=[3.6, 16.8, 0.8], wspace=0.08)
    names, ax, cax = (fig.add_subplot(gs[0, i]) for i in range(3))
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    image = ax.imshow(grid.T, aspect="auto", cmap="RdBu_r", vmin=-100, vmax=100)
    fig.colorbar(image, cax=cax).set_label("Recovery (%)", fontsize=12)
    ax.set_xlabel("Layer", fontsize=16)
    ax.set_title("Feature Movement: Recovery (%) by Layer and Token Position\n"
                 '"Mary stopped smoking. But she had never smoked before."',
                 fontsize=17, fontweight="bold")
    ax.set_xticks(range(0, n_layers, 4), range(0, n_layers, 4), fontsize=14, fontweight="bold")
    ax.set_yticks(range(n_pos), [])
    ax.tick_params(axis="y", length=0)
    names.set(xlim=(0, 1), ylim=(n_pos - 0.5, -0.5))
    names.axis("off")
    for i, role in enumerate(roles):
        names.text(0.98, i, f"{i:>2}  {role}", ha="right", va="center", fontsize=20,
                   family="DejaVu Sans Mono", fontweight="bold")
    fig.text(0.022, 0.5, "Token Position", rotation=90, va="center", ha="center", fontsize=16)
    for x, color in ((8.5, "blue"), (16.5, "blue"), (17.5, "red"), (24.5, "red")):
        ax.axvline(x, color=color, linestyle="--", linewidth=1.5, alpha=0.7)
    for row, name, line, text in ((2, "verb", "green", "green"),
                                  (3, "gerund", "orange", "darkorange"),
                                  (8, "never", "purple", "purple")):
        ax.axhline(row, color=line, linestyle=":", linewidth=1, alpha=0.5)
        ax.text(n_layers - 0.6, row, name, fontsize=12, fontweight="bold", va="center",
                ha="right", color=text,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85,
                      "edgecolor": "none"})
    ax.legend(handles=[Line2D([], [], color="blue", linestyle="--", label="Stage 1 (L9-16)"),
                       Line2D([], [], color="red", linestyle="--", label="Stage 2 (L18-24)")],
              loc="upper left", fontsize=11)
    fig.subplots_adjust(left=0.035, right=0.95, top=0.92, bottom=0.08)
    return fig


def figure_10(d):
    fig, ax = plt.subplots(figsize=(8, 5))
    x, width = np.arange(len(S2)), 0.35
    before, after = ([d[h][k] for h in S2] for k in ("baseline", "after"))
    ax.bar(x - width / 2, before, width, label="Baseline DLA", color=RED)
    ax.bar(x + width / 2, after, width, label="After Stage 1 patched", color=GRAY)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xticks(x, S2)
    ax.set(ylabel="DLA (Presup - Control)", xlabel="Stage 2 Head")
    ax.set_title("Does Patching Stage 1 Reduce Stage 2 DLA?", fontweight="bold")
    ax.legend()
    ax.set_ylim(min(before + after) - 0.65, max(0, *before, *after) + 0.05)
    for i, h in enumerate(S2):
        ax.annotate(f"{d[h]['change']:.0f}%↓", (i, min(before[i], after[i]) - 0.22),
                    ha="center", va="top", fontsize=9, color=BLUE)
    fig.tight_layout()
    return fig


def figure_11(d):
    fig, ax = plt.subplots(figsize=(6, 5))
    values = [d["stopped"], d["still"], d["used to"]]
    ax.bar(range(3), values, color=[RED, PURPLE, GRAY], **EDGE)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xticks(range(3), ["Cessation\n(Presupposition)", "Still\n(Presupposition)",
                             "Habitual\n(No Presup.)"])
    ax.set(ylabel="Circuit Recovery (%)",
           title="Presupposition Specificity: Circuit Recovery by Condition")
    for i, v in enumerate(values):
        ax.annotate(f"{v:.1f}%", (i, v + 1), ha="center", fontsize=10, fontweight="bold")
    ax.annotate("Specific\n(no effect)", (2, values[2] + 5), ha="center",
                fontsize=9, color=GRAY, style="italic")
    ax.set_ylim(bottom=min(-5, min(values) - 5))
    fig.tight_layout()
    return fig


def write_all(s, folder) -> None:
    f5 = s["fig5"]
    figs = {
        "figure_01_behavioral_effects": lambda: figure_1(s["fig1"]),
        "figure_02_stage1_heads": lambda: figure_2(s["heads10"]),
        "figure_03_superadditivity": lambda: figure_3(s["fig3"]),
        "figure_04_random_baseline": lambda: figure_4(s["fig4"]),
        "figure_05_necessity_sufficiency": lambda: figure_5(
            [f5["necessity"], f5["sufficiency"]], [f5["necessity_sem"], f5["sufficiency_sem"]]),
        "figure_06_stage2_dla": lambda: figure_6(s["heads10"]),
        "figure_07_stage2_attention": lambda: figure_7(s["fig7"]),
        "figure_08_dissociation": lambda: figure_8(s["heads10"]),
        "figure_09_feature_movement": lambda: figure_9(s["fig9"]),
        "figure_10_sequential_dependency": lambda: figure_10(s["fig10"]),
        "figure_11_specificity": lambda: figure_11(s["fig11"]),
    }
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, draw in figs.items():
            fig = draw()
            fig.savefig(folder / f"{name}.png")
            plt.close(fig)
