"""Trident report figures (IEEE column widths, serif type to match the report body).
Figs. 2-3 read stage_counts_seed7.json (make_data.py): the same tuned held-out evaluation as
Fig. 4 and report Section IV-D. Requires Python, Matplotlib, NumPy and Graphviz dot."""
from pathlib import Path
import json, subprocess
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import Patch

P = Path(__file__).resolve().parent
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
BLUE, ORANGE, NONE = "#257de0", "#f47230", "#e6e6e6"   # validated categorical slots 1-2; neutral for "no recovery"
SINGLE, DOUBLE = 3.5, 7.16                             # IEEE column widths, inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
})


def save(f, name):
    for ext in ("pdf", "png"):
        f.savefig(P / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(f)


def panel(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", pad=4)


# ---- Fig. 1: detector score distributions ---------------------------------
wreck = np.array([15, 19, 190]) / 224
rows = {"Low clutter": [.408, .288, .304], "High clutter": [.377, .267, .355]}
f, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.25), sharey=True)
x, w = np.arange(3), 0.36
for ax, (letter, (name, s)) in zip(axes, zip("ab", rows.items())):
    s = np.array(s) / sum(s)
    ax.bar(x - w / 2, 100 * wreck, w, color=BLUE, edgecolor="white", linewidth=0.8, label="Labeled wreck regions")
    ax.bar(x + w / 2, 100 * s, w, color=ORANGE, edgecolor="white", linewidth=0.8, label="Seafloor false alarms")
    for j in x:
        ax.text(j, 100 * max(s[j], wreck[j]) + 3, f"LR = {wreck[j] / s[j]:.2f}", ha="center", va="bottom", size=7, color=INK2)
    ax.set_xticks(x, ["0.20–0.80", "0.80–0.95", "0.95–1.00"])
    ax.set_xlabel("Peak detector score")
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.grid(axis="y", color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    panel(ax, letter, name)
axes[0].set_ylabel("Share of detected contacts")
axes[0].legend(loc="upper left", frameon=False, handlelength=1.2)
f.tight_layout(w_pad=1.5)
save(f, "01_score_distributions")

# ---- Figs. 2-3 data ---------------------------------------------------------
data = json.loads((P / "stage_counts_seed7.json").read_text())
NAMES = ["Energy-based", "Deadline-aware", "Fixed order, energy screen", "Fixed order, time screen",
         "Rule-based", "Survey, then inspect"]
N = 400

# ---- Fig. 2: where the specified target is lost --------------------------
best = max(data, key=lambda r: (r["correct"], -r["wrong"]))
stages = ["Passed detector gate", "Logged before sortie ended", "Inspected at least once",
          "Reached 0.90 confidence", "Brought home"]
c = best["stages"]
f, ax = plt.subplots(figsize=(SINGLE, 1.75))
ax.barh(range(5), c, color=BLUE, height=0.62, edgecolor="white", linewidth=0.8)
for i, n in enumerate(c):
    ax.text(n + 6, i, f"{n} ({100 * n / N:.1f}%)", va="center", size=7)
ax.set_yticks(range(5), stages)
ax.invert_yaxis()
ax.set_xlim(0, N)
ax.set_xlabel(f"Sorties (of {N})")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
save(f, "02_target_stages")

# ---- Fig. 3: complete sortie outcomes -------------------------------------
f, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.3), sharey=True)
for ax, letter, v in zip(axes, "ab", (0.6, 1.2)):
    rs = sorted([r for r in data if r["speed"] == v], key=lambda r: r["index"])
    left = np.zeros(len(rs))
    for field, col in (("correct", BLUE), ("wrong", ORANGE), ("none", NONE)):
        a = 100 * np.array([r[field] for r in rs]) / N
        ax.barh(range(len(rs)), a, left=left, color=col, height=0.62, edgecolor="white", linewidth=0.8)
        left += a
    for j, r in enumerate(rs):
        ax.text(99, j, f"{r['correct']} / {r['wrong']} / {r['none']}", ha="right", va="center", size=7)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.set_xlabel("Share of sorties")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    panel(ax, letter, f"Inspection speed {v} m/s")
axes[0].set_yticks(range(len(NAMES)), NAMES)
axes[0].invert_yaxis()
f.legend(handles=[Patch(color=BLUE, label="Correct object"), Patch(color=ORANGE, label="Wrong object"),
                  Patch(facecolor=NONE, label="No recovery")],
         loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.6, -0.02),
         title="Counts at right: correct / wrong / no recovery", title_fontsize=7.5)
f.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.5)
save(f, "03_policy_outcomes")

# ---- Fig. 4: energy minus deadline-aware ----------------------------------
cases = [  # label, difference (pp), CI low, CI high, wrong pickups energy / deadline
    ("0.6 m/s, threshold 0.90", -3.75, -5.8, -2.0, "0 / 0"),
    ("0.6 m/s, threshold 0.80", -5.50, -7.7, -3.5, "0 / 4"),
    ("1.2 m/s, threshold 0.90", +0.25, -2.0, +2.8, "3 / 1"),
    ("1.2 m/s, threshold 0.80", +3.75, +1.0, +6.5, "16 / 8"),
]
f, ax = plt.subplots(figsize=(SINGLE, 1.9))
y = np.arange(len(cases))
ax.axvline(0, color=INK2, linewidth=0.6)
for yy, (lab, d, lo, hi, wp) in zip(y, cases):
    ax.errorbar(d, yy, xerr=[[d - lo], [hi - d]], fmt="o", ms=4, color=INK, ecolor=INK, elinewidth=0.9, capsize=2.5)
    ax.text(1.02, yy, wp, transform=ax.get_yaxis_transform(), ha="left", va="center", size=7)
ax.text(1.02, -0.95, "Wrong\npickups", transform=ax.get_yaxis_transform(), ha="left", va="center", size=7, color=INK2)
ax.set_yticks(y, [c[0] for c in cases])
ax.set_ylim(len(cases) - 0.5, -1.3)
ax.set_xlim(-9, 9)
ax.set_xticks(range(-8, 9, 4))
ax.set_xlabel("Difference in correct returns (percentage points)")
ax.text(-8.8, -1.05, "Deadline-aware better", size=7, color=INK2, va="center")
ax.text(8.8, -1.05, "Energy-based better", size=7, color=INK2, va="center", ha="right")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.grid(axis="x", color=GRID, linewidth=0.4)
ax.set_axisbelow(True)
save(f, "04_policy_difference")

# ---- Fig. 5: mission state transitions --------------------------------------
dot = '''digraph Mission {
graph [rankdir=TB, bgcolor="white", pad=0.1, nodesep=0.35, ranksep=0.38, fontname="Liberation Serif"]
node [shape=box, style="rounded", fontname="Liberation Serif", fontsize=10, color="#191919", penwidth=0.8, margin="0.12,0.06", height=0.3]
edge [fontname="Liberation Serif", fontsize=8.5, color="#191919", fontcolor="#191919", penwidth=0.7, arrowsize=0.55]
launch [label="Launch and descend"]
survey [label="Survey next lane segment"]
assess [label="Update contact belief", penwidth=1.4]
look [label="Take feasible look"]
log [label="Log unresolved contact"]
revisit [label="Select feasible revisit"]
grasp [label="Grasp and verify"]
home [label="Return and surface", penwidth=1.4]
launch -> survey
survey -> assess [label=" Contact detected"]
assess -> look [label=" Look worthwhile"]
look -> assess [label=" Observation"]
assess -> survey [label=" Dismiss"]
assess -> log [label=" Defer"]
log -> survey [label=" Resume survey"]
survey -> revisit [label=" Survey complete"]
revisit -> look [label=" Contact selected"]
assess -> revisit [label=" Unresolved\\n (revisit phase)", style=dashed]
assess -> grasp [label=" P(target) ≥ threshold"]
grasp -> home [label=" Carry object"]
revisit -> home [label=" No feasible revisit"]
survey -> home [label=" Return margin reached"]
{rank=same; assess; revisit}
{rank=same; look; log; grasp}
}'''
for ext in ("svg", "png", "pdf"):
    subprocess.run(["dot", "-T" + ext, "-Gdpi=300", "-o", str(P / f"05_mission_states.{ext}")], input=dot, text=True, check=True)
