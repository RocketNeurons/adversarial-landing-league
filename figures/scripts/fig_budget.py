"""Fig. 11 of the paper: what it takes to break a lander.

a) Share of the adversaries trained from scratch in a league round (0.5e9
   steps) that break the champion they attack, pooled over the five leagues,
   with 95 % Wilson intervals. Broken means success below 50 % at s_8.
b) Success at s_8 of four landers against adversaries trained from scratch
   against each of them, with the budget of a league adversary (0.5e9 steps),
   of an audit (1e9) and 2e9. One tile per adversary, darker as the lander
   loses. The landers are pi_S trained on with random disturbances only, pi_L,
   and pi_L after 1e9 and 2.4e9 steps of one more round. Their training counts
   from pi_S.

Data: results/leagues/leagues.json (development seeds) for a and
results/longer_training/summary.json (held-out seeds) for b.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from style import (ATTACK, ATTACK_DARK, BG, DATA, FS, FULL, INK, MUTED,
                   letter, save, setup, tint, wilson)

setup()
W, H = FULL, 1.86
BOTTOM, TOP = 0.50, 0.10      # under the axes: tick labels, budget names, axis label
A_X, A_W = 0.62, 1.75
B_X, B_W = 3.98, W - 3.98 - 0.08
fig = plt.figure(figsize=(W, H))


def add_axes(x, w):
    return fig.add_axes([x / W, BOTTOM / H, w / W, (H - BOTTOM - TOP) / H])


# a: adversaries that break their champion
ax = add_axes(A_X, A_W)
leagues = json.loads((DATA / "leagues/leagues.json").read_text())["leagues"]
ROUNDS = [(1, 1, "1"), (2, 5, "2 to 5"), (6, 10, "6 to 10")]
for x, (first, last, _) in enumerate(ROUNDS):
    s8 = [a["s8"] for league in leagues for a in league["rounds"]
          if a["strategy"] == "scratch" and first <= a["round"] <= last]
    k, n = sum(s < 0.5 for s in s8), len(s8)
    lo, hi = wilson(k / n, n)
    ax.bar(x, k / n, width=0.62, color=ATTACK, lw=0, zorder=3)
    ax.plot([x, x], [lo, hi], color=INK, lw=0.9, zorder=4, solid_capstyle="butt")
    ax.annotate(f"{k} of {n}", (x, hi), xytext=(0, 2.5), textcoords="offset points",
                ha="center", va="bottom", fontsize=FS, color=INK,
                bbox=dict(boxstyle="square,pad=0.1", fc=BG, ec="none"))
ax.set_xticks(range(3))
ax.set_xticklabels([label for _, _, label in ROUNDS])
ax.set_xlim(-0.55, 2.55)
ax.set_ylim(0, 1)
ax.set_yticks(np.linspace(0, 1, 6))
ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)])
ax.tick_params(axis="x", length=0)
ax.set_xlabel("league round")
ax.set_ylabel("adversaries that\nbreak the lander")
letter(ax, "a", -0.52 / A_W, 1.0)

# b: training of the lander against training of the adversary
rows = [r for r in json.loads((DATA / "longer_training/summary.json").read_text())["rows"]
        if "warm" not in r["adversary"]]
LANDERS = [("random_only", "2.4"), ("pi_L", "2.4"), ("one_more_round_3.4B", "3.4"),
           ("one_more_round_4.8B", "4.8")]
BUDGETS = [(5e8, 4, "0.5", "league round"), (1e9, 4, "1", "audit"), (2e9, 2, "2", "")]
GAP = 0.45                                # between budgets, in tiles
cmap = LinearSegmentedColormap.from_list("fail", [
    "#F6F2FC", "#E6DCF6", tint(ATTACK, 0.62), ATTACK, ATTACK_DARK, "#2A1A48"])
bx = add_axes(B_X, B_W)
x0, centers = 0.0, []
for steps, width, _, _ in BUDGETS:
    for i, (lander, _) in enumerate(LANDERS):
        y = len(LANDERS) - 1 - i
        s8 = sorted((r["by_severity"]["0.5"] for r in rows
                     if r["lander"] == lander and r["steps"] == steps), reverse=True)
        for j, s in enumerate(s8):
            bx.add_patch(Rectangle((x0 + j + 0.03, y + 0.05), 0.94, 0.90, fc=cmap(1 - s),
                                   ec="#D3D6DC", lw=0.35))
            bx.text(x0 + j + 0.5, y + 0.48, f"{100 * s:.0f}", ha="center", va="center",
                    fontsize=FS, color="white" if s < 0.5 else INK)
    centers.append(x0 + width / 2)
    x0 += width + GAP
bx.text((centers[1] - 2 + x0 - GAP) / 2, 3.48, "not run", ha="center", va="center",
        fontsize=FS - 0.5, color=MUTED)
bx.set_xlim(-0.03, x0 - GAP + 0.03)
bx.set_ylim(0, len(LANDERS))
bx.grid(False)
for spine in bx.spines.values():
    spine.set_visible(False)
bx.tick_params(length=0)
bx.set_xticks(centers)
bx.set_xticklabels([b[2] for b in BUDGETS])
for c, (_, _, _, name) in zip(centers, BUDGETS):
    bx.annotate(name, (c, 0), xytext=(0, -12.5), textcoords="offset points",
                ha="center", va="top", fontsize=FS - 0.5, color=MUTED)
bx.set_yticks([3.48, 2.48, 1.48, 0.48])
bx.set_yticklabels([steps for _, steps in LANDERS])
bx.set_xlabel("adversary training (billion steps)", labelpad=10)
# Names of the landers and the axis label, placed in inches left of the axes.
tr = bx.get_yaxis_transform()
for y, name in ((3.48, "random only"), (2.48, r"league ($\pi_L$)"), (0.98, "one more\nround")):
    bx.text(-0.34 / B_W, y, name, transform=tr, ha="right", va="center", fontsize=FS,
            color=INK, linespacing=1.15)
bx.plot([-0.29 / B_W] * 2, [0.14, 1.82], transform=tr, color=MUTED, lw=0.6, clip_on=False)
bx.text(-1.06 / B_W, 2.0, "lander training\n(billion steps)", transform=tr, ha="center",
        va="center", rotation=90, fontsize=7.5, color=INK)
letter(bx, "b", -1.27 / B_W, 1.0)
save(fig, "fig_budget")
