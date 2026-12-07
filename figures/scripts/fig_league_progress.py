"""Fig. 7 of the paper: league progression.

a) During training: success of the champion against every adversary trained so
   far, the mean over the severity levels. Round k spans [k - 1, k] on the x
   axis shared with b. At x = k - 1 the eight new adversaries of round k join
   and the success against the hardest adversary drops (open circles), at
   x = k the promoted lander pi_L^(k) faces the same adversaries (filled
   circles). The thick line follows the hardest adversary so far, dotted over
   the training of a round, the thin line the mean over all adversaries so far.
b) After training: success of every lander against every adversary, the mean
   of s_4 and s_8, the adversaries grouped by the round that trained them and
   alpha_0 placed in round 1. Outlined blocks: each lander against the
   adversaries trained against it.

Data: results/league/league_progress.json for a (two cohorts of 1024 episodes
per severity level) and the crossplay matrix of
results/league/final_round10.json (one cohort) for b.
"""
import json
import math

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from style import (ATTACK, ATTACK_DARK, BG, DATA, FULL, GRID, INK, LEAGUE,
                   MUTED, letter, save, setup, tint)

setup()
rounds = json.loads((DATA / "league/league_progress.json").read_text())["rounds"]
K = len(rounds)
n_land = K + 1                    # pi_S and the champion of every round
# Every round promotes its lander, so lander k is pi_L^(k).
assert all(r["accepted"] for r in rounds)
born = {}
for r in rounds:
    for a in r["blocks"][0]["before"]["attackers"]:
        born.setdefault(a, r["round"])        # alpha_0 is folded into round 1
# Columns of b: by round, alpha_0 first, then by strategy and name.
STRAT = {"scratch": 1, "warm": 2, "midrange": 3, "history": 4}
order = sorted(born, key=lambda a: (
    born[a], 0 if a == "alpha0" else STRAT[a.split("-")[2]], a))
NAMES = [r"$\pi_S$"] + [rf"$\pi_L^{{({k})}}$" for k in range(1, n_land)]

# Crossplay: the attackers are keyed by checkpoint hash, the first ones in the
# order of the archive.
F = json.loads((DATA / "league/final_round10.json").read_text())
cp = F["crossplay"]
arch = ["alpha0"] + [q.split("/")[-2].removesuffix("-a0") for q in F["archive"][1:]]
assert set(born) <= set(arch) and len(cp["defenders"]) == n_land
cell = {(i, a): (cp["success"][d][h]["0.25"] + cp["success"][d][h]["0.5"]) / 2
        for i, d in enumerate(cp["defenders"])
        for h, a in zip(cp["attackers"], arch)}

H_TOP = 2.75
ROW_IN = 0.235          # row pitch of b (in), room for the pi_L^(k) labels
cell_w = 1.0 / 9.6      # nine columns (alpha_0 + 8) fit in one round
fig = plt.figure(figsize=(FULL, H_TOP + 0.62 + n_land * ROW_IN))
gs = fig.add_gridspec(2, 1, height_ratios=[H_TOP, n_land * ROW_IN], hspace=0.06,
                      left=0.09, right=0.985, top=0.915, bottom=0.13)
ax = fig.add_subplot(gs[0])
bx = fig.add_subplot(gs[1], sharex=ax)

# a: timeline
for k in range(K):
    ax.axvspan(k, k + 1, color="#F5F6F8" if k % 2 == 0 else BG, zorder=0, lw=0)
xs, worst, mean = [], [], []
for r in rounds:
    before = r["blocks"][0]["before"]["attackers"]
    after = next(b for b in r["blocks"] if b["accepted"])["after"]["attackers"]
    for x, panel in ((r["round"], before), (r["round"] + 1, after)):
        xs.append(x)
        worst.append(min(v["success"] for v in panel.values()))
        mean.append(float(np.mean([v["success"] for v in panel.values()])))
# No error bars: the 95 % Wilson intervals of these points (18 x 1024 episodes
# each) are at most 0.7 points either side, inside the markers.
ax.plot(xs, 100 * np.array(mean), color=tint(LEAGUE, 0.45), lw=0.9, zorder=5)
for i in range(len(xs) - 1):
    # From attack to promotion, over the training of a round: not measured.
    rise = i % 2 == 0
    ax.plot(xs[i:i + 2], 100 * np.array(worst[i:i + 2]), color=LEAGUE,
            lw=1.3 if rise else 2.0, zorder=6, ls=(0, (1.2, 1.6)) if rise else "-",
            solid_capstyle="butt")
halo = [pe.withStroke(linewidth=2.4, foreground="white")]
for i, (x, y) in enumerate(zip(xs, worst)):
    attack = i % 2 == 0
    ax.scatter([x], [100 * y], s=20, zorder=7, lw=1.1,
               color="white" if attack else LEAGUE,
               edgecolor=LEAGUE if attack else "white")
    if i == len(xs) - 1:      # last point: label inside the axes
        off, ha, va = (-5, -3), "right", "bottom"
    elif i == 0:              # on the bottom edge: label to its right
        off, ha, va = (6, 0), "left", "center"
    elif attack:
        off, ha, va = (5, -3), "left", "top"
    else:                     # promoted lander: up and left, clear of the paths
        off, ha, va = (-4, 3), "right", "bottom"
    ax.annotate(f"{100 * y:.0f}%" if y < 0.9 else f"{100 * y:.1f}%", (x, 100 * y),
                xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=6.2,
                color=LEAGUE, fontweight="bold", path_effects=halo, zorder=8)
yt = np.arange(0.4, 1.001, 0.1)
ax.set_yticks(100 * yt)
ax.set_yticklabels([f"{100 * v:.0f}%" for v in yt])
ax.set_ylim(30, 107)            # headroom above 100 % for the round names
ax.spines["left"].set_bounds(30, 100)
ax.set_ylabel("success against the population")
ax.tick_params(axis="x", length=0, labelbottom=False)
ax.spines["bottom"].set_visible(False)
for k in range(K):
    ax.text(k + 0.5, 106, f"round {k + 1}",
            ha="center", va="top", fontsize=6.6, color=MUTED)
ax.plot([], [], color=LEAGUE, lw=2.0,
        label="hardest adversary so far (dotted: not measured)")
ax.plot([], [], color=tint(LEAGUE, 0.45), lw=0.9,
        label="mean over all adversaries so far")
ax.scatter([], [], s=20, color="white", edgecolor=LEAGUE, lw=1.1,
           label="new adversaries join (attack)")
ax.scatter([], [], s=20, color=LEAGUE, edgecolor="white", lw=0.8,
           label="lander promoted (defend)")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), ncol=2, columnspacing=1.2,
          fontsize=6.0, handlelength=1.8, borderaxespad=0.3, labelspacing=0.3,
          handletextpad=0.5, frameon=True, facecolor="white", edgecolor="none",
          framealpha=0.9)
letter(ax, "a", -0.085, 1.0)

# b: crossplay, the adversaries under the rounds that trained them
cmap = LinearSegmentedColormap.from_list(
    "fail", ["#F6F2FC", "#E6DCF6", tint(ATTACK, 0.62), ATTACK, ATTACK_DARK, "#2A1A48"])


def scale(p):
    """Colour scale of a success rate p, on log10 of the failure rate: a
    failure rate of 0.1 % or less maps to 0, one of 100 % to 1."""
    return float(np.clip((math.log10(max(1 - p, 1e-3)) + 3) / 3, 0, 1))


# Left edge of the column of each adversary.
xpos = {}
for k in range(K):
    group = [a for a in order if born[a] == k]
    for j, a in enumerate(group):
        xpos[a] = k + 0.5 - len(group) * cell_w / 2 + j * cell_w
for i in range(n_land):
    y0 = n_land - 1 - i
    for a in order:
        bx.add_patch(Rectangle((xpos[a] + 0.006, y0 + 0.06), cell_w - 0.012, 0.88,
                               fc=cmap(scale(cell[(i, a)])), ec="#D3D6DC", lw=0.35))
# Outlines: lander k against the adversaries of round k + 1.
for k in range(K):
    cols = [xpos[a] for a in order if born[a] == k]
    bx.add_patch(Rectangle((min(cols) - 0.004, n_land - 1 - k + 0.02),
                           max(cols) + cell_w - min(cols) + 0.008, 0.96,
                           fc="none", ec=INK, lw=0.9, zorder=5))
bx.set_xlim(-0.04, K + 0.04)
bx.set_ylim(-0.05, n_land + 0.05)
bx.grid(False)
for sp in bx.spines.values():
    sp.set_visible(False)
bx.set_yticks([n_land - 1 - i + 0.5 for i in range(n_land)])
bx.set_yticklabels(NAMES, fontsize=7.4)
bx.tick_params(length=0)
bx.set_xticks([k + 0.5 for k in range(K)])
bx.set_xticklabels([f"round {k + 1}" for k in range(K)], fontsize=6.4)
bx.set_xlabel("adversaries, grouped by the round that trained them",
              fontsize=6.6, labelpad=2)
bx.tick_params(axis="x", pad=2)
for k in range(K + 1):
    ax.axvline(k, color=GRID, lw=0.6, zorder=1)
    ax.text(k, 1.012, NAMES[k], transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=6.6, color=INK)
bx.annotate(r"$\alpha_0$", (xpos["alpha0"] + cell_w / 2, -0.02),
            xytext=(0, -1), textcoords="offset points",
            ha="center", va="top", fontsize=6.0, color=ATTACK_DARK)
letter(bx, "b", -0.085, 1.0)
cax = fig.add_axes([0.745, 0.035, 0.22, 0.016])
cax.imshow(np.linspace(1, 0, 256)[None], aspect="auto", cmap=cmap, extent=(0, 1, 0, 1))
cax.set_yticks([])
cax.grid(False)
cax.set_xticks([1 - scale(p) for p in (0.0, 0.9, 0.99, 0.999)])
cax.set_xticklabels(["0%", "90%", "99%", "99.9%"])
cax.tick_params(length=1.5, labelsize=5.8, pad=1.2)
for sp in cax.spines.values():
    sp.set_visible(False)
fig.text(0.735, 0.043, "success, mean of $s_4$ and $s_8$",
         ha="right", va="center", fontsize=6.0, color=MUTED)
fig.add_artist(Rectangle((0.09, 0.032), 0.012, 0.022,
                         transform=fig.transFigure, fc="none", ec=INK, lw=0.9))
fig.text(0.107, 0.043, "held out: adversaries trained against that lander",
         fontsize=6.0, color=MUTED, va="center")
save(fig, "fig_league_progress")
