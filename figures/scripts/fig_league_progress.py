"""Fig. 6 of the paper: league progression during training.

Success of the champion against every adversary trained so far, the mean over
the severity levels. Round k spans [k - 1, k] on the x axis. At x = k - 1 the
eight new adversaries of round k join and the success against the hardest
adversary drops (open circles), at x = k the promoted landing policy pi_L^(k)
faces the same adversaries (filled circles). The thick line follows the
hardest adversary so far, dotted over the training of a round, the thin line
the mean over all adversaries so far. Every landing policy against every
adversary after training is panel b of fig_performance.py.

Data: results/league/league_progress.json (two cohorts of 1024 episodes per
severity level).
"""
import json

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from style import BG, DATA, FS, FULL, GRID, INK, LEAGUE, MUTED, save, setup, tint

setup()
rounds = json.loads((DATA / "league/league_progress.json").read_text())["rounds"]
K = len(rounds)
# Every round promotes its landing policy, so the champion after round k is
# pi_L^(k).
assert all(r["accepted"] for r in rounds)
NAMES = [r"$\pi_S$"] + [rf"$\pi_L^{{({k})}}$" for k in range(1, K + 1)]

# Axes height, room for the names of the policies above it and for the legend
# under it (in).
H_TOP, TOP, BOTTOM = 2.84, 0.38, 0.44
H = TOP + H_TOP + BOTTOM
fig = plt.figure(figsize=(FULL, H))
ax = fig.add_axes([0.088, BOTTOM / H, 0.890, H_TOP / H])
ax.set_xlim(-0.04, K + 0.04)
ax.set_ylim(35, 108.5)          # headroom above 100 % for the round names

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

# The label of a promoted policy goes to the left of its point when the gap
# between the two lines has room for it, and otherwise above the line of the
# mean and the 100 % grid line. The test is made on the drawn figure, in pixels.
fig.canvas.draw()
REN, PT = fig.canvas.get_renderer(), fig.dpi / 72.0


def dense(v):
    """The values v of the points, interpolated at 200 positions per point."""
    return np.interp(np.linspace(0, len(xs) - 1, 200 * len(xs)), np.arange(len(xs)), v)


LINES = np.vstack([ax.transData.transform(np.c_[dense(xs), dense(100 * np.array(v))])
                   for v in (worst, mean, np.ones(len(xs)))])
placed = []


def clear(t):
    """Whether the label t stays off the lines and off the labels placed so
    far."""
    b = t.get_window_extent(REN)
    x0, x1, y0, y1 = b.x0 - 2 * PT, b.x1 + 2 * PT, b.y0 - 1.5 * PT, b.y1 + 2 * PT
    on_line = np.any((LINES[:, 0] > x0) & (LINES[:, 0] < x1)
                     & (LINES[:, 1] > y0) & (LINES[:, 1] < y1))
    return not on_line and not any(b.overlaps(q) for q in placed)


# Offsets (pt) and vertical alignment tried in turn for the label of a promoted
# policy, the last one kept if none is clear.
LEFT = ([((dx, dy), "center") for dx in (-6, -9) for dy in (0, -1.5, 1.5, -3, 3)]
        + [((-4, dy), "bottom") for dy in range(3, 16)])
for i, (x, y) in enumerate(zip(xs, worst)):
    attack = i % 2 == 0
    ax.scatter([x], [100 * y], s=20, zorder=7, lw=1.1,
               color="white" if attack else LEAGUE,
               edgecolor=LEAGUE if attack else "white")
    if i == 0:                # on the bottom edge: label to its right
        tries = [((6, 0), "left", "center")]
    elif attack:              # new adversaries: below and right, under the dotted path
        tries = [((5, -3), "left", "top")]
    else:
        tries = [(off, "right", va) for off, va in LEFT]
    for n, (off, ha, va) in enumerate(tries):
        t = ax.annotate(f"{100 * y:.0f}%" if y < 0.9 else f"{100 * y:.1f}%", (x, 100 * y),
                        xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=FS,
                        color=LEAGUE, fontweight="bold", path_effects=halo, zorder=8)
        if n == len(tries) - 1 or clear(t):
            break
        t.remove()
    placed.append(t.get_window_extent(REN))
yt = np.arange(0.4, 1.001, 0.1)
ax.set_yticks(100 * yt)
ax.set_yticklabels([f"{100 * v:.0f}%" for v in yt])
ax.spines["left"].set_bounds(35, 100)
ax.set_ylabel("success against the population")
ax.tick_params(axis="x", length=0, labelbottom=False)
ax.spines["bottom"].set_visible(False)
for k in range(K):
    ax.text(k + 0.5, 108.0, f"round {k + 1}",
            ha="center", va="top", fontsize=FS, color=MUTED)
ax.plot([], [], color=LEAGUE, lw=2.0,
        label="hardest adversary so far (dotted: not measured)")
ax.plot([], [], color=tint(LEAGUE, 0.45), lw=0.9,
        label="mean over all adversaries so far")
ax.scatter([], [], s=20, color="white", edgecolor=LEAGUE, lw=1.1,
           label="new adversaries join (attack)")
ax.scatter([], [], s=20, color=LEAGUE, edgecolor="white", lw=0.8,
           label="policy promoted (defend)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, columnspacing=2.2,
          fontsize=FS, handlelength=1.8, borderaxespad=0.5, labelspacing=0.3,
          handletextpad=0.5, frameon=False)
for k in range(K + 1):
    ax.axvline(k, color=GRID, lw=0.6, zorder=1)
    ax.text(k, 1.015, NAMES[k], transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=FS, color=INK)
save(fig, "fig_league_progress")
