"""Fig. 6 of the paper: the gap Monte Carlo testing misses, by severity level.

Success of pi_S under structured random disturbances and against alpha_0, and of
the final league lander pi_L against its strongest adversary, the one with the
lowest mean success over the levels (r07-attacker-midrange-s0). The band between
the two pi_S curves is what random testing misses. The legend is drawn by hand
above the axes, so that its symbols print at 8.6 pt and its words at 6.5 pt as
in the other figures.

Data: results/league/final_round10.json, the final audit over three held-out
cohorts.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from style import ATTACK, COL, DATA, LEAGUE, LS_RANDOM, ROBUST, rich, save, setup, slev

setup()
GAP_ALPHA = 0.13
F = json.loads((DATA / "league/final_round10.json").read_text())
# Adversary names in the order of F["opponents"], alpha_0 first.
NAMES = [o.split("/")[-2].replace("-a0", "") for o in F["opponents"]]
S = [f"{x:g}" for x in F["severity_grid"]]
s = np.array(F["severity_grid"])


def vs(policy, name):
    """Success of a lander against one adversary, by severity. The attackers
    are keyed by checkpoint hash, in the order of F["opponents"]."""
    a = list(F["policies"][policy]["attackers"].values())[NAMES.index(name)]
    return np.array([a["by_severity"][x] for x in S])


pts = F["policies"]["robust"]["stochastic"]["points"]
ps_rand = np.array([np.mean([p["success_rate"] for p in pts if p["severity"] == x])
                    for x in s])
ps_a0 = vs("robust", NAMES[0])
league = {n: vs("league", n) for n in NAMES}
pl_worst = league[min(league, key=lambda n: league[n].mean())]

W, H = COL, 2.62
# Axes left, bottom, width and height (in), with the legend band above.
AX = (0.52, 0.36, 2.78, 1.93)
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([AX[0] / W, AX[1] / H, AX[2] / W, AX[3] / H])
ax.fill_between(s, ps_a0, ps_rand, color=ATTACK, alpha=GAP_ALPHA, lw=0, zorder=1)
STYLE = {"a0": dict(color=ROBUST, lw=1.6, marker="o", ms=2.8, mec="white", mew=0.5),
         "pl": dict(color=LEAGUE, lw=1.6, marker="o", ms=2.8, mec="white", mew=0.5),
         "rand": dict(color=ROBUST, lw=1.2, ls=LS_RANDOM)}
ax.plot(s, ps_a0, zorder=4, **STYLE["a0"])
ax.plot(s, pl_worst, zorder=5, **STYLE["pl"])
# The dashes run over the blue line up to s = 0.31.
ax.plot(s, ps_rand, zorder=6, **STYLE["rand"])
ax.set_xlim(-0.012, 0.512)
ax.set_ylim(-0.03, 1.03)
ax.set_xticks(s)
ax.set_xticklabels([slev(x) for x in s])
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.spines["left"].set_bounds(0, 1)
ax.set_xlabel("severity level")
ax.set_ylabel("landing success")

# Legend: two columns of two rows in the band above the axes, placed in inches.
# Handle length and gap from the handle to the words (in).
HL, HG = 0.24, 0.05
ROWS = (AX[1] + AX[3] + 0.21, AX[1] + AX[3] + 0.08)
COLS = (AX[0] - 0.12, AX[0] + 1.30)
for c, r, kind, pieces in ((0, 0, "rand", [r"$\pi_S$", ", structured random"]),
                           (0, 1, "a0", [r"$\pi_S$", " vs. ", r"$\alpha_0$"]),
                           (1, 0, "pl", [r"$\pi_L$", " vs. strongest adversary"]),
                           (1, 1, "gap", ["missed by Monte Carlo testing"])):
    x, y = COLS[c], ROWS[r]
    if kind == "gap":
        fig.add_artist(Rectangle((x / W, (y - 0.04) / H), HL / W, 0.08 / H,
                                 transform=fig.transFigure, fc=ATTACK,
                                 alpha=GAP_ALPHA * 1.6, lw=0))
    else:
        st = dict(STYLE[kind])
        mk = {k: st.pop(k) for k in ("marker", "ms", "mec", "mew") if k in st}
        x0, x1, y0 = x / W, (x + HL) / W, y / H
        fig.add_artist(Line2D([x0, x1], [y0, y0], transform=fig.transFigure, **st))
        if mk:
            fig.add_artist(Line2D([(x0 + x1) / 2], [y0], transform=fig.transFigure,
                                  color=st["color"], ls="none", **mk))
    fig.add_artist(AnnotationBbox(rich(pieces), ((x + HL + HG) / W, y / H),
                                  xycoords="figure fraction", box_alignment=(0, 0.5),
                                  frameon=False, pad=0, annotation_clip=False))
save(fig, "fig_severity")
