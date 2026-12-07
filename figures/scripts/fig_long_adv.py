"""Fig. 10 of the paper: more adversary training finds more weaknesses.

Success of the league lander pi_L^(6) against two adversaries of the league as
each keeps training against the frozen pi_L^(6) for another 1e9 steps: the
warm-started adversary of round 3 (r02-attacker-warm-s0, solid) and the
from-scratch adversary of round 5 (r04-attacker-scratch-s1, dashed), at three
severity levels.

Data: results/long_adversaries/summary.json, two development cohorts of 1024
episodes per severity level and checkpoint.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from style import COL, DATA, FS, LEAGUE, LEAGUE_RAMP, MUTED, save, setup, slev

setup()
D = json.loads((DATA / "long_adversaries/summary.json").read_text())["results"]
SEV = [("0.25", LEAGUE_RAMP[1]), ("0.375", LEAGUE_RAMP[3]), ("0.5", LEAGUE)]
LINES = [("warm-s0", "-"), ("scratch-s1", (0, (3, 1.5)))]

W, H = COL, 2.45                                  # legend band above the axes
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0.52 / W, 0.36 / H, (W - 0.52 - 0.10) / W, (H - 0.36 - 0.36) / H])
for s, color in SEV:
    for lineage, ls in LINES:
        steps = sorted(D[lineage], key=int)
        x = np.array([int(k) for k in steps]) / 1e9
        y = np.array([D[lineage][k]["by_severity"][s] for k in steps]) * 100
        ax.plot(x, y, color=color, lw=1.2, ls=ls, marker="o", ms=2.6, zorder=3)
handles = ([Line2D([], [], color=c, lw=1.2, marker="o", ms=2.6) for _, c in SEV]
           + [Line2D([], [], color=MUTED, lw=1.2, ls=ls) for _, ls in LINES])
labels = [slev(v) for v, _ in SEV] + ["warm-started, round 3", "from scratch, round 5"]
# Legend filled by column: severities on the first row, adversaries on the
# second.
order = [0, 3, 1, 4, 2]
ax.legend([handles[i] for i in order], [labels[i] for i in order],
          loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=3, fontsize=FS,
          frameon=False, handlelength=2.0, columnspacing=1.0, handletextpad=0.5,
          labelspacing=0.3, borderaxespad=0.2)
ax.set_xlim(-0.04, 1.04)
ax.set_ylim(-3, 104)
ax.spines["left"].set_bounds(0, 100)
ax.set_yticks(np.arange(0, 101, 20))
ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)])
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_xlabel("further adversary training (billion steps)")
ax.set_ylabel("landing success")
save(fig, "fig_long_adv")
