"""Fig. 8 of the paper: what it takes to break a landing policy.

a) Share of the adversaries of a league round (0.5e9 steps) that break the
   champion they attack, for those trained from scratch and those warm-started
   from the strongest adversary of the population, pooled over the four
   leagues that ran their ten rounds, with 95 % Wilson intervals. Broken means
   success below 50 % at s_8.
b) Success of pi_L^(6) against two adversaries of the league as each keeps
   training against the frozen pi_L^(6) for another 1e9 steps: the
   warm-started adversary of round 3 (r02-attacker-warm-s0, solid) and the
   from-scratch adversary of round 5 (r04-attacker-scratch-s1, dashed), at
   three severity levels.
c) Success at s_8 of four landing policies against adversaries trained from
   scratch against each of them, with the budget of a league adversary
   (0.5e9 steps), of an audit (1e9) and 2e9. One tile per adversary, darker as
   the policy loses. The policies are pi_S trained on with random disturbances
   only for the 2.4e9 steps of the league, pi_L, and pi_L after 1e9 and 2.4e9
   steps of one more round.

Data: results/leagues/leagues.json (development seeds) for a,
results/long_adversaries/summary.json (two development cohorts of 1024
episodes per severity level and checkpoint) for b and
results/longer_training/summary.json (held-out seeds) for c.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from style import (ATTACK, ATTACK_DARK, BG, DATA, FS, FULL, INK, LEAGUE, LEAGUE_RAMP,
                   MUTED, letter, save, setup, slev, tint, wilson)

setup()
# From the bottom (in): room under the tiles, the tiles, the upper panels and
# the band of their legends.
BOTTOM, TILES, UPPER, TOP = 0.59, 1.26, 1.42, 0.55
BETWEEN = 0.55                # from the tiles to the upper panels: their axis labels and air
W, H = FULL, BOTTOM + TILES + BETWEEN + UPPER + TOP
UP0 = H - TOP - UPPER         # bottom edge of the upper panels
LETTER_Y = 1.0 + (TOP - 0.06) / UPPER     # letters of a and b, at the top of the legend band
fig = plt.figure(figsize=(W, H))


def add_axes(x, w, y=BOTTOM, h=TILES):
    return fig.add_axes([x / W, y / H, w / W, h / H])


# a: adversaries that break their champion
A_X, A_W = 0.80, 2.80
ax = add_axes(A_X, A_W, UP0, UPPER)
# Only the leagues that ran their ten rounds.
leagues = [league for league in
           json.loads((DATA / "leagues/leagues.json").read_text())["leagues"]
           if "final" in league]
ROUNDS = [(1, 1, "1"), (2, 5, "2 to 5"), (6, 10, "6 to 10")]
KINDS = [("scratch", "from scratch", ATTACK, -0.22), ("warm", "warm-started", ATTACK_DARK, 0.22)]
for strategy, label, color, dx in KINDS:
    for x, (first, last, _) in enumerate(ROUNDS):
        s8 = [a["s8"] for league in leagues for a in league["rounds"]
              if a["strategy"] == strategy and first <= a["round"] <= last]
        k, n = sum(s < 0.5 for s in s8), len(s8)
        lo, hi = wilson(k / n, n)
        ax.bar(x + dx, k / n, width=0.34, color=color, lw=0, zorder=3,
               label=label if x == 0 else None)
        ax.plot([x + dx, x + dx], [lo, hi], color=INK, lw=0.9, zorder=4,
                solid_capstyle="butt")
        # The counts sit above the intervals, a little outward so that neighbours
        # of similar height stay apart.
        ax.annotate(f"{k} of {n}", (x + dx, min(hi, 0.99)), xytext=(np.sign(dx) * 2.0, 2.5),
                    textcoords="offset points", ha="center", va="bottom", fontsize=FS,
                    color=INK, bbox=dict(boxstyle="square,pad=0.1", fc=BG, ec="none"))
ax.set_xticks(range(3))
ax.set_xticklabels([label for _, _, label in ROUNDS])
ax.set_xlim(-0.52, 2.52)
ax.set_ylim(0, 1.14)
ax.spines["left"].set_bounds(0, 1)
ax.set_yticks(np.linspace(0, 1, 6))
ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)])
ax.tick_params(axis="x", length=0)
ax.set_xlabel("league round")
ax.set_ylabel("adversaries that\nbreak the policy")
ax.legend(loc="center", bbox_to_anchor=(0.5, 1.0 + 0.5 * TOP / UPPER), ncol=2, fontsize=FS,
          frameon=False, handlelength=1.2, columnspacing=1.4, handletextpad=0.5,
          borderaxespad=0.0)
letter(ax, "a", -(A_X - 0.08) / A_W, LETTER_Y)

# b: two league adversaries that keep training
B_X = A_X + A_W + 0.90
B_W = W - B_X - 0.12
bx = add_axes(B_X, B_W, UP0, UPPER)
D = json.loads((DATA / "long_adversaries/summary.json").read_text())["results"]
SEV = [("0.25", LEAGUE_RAMP[1]), ("0.375", LEAGUE_RAMP[3]), ("0.5", LEAGUE)]
LINES = [("warm-s0", "-"), ("scratch-s1", (0, (3, 1.5)))]
for s, color in SEV:
    for lineage, ls in LINES:
        steps = sorted(D[lineage], key=int)
        x = np.array([int(k) for k in steps]) / 1e9
        y = np.array([D[lineage][k]["by_severity"][s] for k in steps]) * 100
        bx.plot(x, y, color=color, lw=1.2, ls=ls, marker="o", ms=2.6, zorder=3)
handles = ([Line2D([], [], color=c, lw=1.2, marker="o", ms=2.6) for _, c in SEV]
           + [Line2D([], [], color=MUTED, lw=1.2, ls=ls) for _, ls in LINES])
labels = [slev(v) for v, _ in SEV] + ["warm-started, round 3", "from scratch, round 5"]
# Two columns above the panel: the levels on the left, the two adversaries on
# the right.
bx.legend(handles, labels, loc="center", bbox_to_anchor=(0.5, 1.0 + (0.5 * TOP - 0.02) / UPPER),
          ncol=2, fontsize=FS, frameon=False, handlelength=2.0, columnspacing=1.6,
          handletextpad=0.5, labelspacing=0.25, borderaxespad=0.0)
bx.set_xlim(-0.04, 1.04)
bx.set_ylim(-3, 104)
bx.spines["left"].set_bounds(0, 100)
bx.set_yticks(np.arange(0, 101, 20))
bx.set_yticklabels([f"{v}%" for v in range(0, 101, 20)])
bx.set_xticks([0, 0.25, 0.5, 0.75, 1])
bx.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
bx.set_xlabel("further training of the adversary, billion steps")
bx.set_ylabel(r"success of $\pi_L^{(6)}$")
letter(bx, "b", -0.74 / B_W, LETTER_Y)

# c: training of the policy against training of the adversary
rows = [r for r in json.loads((DATA / "longer_training/summary.json").read_text())["rows"]
        if "warm" not in r["adversary"]]
POLICIES = [("random_only", "random only"), ("pi_L", r"$\pi_L$, after ten rounds"),
            ("one_more_round_3.4B", "one more round, halfway"),
            ("one_more_round_4.8B", "one more round, end")]
BUDGETS = [(5e8, 4, "0.5", "as in a league round"), (1e9, 4, "1", "as in an audit"),
           (2e9, 2, "2", "")]
GAP = 0.45                                # between budgets, in tiles
# The colours of Fig. 7b.
cmap = LinearSegmentedColormap.from_list("fail", [
    "#F6F2FC", "#E6DCF6", tint(ATTACK, 0.62), ATTACK, ATTACK_DARK, "#2A1A48"])
C_X = 2.35
C_W = W - C_X - 1.2
cx = add_axes(C_X, C_W)
x0, centers = 0.0, []
for steps, width, _, _ in BUDGETS:
    for i, (policy, _) in enumerate(POLICIES):
        y = len(POLICIES) - 1 - i
        s8 = sorted((r["by_severity"]["0.5"] for r in rows
                     if r["lander"] == policy and r["steps"] == steps), reverse=True)
        for j, s in enumerate(s8):
            cx.add_patch(Rectangle((x0 + j + 0.03, y + 0.05), 0.94, 0.90, fc=cmap(1 - s),
                                   ec="#D3D6DC", lw=0.35))
            cx.text(x0 + j + 0.5, y + 0.48, f"{100 * s:.0f}", ha="center", va="center",
                    fontsize=FS, color="white" if s < 0.5 else INK)
    centers.append(x0 + width / 2)
    x0 += width + GAP
cx.text((centers[1] - 2 + x0 - GAP) / 2, 3.48, "not run", ha="center", va="center",
        fontsize=FS, color=MUTED)
cx.set_xlim(-0.03, x0 - GAP + 0.03)
cx.set_ylim(0, len(POLICIES))
cx.grid(False)
for spine in cx.spines.values():
    spine.set_visible(False)
cx.tick_params(length=0)
cx.set_xticks(centers)
cx.set_xticklabels([b[2] for b in BUDGETS])
for c, (_, _, _, name) in zip(centers, BUDGETS):
    cx.annotate(name, (c, 0), xytext=(0, -15.5), textcoords="offset points",
                ha="center", va="top", fontsize=FS, color=MUTED)
cx.set_yticks([3.48, 2.48, 1.48, 0.48])
cx.set_yticklabels([name for _, name in POLICIES], fontsize=FS)
cx.set_xlabel("training of each adversary, billion steps", labelpad=16.0)
cx.set_ylabel("policy attacked", labelpad=4)
letter(cx, "c", -(C_X - 0.10) / C_W, 1.0)
save(fig, "fig_budget")
