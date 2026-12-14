"""Fig. 7 of the paper: every landing policy after training.

a) Success at s_8 of pi_0, pi_S and the ten league policies pi_L^(1..10)
   without disturbances, under the structured random laws and against the
   whole adversary population: the 80 adversaries of the ten rounds, alpha_0
   and the four fresh adversaries of the two audits. Marker colour names the
   policy, marker shape and line style the condition. The population value is
   the mean over the adversaries of the success against each, so that every
   adversary counts once. The band is the range of the four leagues trained to
   the end, each against its own adversaries.
b) Every policy of the league (columns, on the x axis of a) against every
   adversary of the league (rows, grouped by the round that trained them,
   alpha_0 first), the mean success at s_4 and s_8. Outlined: each policy
   against the adversaries trained against it.
c-g) One row per measure and one column per condition, each cell comparing
   pi_0, pi_S and pi_L as densities:
   c) distance from the pad center where every episode ends,
   d-f) speed, tilt and body rate at first contact of the successful landings,
   g) propellant of each successful landing beyond that of pi_0 without
      disturbances from the same start, the starts paired by lane and by the
      index of the episode within its lane (only lanes 0-127 of the population
      runs share a start with pi_0).
   Dashed lines mark the success limits and ticks the medians. A policy with
   fewer than 20 episodes in a cell gets no curve.

Data: results/landing/<policy>_<condition>.eval.json for the success without
disturbances and under random laws,
results/landing_full_population/<policy>_pool0.5.{eval,probe}.json for the
population, results/leagues/leagues.json for the band, the crossplay matrix of
results/league/final_round10.json (one cohort of 1024 episodes per severity
level) with the rounds of results/league/league_progress.json for b, and the
per-episode records <policy>_<condition>.probe.json of P0, PS and L10 for c-g.
Only the first episodes of every lane up to the quota of the evaluation count.
"""
import collections
import json
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from style import (ATTACK, ATTACK_DARK, DATA, FAINT, FM, FS, FULL, INK, LEAGUE,
                   LS_NOMINAL, LS_RANDOM, MUTED, NOMINAL, ROBUST, letter, rich, save,
                   setup, tint)

setup()
SEV = "0.5"
MIN_N = 20


def path(tag, ext):
    folder = "landing_full_population" if "_pool" in tag else "landing"
    return DATA / folder / f"{tag}.{ext}"


def records(tag):
    """Probe records of the episodes the evaluation scores, each with its
    index within its lane."""
    r = json.loads(path(tag, "probe.json").read_text())
    n = json.loads(path(tag, "eval.json").read_text())["episodes"]
    quota = round(n / len({e["lane"] for e in r}))
    seen, keep = collections.Counter(), []
    for e in r:
        if seen[e["lane"]] < quota:
            e["idx"] = seen[e["lane"]]
            keep.append(e)
            seen[e["lane"]] += 1
    return keep


def success(tag):
    if "_pool" in tag:            # every adversary weighted equally
        by = collections.defaultdict(list)
        for e in records(tag):
            by[e["opp"]].append(e["ok"])
        return float(np.mean([np.mean(v) for v in by.values()]))
    return json.loads(path(tag, "eval.json").read_text())["env"]["success_rate"]


# Propellant of pi_0 without disturbances, by start.
BASE = {(e["lane"], e["idx"]): e["fuel"] for e in records("P0_nominal")}


def measure(tag, key):
    """One measure over the episodes of a run: the distance from the pad for
    every episode, the others for the successful landings, the propellant as
    the extra over pi_0 from the same start (%)."""
    r = records(tag)
    if key == "dist":
        return np.array([np.hypot(e["x"], e["y"]) for e in r])
    ok = [e for e in r if e["ok"]]
    if key == "fuel":
        return np.array([100 * (e["fuel"] / BASE[(e["lane"], e["idx"])] - 1)
                         for e in ok if (e["lane"], e["idx"]) in BASE])
    return np.array([e[key] for e in ok])


# Layout in inches.
W = FULL
L_IN, R_IN = 0.62, 0.10
XPAD = 0.82                   # x margin of a and b, room for the labels of the end points
A_TOP, A_H = 0.08, 1.25       # panel a
A_GAP = 0.43                  # under a: the names of the policies, shared with b
B_H = 2.15                    # panel b
B_GAP = 0.47                  # under b: its legend and colour bar
HEAD = 0.35                   # column titles, on two lines
ROW_H, ROW_GAP = 0.37, 0.37   # cell of c-g, space under it for ticks and label
NROW = 5
COL_GAP = 0.34                # room for the end tick labels of neighbouring cells
R_GRID = 0.18                 # right margin of c-g, half of the last tick label
H = (A_TOP + A_H + A_GAP + B_H + B_GAP + HEAD + NROW * ROW_H + (NROW - 1) * ROW_GAP
     + 0.34)
CW = (W - L_IN - R_GRID - 2 * COL_GAP) / 3
fig = plt.figure(figsize=(W, H))


def add_axes(x, y_top, w, h):
    """Axes placed in inches, y_top measured down from the top of the figure."""
    return fig.add_axes([x / W, (H - y_top - h) / H, w / W, h / H])


def put(box, x_in, y_in, ha=0.0):
    """Box placed in inches from the top left, aligned at the fraction ha of
    its width."""
    fig.add_artist(AnnotationBbox(box, (x_in / W, (H - y_in) / H),
                                  xycoords="figure fraction", box_alignment=(ha, 0.5),
                                  frameon=False, pad=0, annotation_clip=False))


# a: success
LANDERS = ([("P0", r"$\pi_0$", NOMINAL), ("PS", r"$\pi_S$", ROBUST)]
           + [(f"L{k}", rf"$\pi_L^{{({k})}}$", LEAGUE) for k in range(1, 11)])
X = np.arange(len(LANDERS), dtype=float)
CONDS = [("nominal", "no disturbance", "o", LS_NOMINAL, 0.9),
         (f"random{SEV}", "structured random", "s", LS_RANDOM, 0.9),
         (f"pool{SEV}", "adversary population", "D", "-", 1.5)]
ax = add_axes(L_IN, A_TOP, W - L_IN - R_IN, A_H)
for j, (cond, label, mk, ls, lw) in enumerate(CONDS):
    xs = X + (j - 1) * 0.12
    ys = np.array([success(f"{tag}_{cond}") for tag, _, _ in LANDERS])
    ax.plot(xs, ys, color=MUTED if j < 2 else INK, lw=lw, ls=ls, zorder=3 + 0.1 * j)
    if cond == f"pool{SEV}":
        leagues = json.loads((DATA / "leagues" / "leagues.json").read_text())["leagues"]
        runs = np.array([x["population_s8"] for x in leagues if "final" in x])
        assert len(runs) == 4 and np.allclose(runs[0], ys[1:])    # the first is the paper's
        ax.fill_between(xs[1:], runs.min(0), runs.max(0), color=tint(LEAGUE, 0.22), lw=0, zorder=2)
    ax.scatter(xs, ys, s=24 if mk != "D" else 20, marker=mk,
               c=[c for _, _, c in LANDERS], edgecolor="white", lw=0.5,
               zorder=5, clip_on=False)
    if cond == f"pool{SEV}":
        for x, y in zip(xs[1:], ys[1:]):
            ax.annotate(f"{100 * y:.0f}%", (x, y), xytext=(3, -5.5),
                        textcoords="offset points", ha="left", va="top",
                        fontsize=FS, fontweight="bold", color=INK, zorder=4.5)
    if cond == f"random{SEV}":    # pi_0 under random disturbances
        ax.annotate(f"{100 * ys[0]:.0f}%", (xs[0], ys[0]), xytext=(-5, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=FS, fontweight="bold", color=INK)
ax.set_xlim(-XPAD, X[-1] + XPAD)
ax.set_ylim(-0.03, 1.03)
ax.set_yticks(np.linspace(0, 1, 6))
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.spines["left"].set_bounds(0, 1)
ax.spines["bottom"].set_visible(False)
ax.set_ylabel("landing success")
ax.set_xticks(X)
ax.set_xticklabels([n for _, n, _ in LANDERS], fontsize=FM)
ax.tick_params(axis="x", length=0)
letter(ax, "a", -(L_IN - 0.10) / (W - L_IN - R_IN), 1.0)

# Legend of a: conditions (marker shape, line style) and policies (colour), its
# top left at (lx, ly).
LEG_DY = 0.16                 # line spacing of the legend
lx, ly = W - R_IN - 2.92, A_TOP + A_H - 0.62
for k, (_, label, mk, ls, lw) in enumerate(CONDS):
    y = ly + k * LEG_DY
    fig.add_artist(Line2D([lx / W, (lx + 0.26) / W], [(H - y) / H] * 2,
                          transform=fig.transFigure,
                          color=MUTED if k < 2 else INK, lw=lw, ls=ls))
    fig.add_artist(Line2D([(lx + 0.13) / W], [(H - y) / H],
                          transform=fig.transFigure, ls="none", marker=mk,
                          ms=3.9 if mk != "D" else 3.5,
                          mfc=FAINT, mec="white", mew=0.5))
    put(rich([label]), lx + 0.31, y)
y = ly + 3 * LEG_DY
fig.add_artist(Rectangle((lx / W, (H - y - 0.04) / H), 0.26 / W, 0.08 / H,
                         transform=fig.transFigure, fc=tint(LEAGUE, 0.22), lw=0))
put(rich(["range of four leagues"]), lx + 0.31, y)
lx2 = lx + 1.74
for k, (sym, word, c) in enumerate([(r"$\pi_0$", " nominal", NOMINAL),
                                    (r"$\pi_S$", " stochastic", ROBUST),
                                    (r"$\pi_L$", " league", LEAGUE)]):
    y = ly + k * LEG_DY
    fig.add_artist(Rectangle((lx2 / W, (H - y - 0.035) / H), 0.11 / W, 0.07 / H,
                             transform=fig.transFigure, fc=c, lw=0))
    put(rich([sym, word]), lx2 + 0.16, y)

# b: every policy against every adversary
rounds = json.loads((DATA / "league/league_progress.json").read_text())["rounds"]
# Every round promotes its policy, so round k attacks the policy of column k.
assert all(r["accepted"] for r in rounds)
born = {}
for r in rounds:
    for a in r["blocks"][0]["before"]["attackers"]:
        born.setdefault(a, r["round"])        # alpha_0 is folded into round 1
# Rows: by round, alpha_0 first, then by strategy and name.
STRAT = {"scratch": 1, "warm": 2, "midrange": 3, "history": 4}
order = sorted(born, key=lambda a: (
    born[a], 0 if a == "alpha0" else STRAT[a.split("-")[2]], a))
# Crossplay: the attackers are keyed by checkpoint hash, the first ones in the
# order of the archive.
F = json.loads((DATA / "league/final_round10.json").read_text())
cp = F["crossplay"]
arch = ["alpha0"] + [q.split("/")[-2].removesuffix("-a0") for q in F["archive"][1:]]
assert set(born) <= set(arch) and len(cp["defenders"]) == len(LANDERS) - 1
cell = {(i, a): (cp["success"][d][h]["0.25"] + cp["success"][d][h]["0.5"]) / 2
        for i, d in enumerate(cp["defenders"])
        for h, a in zip(cp["attackers"], arch)}
cmap = LinearSegmentedColormap.from_list(
    "fail", ["#F6F2FC", "#E6DCF6", tint(ATTACK, 0.62), ATTACK, ATTACK_DARK, "#2A1A48"])


def scale(p):
    """Colour scale of a success rate p, on log10 of the failure rate: a
    failure rate of 0.1 % or less maps to 0, one of 100 % to 1."""
    return float(np.clip((math.log10(max(1 - p, 1e-3)) + 3) / 3, 0, 1))


GROUP_GAP, CELL_W = 1.3, 0.86   # space between rounds (rows), width of a column
ypos, y = {}, 0.0
for k in range(len(rounds)):
    for a in order:
        if born[a] == k:
            ypos[a] = y
            y += 1.0
    y += GROUP_GAP
bx = add_axes(L_IN, A_TOP + A_H + A_GAP, W - L_IN - R_IN, B_H)
for i in range(len(cp["defenders"])):
    for a in order:
        bx.add_patch(Rectangle((i + 1 - CELL_W / 2, ypos[a] + 0.07), CELL_W, 0.86,
                               fc=cmap(scale(cell[(i, a)])), lw=0))
for k in range(len(rounds)):
    rows = [ypos[a] for a in order if born[a] == k]
    bx.add_patch(Rectangle((k + 1 - CELL_W / 2 - 0.03, min(rows) - 0.25), CELL_W + 0.06,
                           max(rows) - min(rows) + 1.5, fc="none", ec=INK, lw=0.9,
                           zorder=5, clip_on=False))
    bx.text(0.42, (min(rows) + max(rows) + 1) / 2, f"round {k + 1}",
            ha="right", va="center", fontsize=FS, color=INK)
bx.text(len(cp["defenders"]) + CELL_W / 2 + 0.06, ypos["alpha0"] + 0.5, r"$\alpha_0$",
        ha="left", va="center", fontsize=FM, color=ATTACK_DARK, clip_on=False)
bx.set_xlim(ax.get_xlim())
bx.set_ylim(y - GROUP_GAP + 0.3, -0.3)
bx.set_xticks([])
bx.set_yticks([])
bx.grid(False)
for sp in bx.spines.values():
    sp.set_visible(False)
bx.set_ylabel("adversaries, by the round\nthat trained them", labelpad=14)
letter(bx, "b", -(L_IN - 0.10) / (W - L_IN - R_IN), 1.0)
# Legend of b under it, on two lines (yl, yl2) and as wide as the matrix: the
# outline from the left edge of the pi_S column (x0), the colour bar up to the
# right edge of the last column (x1).
yl = A_TOP + A_H + A_GAP + B_H + 0.13
yl2 = yl + 0.142


def x_of(x):
    """Position in inches of the x coordinate of panel b."""
    return L_IN + (W - L_IN - R_IN) * (x + XPAD) / (len(LANDERS) - 1 + 2 * XPAD)


x0, x1 = x_of(1 - CELL_W / 2), x_of(len(LANDERS) - 1 + CELL_W / 2)
BAR_W = 1.50
fig.add_artist(Rectangle((x0 / W, (H - yl - 0.045) / H), 0.16 / W, 0.09 / H,
                         transform=fig.transFigure, fc="none", ec=INK, lw=0.9))
put(rich(["each policy against the"], MUTED), x0 + 0.22, yl)
put(rich(["adversaries trained against it"], MUTED), x0 + 0.22, yl2)
cax = add_axes(x1 - BAR_W, yl - 0.045, BAR_W, 0.09)
cax.imshow(np.linspace(1, 0, 256)[None], aspect="auto", cmap=cmap, extent=(0, 1, 0, 1))
cax.set_yticks([])
cax.grid(False)
cax.set_xticks([1 - scale(p) for p in (0.0, 0.9, 0.99, 0.999)])
cax.set_xticklabels(["0%", "90%", "99%", "99.9%"])
cax.tick_params(length=1.5, labelsize=FS, pad=1.2)
for sp in cax.spines.values():
    sp.set_visible(False)
put(rich(["success, mean"], MUTED), x1 - BAR_W - 0.24, yl, ha=1.0)
put(rich(["of ", r"$s_4$", " and ", r"$s_8$"], MUTED), x1 - BAR_W - 0.24, yl2, ha=1.0)

# c-g: densities
COLS = [("nominal", "no disturbance"), (f"random{SEV}", "structured random"),
        (f"pool{SEV}", "adversary population")]
TRIO = [("P0", NOMINAL), ("PS", ROBUST), ("L10", LEAGUE)]
# Rows: key, x label, log axis, x range, ticks, tick labels, then the limit,
# its line style, its label and the side of the line where the label goes.
ROWS = [
    ("dist", "distance from pad center, m", True, (0.1, 5000),
     [0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1000"],
     15.0, "dash", "15 m", "right"),
    ("v_contact", "speed at first contact, m/s", False, (0.5, 2.0),
     [0.5, 1.0, 1.5, 2.0], ["0.5", "1", "1.5", "2"],
     1.5, "dash", "1.5 m/s", "right"),
    ("tilt_contact", "tilt at first contact, deg", False, (0, 25),
     [0, 5, 10, 15, 20, 25], None,
     20.0, "dash", "20°", "left"),
    ("rate_contact", "body rate at first contact, rad/s", False, (0, 0.5),
     [0, 0.1, 0.2, 0.3, 0.4, 0.5], None,
     0.4, "dash", "0.4 rad/s", "left"),
    ("fuel", "extra propellant, %", False, (-20, 20),
     [-20, -10, 0, 10, 20], ["−20", "−10", "0", "+10", "+20"],
     0.0, "solid", None, None),
]


def density(v, lo, hi, log):
    """Gaussian KDE with Silverman's bandwidth, at least 1/300 of the axis, on
    the plotted axis (log10 for log axes), area 1 on that axis."""
    u = np.log10(np.clip(v, lo, hi)) if log else v
    g = np.linspace(np.log10(lo), np.log10(hi), 600) if log else np.linspace(lo, hi, 600)
    s = min(np.std(u, ddof=1), (np.percentile(u, 75) - np.percentile(u, 25)) / 1.34)
    bw = max(0.9 * s * len(u) ** -0.2, (g[-1] - g[0]) / 300)
    k = (np.exp(-0.5 * ((g[:, None] - u[None]) / bw) ** 2).sum(1)
         / (len(u) * bw * np.sqrt(2 * np.pi)))
    return (10 ** g if log else g), k


y0 = A_TOP + A_H + A_GAP + B_H + B_GAP
# Column titles, with a note under the last one.
for c, (cond, title) in enumerate(COLS):
    xc = L_IN + c * (CW + COL_GAP) + CW / 2
    put(rich([title]), xc, y0 + 0.08, ha=0.5)
    if cond.startswith("pool"):       # pi_0 has no curve in d-g of this column
        put(rich(["(", r"$\pi_0$", " lands none)"], MUTED), xc, y0 + 0.235, ha=0.5)
for r, (key, xlabel, log, (lo, hi), ticks, tlabels,
        ref, refstyle, reflabel, refside) in enumerate(ROWS):
    top = y0 + HEAD + r * (ROW_H + ROW_GAP)
    for c, (cond, _) in enumerate(COLS):
        cx = add_axes(L_IN + c * (CW + COL_GAP), top, CW, ROW_H)
        curves, spikes = [], []
        for tag, color in TRIO:
            v = measure(f"{tag}_{cond}", key)
            if key == "fuel" and tag == "P0" and cond == "nominal":
                spikes.append(color)      # pi_0 against itself: exactly 0
            elif len(v) >= MIN_N:
                g, k = density(v, lo, hi, log)
                curves.append((g, color, k, np.median(v)))
        ymax = max(k.max() for _, _, k, _ in curves) * 1.08
        cx.axvline(ref, color=MUTED, lw=0.7,
                   ls=(0, (4, 2)) if refstyle == "dash" else "-", zorder=1)
        for color in spikes:
            cx.plot([0, 0], [0, ymax / 1.08], color=color, lw=1.4, zorder=4,
                    solid_capstyle="butt")
        for g, color, k, med in curves:
            cx.fill_between(g, 0, k, color=color, alpha=0.22, lw=0, zorder=2)
            cx.plot(g, k, color=color, lw=0.9, zorder=3)
            cx.plot([med, med], [0, 0.13 * ymax], color=color, lw=1.1, zorder=4,
                    solid_capstyle="butt")
        if log:
            cx.set_xscale("log")
        cx.set_xlim(lo, hi)
        cx.set_ylim(0, ymax)
        cx.set_xticks(ticks)
        if tlabels:
            cx.set_xticklabels(tlabels)
        cx.minorticks_off()
        cx.set_yticks([])
        cx.grid(False)
        cx.spines["left"].set_visible(False)
        cx.tick_params(axis="x", labelsize=FS, pad=2)
        if c == 1:
            cx.set_xlabel(xlabel, labelpad=1)
        if c == 0:
            letter(cx, "cdefg"[r], -(L_IN - 0.10) / CW, 1.0)
            if reflabel:              # the limit, once per row
                right = refside == "right"
                cx.annotate(reflabel, (ref, ymax), xytext=(3 if right else -3, -1),
                            textcoords="offset points", ha="left" if right else "right",
                            va="top", fontsize=FS, color=MUTED)
save(fig, "fig_performance")
