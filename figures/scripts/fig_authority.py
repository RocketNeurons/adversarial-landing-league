"""Fig. 4 of the paper: torque authority after the worst admissible outages.

For every severity, the number of RCS outages the simulator allows there
(adv_rcs_threshold_* and adv_rcs_cap_* in configs/env_adversarial.ini) and the
worst outage set each rule admits, the one that leaves the least torque about
its weakest direction. The per-axis rule keeps at least three units per torque
direction and admits sets with no torque at all about a body diagonal. The
final rule also keeps 1.5 times the adversary's torque bound, as the simulator
does with adv_rcs_min_alive_per_axis = 3 and adv_rcs_authority_margin = 1.5.
The severity axis is the one of Fig. 6, with the same size in inches, limits
and ticks.

Reads nothing under results/: the authority is computed from the RCS layout of
lander3d.py.
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import offset_copy

import lander3d as L
from style import ATTACK_DARK, COL, FAIL, FS, GRID, INK, MUTED, save, setup, slev

setup()
# Torque of each unit (N·m).
TAU = np.array([np.cross(pos, 440.0 * d) for _, pos, d in L.units])


def authority(off=()):
    """Largest torque the units not in off produce about their weakest
    direction: the smallest support of their torques over the normals of every
    pair of them, exact, as pl_rcs_authority computes it in the simulator."""
    g = TAU[[i for i in range(16) if i not in off]]
    best = np.inf
    for i, j in itertools.combinations(range(len(g)), 2):
        n = np.cross(g[i], g[j])
        norm = np.linalg.norm(n)
        if norm <= 1e-6 * np.linalg.norm(g[i]) * np.linalg.norm(g[j]):
            continue                                            # parallel pair
        d = g @ n / norm
        best = min(best, d[d > 0].sum(), -d[d < 0].sum())
    # Fewer than two independent torques: no authority.
    return 0.0 if np.isinf(best) else best


def per_axis_ok(off):
    """The per-axis rule: at least three working units per torque direction."""
    return all(sum(1 for i in range(16) if i not in off and sg * TAU[i][k] > 1e-6) >= 3
               for k in range(3) for sg in (1, -1))


# Size and authority of every set of 1-4 outages the per-axis rule admits.
sets = [(len(c), authority(c)) for n in range(1, 5)
        for c in itertools.combinations(range(16), n) if per_axis_ok(c)]
INTACT = authority()
LV = INTACT / 3            # 1016 N·m: each worst outage takes a third
# Severities from which 1, 2, 3 and 4 outages are allowed (adv_rcs_threshold_*).
STEPS = [0.03125, 0.09375, 0.15625, 0.3125]
sv = np.linspace(0, 0.5, 2001)
cap = np.searchsorted(STEPS, sv, side="right")
per_axis = np.array([min([INTACT] + [a for n, a in sets if n <= c]) for c in cap])
final = np.array([min([INTACT] + [a for n, a in sets if n <= c and a >= 1.5 * 2500 * v])
                  for c, v in zip(cap, sv)])
bound = 2500.0 * sv
SX = LV / (1.5 * 2500.0)   # the floor passes 1016 N·m here (s = 0.271)

W, H = COL, 2.15
fig = plt.figure(figsize=(W, H))
# Margins (in): left 0.52, right 0.10, bottom 0.39, top 0.26.
ax = fig.add_axes([0.52 / W, 0.39 / H, 2.78 / W, 1.50 / H])
ax.plot(sv, bound, color=ATTACK_DARK, lw=1.2)
ax.plot(sv, 1.5 * bound, color=ATTACK_DARK, lw=0.7, ls=(0, (2, 1.6)))
ax.plot(sv, final, color=INK, lw=1.7, drawstyle="steps-post", zorder=4)
ax.plot(sv, per_axis, color=FAIL, lw=0.8, ls=(0, (3, 1.6)),
        drawstyle="steps-post", zorder=5)
ax.plot([SX], [LV], marker="o", ms=4.2, mfc="white", mec=ATTACK_DARK, mew=0.9, zorder=6,
        clip_on=False)
ax.set_xlim(-0.012, 0.512)
ax.set_ylim(-80, 3400)
ax.set_yticks([0, LV, 2 * LV, 3 * LV])
ax.set_yticklabels(["0", "1016", "2032", "3048"])
ax.set_xticks([j / 16 for j in range(9)])
ax.set_xticklabels([slev(j / 16) for j in range(9)])
ax.set_xlabel("severity level")
ax.set_ylabel("torque authority (N·m)")

# Outages allowed at each severity, on top.
edges = [0.0] + STEPS + [0.5]
for k, (a, b) in enumerate(zip(edges, edges[1:])):
    if k:
        ax.axvline(a, color=GRID, lw=0.6, zorder=0)
    ax.text((a + b) / 2, 3600, str(k),
            ha="center", va="center", fontsize=FS, color=MUTED, clip_on=False)
ax.text(-0.012, 3600, "outages\nallowed", ha="right", va="center", fontsize=FS,
        color=MUTED, linespacing=1.05, clip_on=False,
        transform=offset_copy(ax.transData, fig=fig, x=-3, units="points"))

ax.text(0.385, 2 * LV + 80, "final rule",
        ha="center", va="bottom", fontsize=FS, color=INK, fontweight="bold")
ax.text(0.5, 60, "per-axis rule: no torque\nabout a body diagonal", ha="right",
        multialignment="center", va="bottom", fontsize=FS, color=FAIL, linespacing=1.1)
ax.text(0.004, INTACT + 70, "intact vehicle",
        ha="left", va="bottom", fontsize=FS, color=MUTED)


def along(x, k, text, dy_pt, ha="center", **kw):
    """Label parallel to the line y = k s, offset across it by dy_pt points."""
    p0 = ax.transData.transform((x - 0.02, k * (x - 0.02)))
    p1 = ax.transData.transform((x + 0.02, k * (x + 0.02)))
    ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    r = np.radians(ang)
    ax.annotate(text, (x, k * x), xytext=(-np.sin(r) * dy_pt, np.cos(r) * dy_pt),
                textcoords="offset points", rotation=ang, rotation_mode="anchor", ha=ha,
                va="center", fontsize=FS, **kw)


fig.canvas.draw()
along(0.262, 2500.0, "adversary's torque bound", -4.5, color=ATTACK_DARK)
along(SX + 0.016, 3750.0, "floor, 1.5 × bound", 4.6, ha="left", color=ATTACK_DARK)
save(fig, "fig_authority")
