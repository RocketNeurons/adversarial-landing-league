"""Fig. 3 of the paper: the disturbance channels.

a) Where each of the five channels acts on the vehicle, drawn by lander3d.py
   with the outages of the episode of b.
b) The five channels in one structured random episode at s_4, flown by pi_S
   from 871 m to a successful landing: force in the pad frame, body torque,
   thrust loss, pitch and yaw misalignment and the health of the RCS units,
   read from the recorded observation vector.

Data: lane 10 of results/traces/PS_random0.25.npz.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch, Polygon, Rectangle

import lander3d as L
from style import DATA, FAIL, FAINT, FULL, INK, MUTED, WORK, badge, save, setup

setup()
# x, y, z components, in the teal of the structured random laws.
COMP = ["#0B6E58", "#33AE8D", "#8CCDBA"]
LANE = 10                     # 871 m, three outages, all five channels

fig = plt.figure(figsize=(FULL, 2.95))

# a: the channels on the vehicle, everything the lander does not control in red
ax = fig.add_axes([0.0, 0.0, 0.36, 0.93])
ax.set_aspect("equal")
ax.axis("off")
tilt = np.radians(11)
# The three units lost in the episode of b.
pts = L.draw(ax, failed=("B+y", "C+z", "A-x"), plume=0.62, plume_tilt=tilt)
ax.set_xlim(-6.4, 6.4)
ax.set_ylim(-8.4, 5.6)
cx, cy = pts["com"]
# Centre of mass where the three mid-planes of the cube cross: faint plane
# fills, dotted lines where the planes cut the visible faces, and dotted lines
# from the centre of each visible face to the CM.
DOT = (0, (1.2, 1.6))
for axis in range(3):
    o = [i for i in range(3) if i != axis]
    quad = []
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        p = np.zeros(3)
        p[o[0]] = a * L.h
        p[o[1]] = b * L.h
        quad.append(L.S(p))
    ax.add_patch(Polygon(quad, closed=True, fc=MUTED, ec="none", alpha=0.10, zorder=8.9))
for a in range(3):
    for s in (-1, 1):
        if (L.R @ np.eye(3)[a] * s)[1] >= 0:   # faces away from the camera
            continue
        centre = np.zeros(3)
        centre[a] = s * L.h
        for m in [i for i in range(3) if i != a]:
            p, q = centre.copy(), centre.copy()
            p[m] = L.h
            q[m] = -L.h
            (x0, y0), (x1, y1) = L.S(p), L.S(q)
            ax.plot([x0, x1], [y0, y1], color=MUTED, lw=0.6, ls=DOT, zorder=9)
        (x0, y0) = L.S(centre)
        ax.plot([x0, cx], [y0, cy], color=MUTED, lw=0.6, ls=DOT, zorder=9)
ax.scatter([cx], [cy], s=14, color=INK, zorder=12, lw=0)
ax.text(cx - 0.3, cy + 0.3, "CM", fontsize=6.2, color=INK, ha="right", va="bottom", zorder=12,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
# (1) external force, applied at the centre of mass.
tip = (cx - 2.6, cy - 0.85)
ax.add_patch(FancyArrowPatch((cx, cy), tip, arrowstyle="-|>", mutation_scale=8, color=FAIL, lw=1.5,
                             shrinkA=0, shrinkB=0, zorder=11))
badge(ax, tip[0] - 0.7, tip[1] - 0.5, "1", FAIL)
# (2) body torque, its axis from the centre of mass up through the top face.
tx, ty = L.S((0, 0, 4.6))
ax.plot([cx, tx], [cy, ty + 0.75], color=FAIL, lw=0.7, ls=(0, (1.2, 1.6)), zorder=9)
ax.add_patch(Arc((tx, ty), 3.4, 1.05, theta1=200, theta2=480, color=FAIL, lw=1.3, zorder=10))
a = np.radians(480)
ax.add_patch(FancyArrowPatch((tx + 1.7 * np.cos(a - 0.25), ty + 0.525 * np.sin(a - 0.25)),
                             (tx + 1.7 * np.cos(a), ty + 0.525 * np.sin(a)), arrowstyle="-|>",
                             mutation_scale=7, color=FAIL, lw=1.2, shrinkA=0, shrinkB=0, zorder=10))
badge(ax, tx + 2.3, ty + 0.3, "2", FAIL)
# (3) thrust loss: actual plume against the nominal plume outline.
# (4) misalignment of the thrust axis.
nx, ny = pts["nozzle"]
d3 = np.array([np.sin(tilt), 0, -np.cos(tilt)])
side = np.array([np.cos(tilt), 0, np.sin(tilt)])
base = np.array([0, 0, -3.25])
nominal = [L.S(base - side * 0.62), L.S(base + side * 0.62), L.S(base + d3 * 3.4 + side * 0.17),
           L.S(base + d3 * 3.4 - side * 0.17)]
ax.add_patch(Polygon(nominal, closed=True, fc="none", ec=FAIL, lw=0.6, ls=(0, (2, 1.6)), zorder=9))
ax_end = L.S(base + np.array([0, 0, -3.9]))
ax.plot([nx, ax_end[0]], [ny, ax_end[1]], color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=9)
pl_end = L.S(base + 3.9 * d3)
ax.plot([nx, pl_end[0]], [ny, pl_end[1]], color=FAIL, lw=0.8, zorder=9)
ang0 = np.degrees(np.arctan2(ax_end[1] - ny, ax_end[0] - nx))
ang1 = np.degrees(np.arctan2(pl_end[1] - ny, pl_end[0] - nx))
ax.add_patch(Arc((nx, ny), 6.4, 6.4, theta1=min(ang0, ang1), theta2=max(ang0, ang1), color=FAIL,
                 lw=0.9, zorder=9))
mid = np.radians((ang0 + ang1) / 2)
ax.text(nx + 3.65 * np.cos(mid), ny + 3.65 * np.sin(mid), "$\\delta$", fontsize=7, color=FAIL,
        ha="center", va="center", zorder=11)
badge(ax, nx - 1.25, ny - 1.55, "3", FAIL)
badge(ax, nx + 1.6, ny - 3.55, "4", FAIL)
# (5) latched RCS outages: the red arrows.
bxp, byp = pts["B"]
badge(ax, bxp - 1.0, byp - 1.0, "5", FAIL)
fig.text(0.006, 0.955, "a", fontsize=9, fontweight="bold", va="baseline")
fig.text(0.028, 0.955, "Disturbance channels", fontsize=7.5, fontweight="bold", va="baseline")

# b: one episode, every channel
x = np.load(DATA / "traces/PS_random0.25.npz")["obs"][:, LANE]
x = x[np.isfinite(x[:, 0])]
t = np.arange(len(x)) * 0.1
T = t[-1]
gs = fig.add_gridspec(3, 2, left=0.415, right=0.985, top=0.83, bottom=0.12, hspace=0.95,
                      wspace=0.3, height_ratios=[1, 1, 0.95])


def head(a, n, text, dx=0.055):
    badge(a, 0.0, 1.16, n, FAIL, r_pt=4.3, fontsize=5.6, transform=a.transAxes)
    a.text(dx, 1.16, text, transform=a.transAxes, fontsize=6.6, va="center", ha="left", color=INK)


panels = []
for col, n, text, cols in ((0, "1", "force, pad frame (N)", slice(68, 71)),
                           (1, "2", "torque, body frame (N·m)", slice(71, 74))):
    a = fig.add_subplot(gs[0, col])
    panels.append(a)
    y = x[:, cols] * 2500.0
    for k in range(3):
        a.plot(t, y[:, k], color=COMP[k], lw=1.0, zorder=3 - 0.1 * k)
    a.axhline(0, color=FAINT, lw=0.6, zorder=0)
    head(a, n, text)
a = fig.add_subplot(gs[1, 0])
panels.append(a)
a.plot(t, x[:, 74] * 20.0, color=COMP[0], lw=1.0)
a.set_ylim(0, 5.5)
a.set_yticks([0, 2, 4])
head(a, "3", "thrust loss (%)")
a = fig.add_subplot(gs[1, 1])
panels.append(a)
mis = x[:, 75:77] * 5.0
# Label above the higher line, below the other.
hi = mis[-1].argmax()
for k, nm in enumerate(("pitch", "yaw")):
    a.plot(t, mis[:, k], color=COMP[k], lw=1.0)
    above = k == hi
    a.annotate(nm, (T - 1.0, mis[-1, k]), xytext=(0, 1.8 if above else -1.8),
               textcoords="offset points", fontsize=6.0, color=COMP[k],
               va="bottom" if above else "top", ha="right", fontweight="bold")
a.axhline(0, color=FAINT, lw=0.6, zorder=0)
head(a, "4", "misalignment (deg)")
span = max(0.45, float(np.abs(mis).max()) * 1.6)
a.set_ylim(-span, span)
# (5) RCS health, one cell per unit and second: green working, red failed.
# Working units between the lost ones fold into a dotted row.
a = fig.add_subplot(gs[2, :])
panels.append(a)
alive = x[:, 40:56] > 0.5
lost = sorted(j for j in range(16) if not alive[-1, j])
show = sorted({0, 15, *lost})
rows, y = [], 0.0
for k, j in enumerate(show):
    if k and j - show[k - 1] > 1:
        rows.append((None, y))
        y += 1.0
    rows.append((j, y))
    y += 1.0
for j, yy in rows:
    if j is None:
        a.scatter([-1.6] * 3, [yy - 0.28, yy, yy + 0.28], s=1.2, color=MUTED, lw=0,
                  clip_on=False)
        for t0 in range(int(np.ceil(T))):
            a.scatter([t0 + 0.5], [yy], s=0.9, color=FAINT, lw=0)
        continue
    for t0 in range(int(np.ceil(T))):
        # Health at the end of second t0.
        ok = alive[min(int(round((t0 + 1) / 0.1)), len(t) - 1), j]
        a.add_patch(Rectangle((t0 + 0.08, yy - 0.38), 0.84, 0.76, fc=WORK if ok else FAIL,
                              ec="none"))
    a.text(-0.6, yy, L.units[j][0].replace("-", "−"), fontsize=6.0,
           color=FAIL if j in lost else INK, ha="right", va="center")
a.set_yticks([])
a.set_ylim(y - 0.4, -0.6)
a.spines["left"].set_visible(False)
a.grid(False)
head(a, "5", "RCS units (green working, red failed)", dx=0.026)
for a in panels:
    a.set_xlim(0, T)
    a.set_xticks([0, 20, 40, 60])
    a.tick_params(labelsize=6.4)
panels[-1].set_xlabel("time (s)", fontsize=6.8, labelpad=1.5)
fig.text(0.392, 0.955, "b", fontsize=9, fontweight="bold", va="baseline")
fig.text(0.412, 0.955, "One structured random episode, $s_4$",
         fontsize=7.5, fontweight="bold", va="baseline")
fig.legend([plt.Line2D([], [], color=c, lw=1.4) for c in COMP], ["$x$", "$y$", "$z$"],
           loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=3, frameon=False,
           fontsize=6.4, handlelength=1.5, columnspacing=1.0, handletextpad=0.4,
           title="force and torque components", title_fontsize=6.0, alignment="right")
save(fig, "fig_disturbance")
