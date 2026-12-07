"""Fig. 1 of the paper: the lander geometry.

a) Studio render of the lander, figures/src/vehicle.png, made in Blender by
   figures/src/vehicle_scene.py, which also writes the image positions of the
   annotated points to figures/src/vehicle_proj.json.
b) The RCS units that produce torque about each body axis, from the unit layout
   of lander3d.py.

Reads nothing under results/.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MPath
from PIL import Image

import lander3d as L
from style import FAINT, FIG, FULL, INK, MUTED, badge, save, setup

setup()
CELL = "#34425a"
# Cell marker: a square of side 2 with corners of radius r.
r = 0.28
arc = np.linspace(0, np.pi / 2, 6)
pts = []
for (cx, cy), a0 in (((1 - r, 1 - r), 0), ((r - 1, 1 - r), np.pi / 2),
                     ((r - 1, r - 1), np.pi), ((1 - r, r - 1), 1.5 * np.pi)):
    pts += [(cx + r * np.cos(a0 + s), cy + r * np.sin(a0 + s)) for s in arc]
ROUNDSQ = MPath(pts + [pts[0]], closed=True)

SRC = FIG / "src"
im = Image.open(SRC / "vehicle.png").convert("RGBA")
bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
bg.alpha_composite(im)
img = np.asarray(bg.convert("RGB"))
P = json.loads((SRC / "vehicle_proj.json").read_text())
H, W = img.shape[:2]
x0, x1, y0, y1 = 0.03, 0.97, 0.07, 0.94
crop = img[int((1 - y1) * H):int((1 - y0) * H), int(x0 * W):int(x1 * W)]
hh, ww = crop.shape[:2]
# Feather the edges to white, over 10 % of the height and 20 % of the width.
fy = np.clip(np.minimum(np.arange(hh), hh - 1 - np.arange(hh)) / (0.10 * hh), 0, 1)[:, None]
fx = np.clip(np.minimum(np.arange(ww), ww - 1 - np.arange(ww)) / (0.20 * ww), 0, 1)[None, :]
fade = (np.minimum(fy, fx) ** 0.8)[..., None]
crop = np.clip(crop.astype(np.float32) / 0.90, 0, 255)   # white point
crop = (crop * fade + 255.0 * (1 - fade)).astype(np.uint8)
fig = plt.figure(figsize=(FULL, 2.85))
gs = fig.add_gridspec(1, 1, left=0.575, right=0.985, top=0.80, bottom=0.11)
AH = 0.93
aw = 2.85 * AH * crop.shape[1] / crop.shape[0] / FULL
ax = fig.add_axes([0.0, 0.01, aw, AH])
ax.imshow(crop, extent=(x0, x1, y0, y1), aspect="auto", interpolation="lanczos")
ax.set_xlim(x0, x1)
ax.set_ylim(y0, y1)
ax.set_axis_off()
for c in "ABCD":
    u = P[f"corner_{c}"]
    dx, dy = (-0.075, 0.03) if c == "C" else (0.0, 0.085)
    badge(ax, u[0] + dx, u[1] + dy, c, INK, r_pt=4.6, fontsize=5.9)
kw = dict(fontsize=6.3, color=INK, va="center", linespacing=1.3,
          arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED, shrinkA=1.5, shrinkB=1.5))
ax.annotate("16 RCS units, 440 N,\nfour per top corner", P["unit_5"],
            xytext=(0.05, 0.86), ha="left", **kw)
ax.annotate("body: 4 m cube,\n10 334 kg", P["body"],
            xytext=(0.79, 0.62), ha="left", **kw)
ax.annotate("main engine, 27 kN,\ngimbal ±6° at 0.2°/s", P["engine"],
            xytext=(0.25, 0.12), ha="left", **kw)
ax.annotate("4 legs on an\n8 m square", P["foot2"],
            xytext=(0.04, 0.55), ha="left", **kw)
for i in range(16):
    lateral = i % 4 < 2
    p0, q0 = np.array(P[f"u{i}_p"]), np.array(P[f"u{i}_q"])
    if not lateral:
        # Shorter vertical arrows keep the corners readable.
        q0 = p0 + 0.62 * (q0 - p0)
    ax.add_patch(FancyArrowPatch(p0, q0, arrowstyle="-|>", mutation_scale=5.5,
                                 color=INK if lateral else MUTED, lw=0.8,
                                 shrinkA=0, shrinkB=0, zorder=6))
ax.scatter(*P["com"], s=8, color=INK, zorder=7)
ax.text(P["com"][0] - 0.012, P["com"][1], "CM",
        fontsize=6.0, color=INK, ha="right", va="center", zorder=7)
o0 = np.array(P["axis_o"])
# Body axes, drawn in a corner of the panel along their projected directions.
o = np.array([x0 + 0.05, y0 + 0.11])
for nm in "xyz":
    q = o + (np.array(P[f"axis_{nm}"]) - o0) * 0.75
    ax.add_patch(FancyArrowPatch(o, q, arrowstyle="-|>", mutation_scale=5,
                                 color=MUTED, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(*(o + 1.4 * (q - o)), f"${nm}_b$",
            fontsize=6.0, color=MUTED, ha="center", va="center")
fig.text(0.006, 0.955, "a", fontsize=9, fontweight="bold", va="baseline")

# b: torque-authority map, one row per torque direction and one column per unit
bx = fig.add_subplot(gs[0, 0])
bx.grid(False)
M = np.zeros((6, 16))
for j, (_, pos, d) in enumerate(L.units):
    tau = np.cross(pos, 440.0 * d)
    for a in range(3):
        if tau[a] > 1e-6:
            M[2 * a, j] = tau[a]
        if tau[a] < -1e-6:
            M[2 * a + 1, j] = -tau[a]
gx = lambda j: j + 0.45 * (j // 4)        # small gap between corner groups
for i in range(6):
    if i % 2 == 0:
        bx.add_patch(FancyBboxPatch((-0.55, i - 0.45), gx(15) + 1.1, 0.9,
                                    boxstyle="round,pad=0,rounding_size=0.25",
                                    fc="#f3f4f6", ec="none", zorder=0))
for i in range(6):
    for j in range(16):
        if M[i, j] > 0:
            bx.scatter(gx(j), i, s=58, marker=ROUNDSQ, color=CELL, lw=0, zorder=3)
        else:
            bx.scatter(gx(j), i, s=2.2, color=FAINT, lw=0, zorder=2)
    bx.text(gx(15) + 1.15, i, f"{int((M[i] > 0).sum())}",
            fontsize=6.4, ha="center", va="center", color=INK)
bx.text(gx(15) + 1.15, -1.05, "units",
        fontsize=6.0, ha="center", va="center", color=MUTED)
for k, c in enumerate("ABCD"):
    xc = (gx(4 * k) + gx(4 * k + 3)) / 2
    badge(bx, xc, -1.05, c, INK, r_pt=4.3, fontsize=5.6)
    bx.plot([gx(4 * k) - 0.3, gx(4 * k + 3) + 0.3], [-0.62, -0.62], color=FAINT, lw=0.5)
bx.set_xticks([gx(j) for j in range(16)])
bx.set_xticklabels([f"${u[0][1:]}$" for u in L.units], fontsize=6.5)
bx.set_yticks(range(6))
bx.set_yticklabels(["$+x$", "$-x$", "$+y$", "$-y$", "$+z$", "$-z$"])
bx.set_ylabel("torque about body axis")
bx.set_xlabel("RCS unit by corner (force direction)")
bx.set_ylim(5.6, -1.55)
bx.set_xlim(-0.75, gx(15) + 1.75)
for sp in bx.spines.values():
    sp.set_visible(False)
bx.tick_params(length=0, pad=2)
fig.text(0.505, 0.955, "b", fontsize=9, fontweight="bold", va="baseline")
fig.text(0.527, 0.955, "Units serving each torque direction",
         fontsize=7.5, fontweight="bold", va="baseline")
fig.text(0.527, 0.905, "880 N·m per unit about each marked direction",
         fontsize=6.2, color=MUTED, va="baseline")
save(fig, "fig_vehicle")
