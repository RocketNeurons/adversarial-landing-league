"""Fig. 2 of the paper: the landing task.

a) Sketch of two approaches from the same start inside the cone of initial
   states, side view: pi_L lands and pi_S drifts off and crashes, with the
   external force and torque on them at a few moments. Red marks what the
   lander does not control (external loads, failed units, the crash). Left,
   cards with the RCS units and the main engine of pi_L at the four numbered
   moments. The engine plume keeps its nominal length and its red tip is the
   thrust loss ell, drawn LOSS_X times longer.
b) Close-up of the touchdown with the last metres of the sketched path, the
   success limits and the values reached.

The paths, glyph poses and loads of a are drawn by hand, and so are the RCS
outages of the cards (SKETCH_FAILED: one unit lost, then two more, then one
more). The recorded adversary fails the four units of the last card within the
first second. The card moments, the thrust loss of the cards and the touchdown
come from the recorded episode.

Data: lane 177 of results/traces/L10_fresh00.5.npz and L10_fresh00.5.eval.json,
pi_L against the first fresh adversary of the round-8 audit at s_8.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, ConnectionPatch, FancyArrowPatch, Polygon, Rectangle
from matplotlib.transforms import ScaledTranslation

from style import (DATA, FAIL, FULL, GRID, GROUND, INK, LEAGUE, MUTED, PLUME,
                   WORK, badge, save, setup, side_lander, tint)

setup()
LANE = 177                       # spawns at 870 m and lands
TR = DATA / "traces"
# Cone of initial states and pad radius (m).
Z_MIN, Z_MAX, R_BASE, PAD = 50.0, 1000.0, 150.0, 15.0
HALF = np.degrees(np.arctan(R_BASE / Z_MAX))
SCENE = "#59616E"
# Cards: at 1 s, then at these altitudes (m), then the touchdown.
STAGES = (1.0, 600.0, 330.0)
# Failed RCS units per card, in simulator order:
# A+x A-x A+z A-z, B+y B-y B+z B-z, C+y C-y C+z C-z, D+x D-x D+z D-z.
# The last set, {A+x, A-x, A-z, C-z}, is the one the recorded adversary chose,
# so every subset is admissible.
SKETCH_FAILED = [(0,), (0, 1, 3), (0, 1, 3, 11), (0, 1, 3, 11)]
GLYPH = 0.27                     # glyph size (in)
FS = 8.65                        # lettering (8 pt on the page)
BADGE_R = 5.6                    # radius of the numbered badges (pt)
# Scale of the thrust loss on the plume: a 10 % loss fills 40 % of it.
LOSS_X = 4.0

# Sketch of a (m). One start near the top of the cone and an adversary pushing
# both landers to the left: pi_L recovers onto the pad and pi_S drifts off and
# crashes. The paths share their first metres and part at about 830 m. pi_L
# then ends in a straight approach 15 degrees off the vertical into the centre
# of its touchdown glyph (added below, once the height of the glyph is known),
# which the close-up b shows at scale.
START = (45.0, 945.0)
COMMON = [START, (49.0, 890.0), (45.0, 830.0)]
PATH_L = COMMON + [(34.0, 730.0), (12.0, 600.0), (-16.0, 460.0), (-30.0, 330.0),
                   (-33.0, 230.0)]
PATH_S = COMMON + [(22.0, 720.0), (-43.0, 600.0), (-90.0, 460.0), (-112.0, 330.0),
                   (-120.0, 200.0), (-117.0, 90.0), (-110.0, 0.0)]
# Glyphs in flight: altitude (m), tilt (deg), force (direction in deg, length in
# inches), torque (sign, centre and span of its arc in deg), the loads pointing
# away from the paths and from the other lander. Stages 1-3 of pi_L, then pi_S
# beside pi_L at stages 2 and 3.
FLIGHT_L = [(890.0, -6.0, (-165.0, 0.20), (1, 315.0, 100.0)),
            (600.0, 14.0, (8.0, 0.24), (1, 295.0, 80.0)),
            (330.0, 10.0, (-140.0, 0.26), (1, 300.0, 100.0))]
FLIGHT_S = [(600.0, -24.0, (-140.0, 0.24), (1, 135.0, 90.0)),
            (330.0, -48.0, (-160.0, 0.22), (1, 120.0, 90.0))]
CRASH_TILT = 115.0


def spline(pts, n=60):
    """Catmull-Rom curve through pts (the ends extended straight), n points per
    span."""
    P = np.asarray(pts, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [0.5 * (2 * p1 + (p2 - p0) * t
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                  + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)
           for p0, p1, p2, p3 in zip(P[:-3], P[1:-2], P[2:-1], P[3:])]
    return np.vstack(out + [P[-2][None]])


def x_at(path, z):
    """Horizontal position of a sketched path at altitude z."""
    return float(np.interp(z, path[::-1, 1], path[::-1, 0]))


def decode(name):
    """Lane LANE of a trace: time, position, attitude, RCS health, engine
    efficiency and the lane metrics."""
    o = np.load(TR / f"{name}.npz")["obs"][:, LANE]
    o = o[np.isfinite(o[:, 0])]
    r = o[:, 0:3] * 3000.0
    # The near-field x, y (/50 m) resolve the last metres.
    near = np.abs(o[:, 57:59]).max(1) < 0.999
    r[near, 0:2] = o[near, 57:59] * 50.0
    w, x, y, z = o[:, 9:13].T                          # body-to-pad quaternion
    R = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], 1)
    lm = json.loads((TR / f"{name}.eval.json").read_text())["lane_metrics"][LANE]
    return dict(t=np.arange(len(o)) * 0.1, r=r, R=R, alive=o[:, 40:56] > 0.5,
                eta=o[:, 19], lm=lm)


run = decode("L10_fresh00.5")
assert run["lm"]["success_rate"] == 1.0
# View plane of the close-up: vertical, through the pad and the landing point,
# with the lander left of the centre.
u = -run["r"][-1, :2] / np.linalg.norm(run["r"][-1, :2])


def tilt_view(i):
    a = run["R"][i][:, 2]
    return np.degrees(np.arctan2(a[:2] @ u, a[2]))


W, H = FULL, 3.65
fig = plt.figure(figsize=(W, H))
CARD_W, CARD_X = 91.0, 0.04      # actuator cards: width (pt) and left edge (in)
RX = 4.30                        # left edge of b (in)
HEAD_Y = H - 0.17                # baseline of the panel letters and headings (in)
# Scene axes (in). The keys go below its x label.
SX0, SX1, SY0, SY1 = 1.86, RX - 0.17, 0.83, H - 0.05
ax = fig.add_axes([SX0 / W, SY0 / H, (SX1 - SX0) / W, (SY1 - SY0) / H])
ax.grid(False)
XL0, XL1, ZL0, ZL1 = -208.0, 205.0, -30.0, 1068.0
ax.set_xlim(XL0, XL1)
ax.set_ylim(ZL0, ZL1)
ax.add_patch(Rectangle((XL0, ZL0), XL1 - XL0, -ZL0, fc=GROUND, ec="none", zorder=0.2))
ax.plot([XL0, XL1], [0, 0], color="#cfc7b8", lw=0.7, zorder=0.3)
ax.add_patch(Rectangle((-PAD, -12), 2 * PAD, 12, fc="#3b4250", ec="none", zorder=4))
ax.plot([-PAD, PAD], [0, 0], color="#f3d27a", lw=1.2, solid_capstyle="butt", zorder=4.1)
apex = R_BASE * Z_MIN / Z_MAX
cone = [(-apex, Z_MIN), (-R_BASE, Z_MAX), (R_BASE, Z_MAX), (apex, Z_MIN)]
img = ax.imshow(np.linspace(0, 1, 256)[:, None], extent=(-R_BASE, R_BASE, Z_MIN, Z_MAX),
                origin="lower", aspect="auto", zorder=0.5, interpolation="bicubic",
                cmap=LinearSegmentedColormap.from_list("cone", ["#f7f8f9", "#e6e9ed"]))
img.set_clip_path(Polygon(cone, closed=True, transform=ax.transData))
for s in (-1, 1):
    ax.plot([0, s * R_BASE], [0, Z_MAX], color=SCENE, lw=0.5, ls=(0, (2, 2)), zorder=2)
ax.add_patch(Polygon(cone, closed=True, fc="none", ec=SCENE, lw=0.8,
                     joinstyle="round", zorder=2.1))
ax.text(0, Z_MAX + 14, "initial states",
        fontsize=FS, color=SCENE, ha="center", va="bottom")
# Half-angle of the cone, measured from the vertical through the pad, on the
# side the paths leave free.
ax.plot([0, 0], [0, 250], color=SCENE, lw=0.5, ls=(0, (1, 1.5)), zorder=2)
th = np.radians(np.linspace(0, HALF, 30))
ax.plot(200 * np.sin(th), 200 * np.cos(th), color=SCENE, lw=0.7, zorder=2)
ax.text(200 * np.sin(np.radians(HALF)) + 6, 195, f"{HALF:.1f}°",
        fontsize=FS, color=SCENE, ha="left", va="center")
ax.set_xlabel("horizontal position, m")
ax.set_ylabel("altitude, m")
ax.set_xticks([-200, -100, 0, 100, 200])
ax.set_yticks([0, 250, 500, 750, 1000])
ax.spines["left"].set_bounds(0, 1000)
ax.spines["bottom"].set_bounds(-200, 200)
fig.canvas.draw()
inv = ax.transData.inverted()
DPI = fig.dpi


def at_in(x, y, dx_in, dy_in):
    """Data point displaced by (dx_in, dy_in) inches from data point (x, y)."""
    return inv.transform(ax.transData.transform((x, y)) + np.array([dx_in, dy_in]) * DPI)


def around(x, y):
    """Transform for inch offsets around data point (x, y)."""
    return fig.dpi_scale_trans + ScaledTranslation(x, y, ax.transData)


def torque_arc(x, y, sign, r=0.19, mid=225.0, span=100.0):
    th = np.radians(np.linspace(mid - sign * span / 2, mid + sign * span / 2, 40))
    T = around(x, y)
    ax.plot(r * np.cos(th[:-3]), r * np.sin(th[:-3]),
            color=FAIL, lw=0.8, transform=T, zorder=7, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch((r * np.cos(th[-4]), r * np.sin(th[-4])),
                                 (r * np.cos(th[-1]), r * np.sin(th[-1])),
                                 arrowstyle="-|>", mutation_scale=5.5, color=FAIL,
                                 lw=0.8, shrinkA=0, shrinkB=0, transform=T, zorder=7))


def force_arrow(x, y, ang, L, start=0.11):
    """External force on a glyph, drawn outward from its edge at ang degrees,
    L inches long."""
    d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    ax.add_patch(FancyArrowPatch(tuple(d * start), tuple(d * (start + L)),
                                 arrowstyle="-|>", mutation_scale=7, color=FAIL,
                                 lw=1.2, shrinkA=0, shrinkB=0, transform=around(x, y),
                                 zorder=7.5))


def controller(x_in, y_in, color, name, outcome, role):
    """Small neural-network glyph with the controller's name, its outcome and
    its training on one line, whose baseline is at inch position (x_in, y_in)
    of the figure."""
    cx = fig.add_axes([x_in / W, (y_in - 0.035) / H, 0.2 / W, 0.15 / H])
    cx.set_axis_off()
    cx.set_xlim(0, 1)
    cx.set_ylim(0, 1)
    layers = [np.linspace(0.2, 0.8, 3), np.linspace(0.1, 0.9, 4), np.linspace(0.3, 0.7, 2)]
    xs = [0.12, 0.5, 0.88]
    for k in range(2):
        for y0 in layers[k]:
            for y1 in layers[k + 1]:
                cx.plot([xs[k], xs[k + 1]], [y0, y1], color=tint(color, 0.55), lw=0.35)
    for xk, ys in zip(xs, layers):
        cx.scatter([xk] * len(ys), ys, s=3.5, color=color, edgecolor="white", lw=0.35, zorder=3)
    t = fig.text((x_in + 0.25) / W, y_in / H, name,
                 fontsize=FS, color=color, fontweight="bold", va="baseline")
    w_in = t.get_window_extent(fig.canvas.get_renderer()).width / DPI
    fig.text((x_in + 0.25 + w_in + 0.04) / W, y_in / H, f"{outcome}, {role}",
             fontsize=FS, color=color, va="baseline")


# Paths: one start, then the two approaches part. pi_L ends at the centre of
# its touchdown glyph, whose feet stand on the ground at the landing point of
# b: the feet are 1.9 glyph units of GLYPH / 4 inches below the centre.
Z4 = 1.9 * GLYPH / 4.0 * (ZL1 - ZL0) / (SY1 - SY0)
X4 = -run["lm"]["final_xy_dist"]
path_l = spline(PATH_L + [(X4 - np.tan(np.radians(15.0)) * dz, Z4 + dz)
                          for dz in (100.0, 50.0, 0.0)])
path_s = spline(PATH_S)
ax.plot(*path_s.T, color=tint(FAIL, 0.75), lw=1.0, ls=(0, (3, 1.6)), zorder=3)
ax.plot(*path_l.T, color=LEAGUE, lw=1.1, zorder=3)
ax.scatter(*START, s=14, fc="white", ec=INK, lw=0.8, zorder=8)
ax.annotate("same start", START, xytext=(-6, 0), textcoords="offset points",
            fontsize=FS, color=INK, ha="right", va="center")

# pi_S beside pi_L at stages 2 and 3 with its loads, then tumbling at the
# impact, marked with a cross.
for z, tilt, (fa, fl), (ts, tm, tspan) in FLIGHT_S:
    x = x_at(path_s, z)
    side_lander(ax, x, z, size_in=GLYPH * 0.85, tilt_deg=tilt,
                body=tint(FAIL, 0.16), edge=tint(FAIL, 0.65), z=6)
    force_arrow(x, z, fa, fl)
    torque_arc(x, z, ts, mid=tm, span=tspan)
xc = path_s[-1, 0]
side_lander(ax, *at_in(xc, 0.0, 0.03, 0.1), size_in=GLYPH * 0.85, tilt_deg=CRASH_TILT,
            body=tint(FAIL, 0.16), edge=tint(FAIL, 0.65), z=6)
ax.scatter([xc], [0], marker="X", s=30, color=FAIL, edgecolor="white", lw=0.5, zorder=9)

# pi_L: three glyphs in flight with their loads, the touchdown with its feet on
# the ground, and the badges.
idx = [int(round(STAGES[0] / 0.1))] + [int(np.argmax(run["r"][:, 2] < zs))
                                       for zs in STAGES[1:]]
idx += [len(run["t"]) - 1]
pos = []
for z, tilt, (fa, fl), (ts, tm, tspan) in FLIGHT_L:
    x = x_at(path_l, z)
    pos.append((x, z))
    side_lander(ax, x, z, size_in=GLYPH, tilt_deg=tilt, z=6)
    force_arrow(x, z, fa, fl)
    torque_arc(x, z, ts, mid=tm, span=tspan)
# Touchdown: the path ends at the centre of the glyph.
pos.append(tuple(path_l[-1]))
side_lander(ax, *pos[3], size_in=GLYPH, tilt_deg=tilt_view(idx[3]), z=6)
BADGE = [(0.23, 0.2), (0.23, 0.15), (0.25, 0.13), (0.21, 0.21)]
for k, (x, z) in enumerate(pos):
    badge(ax, *at_in(x, z, *BADGE[k]), str(k + 1), INK, r_pt=BADGE_R, fontsize=FS, z=10)
x4, z4 = pos[3]
ax.add_patch(Circle((0, 0), 0.25, transform=around(x4, z4),
                    fc="none", ec=INK, lw=0.8, zorder=9))

# Keys below the scene, two rows: the controllers on the left, the external
# loads on the right.
KEY_Y = (0.265, 0.085)           # baselines (in)
KX = SX0 - 0.47
controller(KX, KEY_Y[0], LEAGUE, r"$\pi_L$", "lands", "league (ours)")
controller(KX, KEY_Y[1], FAIL, r"$\pi_S$", "crashes", "stochastic")
KX1 = SX1 + 0.07                 # right edge of the keys, under the last tick label
t = fig.text(KX1 / W, KEY_Y[1] / H, "external torque",
             fontsize=FS, color=INK, ha="right", va="baseline")
# Left edge of the two load labels.
LX = KX1 - t.get_window_extent(fig.canvas.get_renderer()).width / DPI
fig.text(LX / W, KEY_Y[0] / H, "external force",
         fontsize=FS, color=INK, ha="left", va="baseline")
kx = fig.add_axes([(LX - 0.30) / W, 0.0, 0.24 / W, (KEY_Y[0] + 0.16) / H])
kx.set_axis_off()
kx.set_xlim(0, 0.24)
kx.set_ylim(0, KEY_Y[0] + 0.16)
kx.add_patch(FancyArrowPatch((0.0, KEY_Y[0] + 0.043), (0.22, KEY_Y[0] + 0.043),
                             arrowstyle="-|>", mutation_scale=7, color=FAIL, lw=1.2,
                             shrinkA=0, shrinkB=0))
th = np.radians(np.linspace(-40.0, 220.0, 40))
kc, kr = (0.12, KEY_Y[1] + 0.043), 0.07
kx.plot(kc[0] + kr * np.cos(th[:-3]), kc[1] + kr * np.sin(th[:-3]),
        color=FAIL, lw=0.8, solid_capstyle="butt")
kx.add_patch(FancyArrowPatch((kc[0] + kr * np.cos(th[-4]), kc[1] + kr * np.sin(th[-4])),
                             (kc[0] + kr * np.cos(th[-1]), kc[1] + kr * np.sin(th[-1])),
                             arrowstyle="-|>", mutation_scale=5.5, color=FAIL, lw=0.8,
                             shrinkA=0, shrinkB=0))


def card(y_in, num, i):
    """Actuator card: RCS health by corner (rows A-D, four units each) and
    main-engine effectiveness at step i."""
    w, hh = CARD_W, CARD_H                                    # points
    cx = fig.add_axes([CARD_X / W, y_in / H, w / 72 / W, hh / 72 / H])
    cx.set_axis_off()
    cx.set_xlim(0, w)
    cx.set_ylim(0, hh)
    cx.add_patch(Rectangle((0.4, 0.4), w - 0.8, hh - 0.8, fc="white", ec=GRID, lw=0.7))
    # Unit square and gap, one row per line of lettering.
    s, g = 7.2, 1.8
    gx, top = 25.0, hh - 6.5         # left and top of the RCS grid, top of the engine
    low = top - 4 * s - 3 * g        # bottom of the grid and tip of the plume
    lab = low / 2 + 0.4              # centre line of the two labels
    badge(cx, 8.6, top - s / 2 - 0.6, str(num), INK, r_pt=BADGE_R, fontsize=FS)
    for row in range(4):
        y = top - s - row * (s + g)
        cx.text(gx - 2.4, y + s / 2, "ABCD"[row],
                fontsize=FS, color=MUTED, ha="right", va="center_baseline")
        for col in range(4):
            k = 4 * row + col
            xx = gx + col * (s + g)
            alive = k not in SKETCH_FAILED[num - 1]
            cx.add_patch(Rectangle((xx, y), s, s, fc=WORK if alive else FAIL, ec="none"))
            if not alive:
                for a, b in ((1.6, s - 1.6), (s - 1.6, 1.6)):
                    cx.plot([xx + 1.6, xx + s - 1.6], [y + a, y + b],
                            color="white", lw=0.8)
    cx.text(gx + 2 * (s + g) - g / 2, lab, "RCS",
            fontsize=FS, color=MUTED, ha="center", va="center_baseline")
    # Engine: bell and plume at its nominal length, whose red tip is the thrust
    # loss (LOSS_X times longer), with a dimension on its left once the loss is
    # large enough to measure.
    ex, L = 75.5, top - 7.0 - low
    cx.add_patch(Polygon([(ex - 2.6, top), (ex + 2.6, top),
                          (ex + 5.0, top - 7.0), (ex - 5.0, top - 7.0)],
                         closed=True, fc="#3b4250", ec="none", zorder=3))
    b0, tip = top - 7.0, low
    f = min(LOSS_X * (1.0 - float(run["eta"][i])), 1.0)  # red fraction
    yr = tip + L * f                                     # start of the red tip
    cx.add_patch(Polygon([(ex - 4.4, b0), (ex + 4.4, b0),
                          (ex + 4.4 * f, yr), (ex - 4.4 * f, yr)],
                         closed=True, fc=PLUME, ec="#E8A65A", lw=0.4, zorder=2.5))
    if f > 0.01:
        cx.add_patch(Polygon([(ex - 4.4 * f, yr), (ex + 4.4 * f, yr), (ex, tip)],
                             closed=True, fc=tint(FAIL, 0.8), ec=FAIL, lw=0.4, zorder=2.5))
    if f > 0.15:
        xd = ex - 7.0
        for y_, x_ in ((yr, ex - 4.4 * f), (tip, ex)):
            cx.plot([xd - 1.3, x_ - 0.8], [y_, y_], color=FAIL, lw=0.4)
        cx.add_patch(FancyArrowPatch((xd, yr), (xd, tip), arrowstyle="<|-|>",
                                     mutation_scale=3.0, color=FAIL, lw=0.4,
                                     shrinkA=0, shrinkB=0))
        cx.text(xd - 1.7, (yr + tip) / 2, r"$\ell$",
                fontsize=FS, color=FAIL, ha="right", va="center")
    cx.text(ex, lab, "engine",
            fontsize=FS, color=MUTED, ha="center", va="center_baseline")


CGAP = 0.08                      # between cards (in)
# Four cards from under the heading to the bottom edge (pt).
CARD_H = (HEAD_Y - 0.09 - 0.04 - 3 * CGAP) / 4 * 72
for k, i in enumerate(idx):
    card(HEAD_Y - 0.09 - (k + 1) * CARD_H / 72 - k * CGAP, k + 1, i)
fig.text(0.008, HEAD_Y / H, "a)",
         fontsize=9, fontweight="bold", va="baseline", color=INK)
fig.text(0.2 / W, HEAD_Y / H, "actuator health",
         fontsize=FS, color=MUTED, va="baseline")

# b: touchdown close-up and success limits.
fig.text((RX - 0.02) / W, HEAD_Y / H, "b)",
         fontsize=9, fontweight="bold", va="baseline", color=INK)
iT = len(run["t"]) - 1
d_xy = run["lm"]["final_xy_dist"]
TY0, TH = 0.04, 1.44             # table of the limits: bottom edge and height (in)
BX0, BX1, BY0, BY1 = RX, W - 0.04, TY0 + TH + 0.07, HEAD_Y - 0.10
bx = fig.add_axes([BX0 / W, BY0 / H, (BX1 - BX0) / W, (BY1 - BY0) / H])
bx.set_aspect("equal")
bx.set_axis_off()
bx.set_anchor("S")
xl = -d_xy                       # lander left of the pad centre in the close-up
V0, V1 = xl - 5.6, 5.6
G0 = -3.0                        # bottom of the ground strip
bx.set_xlim(V0, V1)
bx.set_ylim(G0, G0 + (V1 - V0) * (BY1 - BY0) / (BX1 - BX0))
bx.add_patch(Rectangle((V0, G0), V1 - V0, -G0, fc=GROUND, ec="none", zorder=0.2))
bx.add_patch(Rectangle((V0, -0.5), V1 - V0, 0.5, fc="#3b4250", ec="none", zorder=1))
bx.plot([V0, V1], [0, 0], color="#f3d27a", lw=1.1, solid_capstyle="butt", zorder=1.1)
side_lander(bx, xl, 3.8, tilt_deg=tilt_view(iT), data_unit=2.0, z=5)
for fx in (xl - 4.2, xl + 4.2):
    bx.add_patch(Circle((fx, 0.05), 0.6, fc="none", ec=INK, lw=0.6, zorder=7))
# Offset from the pad centre: dimension under the pad, its value below the line
# and between the two ends.
bx.plot([0, 0], [-0.5, -1.55], color=MUTED, lw=0.6)
bx.plot([xl, xl], [-0.5, -1.55], color=MUTED, lw=0.6)
bx.add_patch(FancyArrowPatch((xl, -1.15), (0, -1.15), arrowstyle="<|-|>",
                             mutation_scale=4.5, color=MUTED, lw=0.6,
                             shrinkA=0, shrinkB=0, zorder=7))
bx.text(xl / 2, -2.2, f"{d_xy:.1f} m off center",
        fontsize=FS, ha="center", va="center_baseline", color=INK)
UP = bx.get_ylim()[1] - 0.6      # top of the vertical through the lander
bx.plot([xl, xl], [4.6, UP], color=MUTED, lw=0.6, ls=(0, (2, 2)))
bx.text(xl + 0.5, UP, "upright", fontsize=FS, color=MUTED, ha="left", va="top")
# The last metres of the sketched path of a, at scale, ending at the glyph's
# centre.
bx.plot(xl + path_l[:, 0] - path_l[-1, 0], 3.8 + path_l[:, 1] - path_l[-1, 1],
        color=LEAGUE, lw=1.1, zorder=4)
# Zoom arrow, from the ring around landing 4 to the close-up, through the white
# space above the ground.
a0 = np.radians(8.0)                                         # right of badge 4
fig.add_artist(ConnectionPatch(
    at_in(x4, z4, 0.27 * np.cos(a0), 0.27 * np.sin(a0)), (xl - 3.0, 5.2),
    coordsA="data", coordsB="data", axesA=ax, axesB=bx, arrowstyle="-|>",
    mutation_scale=7, color=INK, lw=0.8, connectionstyle="arc3,rad=0.1",
    zorder=20))

# Success limits: met at the first ground contact and then held for 0.5 s, with
# the values this landing reached at first contact and once settled. Distance
# and feet are checked once settled only. One row per quantity, so that the
# three columns fit the width of b at the lettering size.
lm = run["lm"]
rows = [("speed", "≤ 1.5 m/s", f"{lm['first_contact_speed']:.2f} m/s",
         f"{lm['final_speed']:.1f} m/s"),
        ("tilt", "≤ 20°", f"{lm['first_contact_tilt']:.1f}°", f"{lm['final_tilt_deg']:.1f}°"),
        ("body rate", "≤ 0.4 rad/s", f"{lm['first_contact_omega']:.2f} rad/s",
         f"{lm['final_omega']:.2f} rad/s"),
        ("distance", "≤ 15 m", "", f"{d_xy:.1f} m"),
        ("feet down", "≥ 3 of 4", "", "yes")]
TW = W - 0.04 - RX
tx = fig.add_axes([RX / W, TY0 / H, TW / W, TH / H])
tx.set_axis_off()
tx.set_xlim(0, TW)               # the box is measured in inches
tx.set_ylim(0, TH)
tx.add_patch(Rectangle((0.005, 0.005), TW - 0.01, TH - 0.01, fc="white", ec=GRID, lw=0.7))
PADX = 0.075
tx.text(PADX, TH - 0.14, "success: limits met at first contact,",
        fontsize=FS, fontweight="bold", color=INK, va="center_baseline")
tx.text(PADX, TH - 0.29, "then held for 0.5 s",
        fontsize=FS, fontweight="bold", color=INK, va="center_baseline")
YH, DY = TH - 0.505, 0.16        # header line and row pitch
REN = fig.canvas.get_renderer()


def width(strings):
    """Widest of the strings (in)."""
    ts = [tx.text(0, 0, s_, fontsize=FS) for s_ in strings if s_]
    w_ = max(t.get_window_extent(REN).width for t in ts) / DPI
    for t in ts:
        t.remove()
    return w_


# Columns centred, with equal gaps from the row labels to just inside the right
# edge of the box.
heads = ("limit", "first contact", "settled")
ws = [width([h] + [r[k + 1] for r in rows]) for k, h in enumerate(heads)]
lab_w = width([r[0] for r in rows])
gap = (TW - 2 * PADX - lab_w - sum(ws)) / len(ws)
xx = PADX + lab_w + gap
for k, (h, w_) in enumerate(zip(heads, ws)):
    tx.text(xx + w_ / 2, YH, h, fontsize=FS, color=MUTED, ha="center", va="center_baseline")
    for j, r in enumerate(rows):
        tx.text(xx + w_ / 2, YH - (j + 1) * DY, r[k + 1] or "-", fontsize=FS,
                color=INK if r[k + 1] else MUTED, ha="center", va="center_baseline")
    xx += w_ + gap
for j, r in enumerate(rows):
    tx.text(PADX, YH - (j + 1) * DY, r[0], fontsize=FS, color=MUTED, va="center_baseline")

save(fig, "fig_task")
print("cards (time s, altitude m, failed units):",
      [(round(float(run["t"][i]), 1), round(float(run["r"][i, 2])),
        int((~run["alive"][i]).sum())) for i in idx],
      f"landing {d_xy:.2f} m from the pad center")
