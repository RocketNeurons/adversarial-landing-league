"""Fig. 4 of the paper: the training pipeline.

Every step is one card, landers on top and disturbances below. Its tinted half
is the side that trains, with the settings tagged at its top right, while the
other half is fixed (padlock when it is a frozen policy).
Warm-up (left): four hyperparameter sweeps. Each sweep is a deck of cards, one
run per setting, and the step card is the best run (star), drawn out in front
of the others.
League (right): one round. (5) Eight new adversaries, two seeds of four
strategies (from scratch, warm-started from the strongest of A, low severity,
against every past champion), attack the frozen champion and join the
population A. (6) A challenger copied from the champion defends on the mixed
curriculum (A 50 %, random 25 %, nominal 25 %). (7) Both are evaluated on the
same nominal, random and adversary episodes. A decision node closes the round:
pi' > pi promotes the challenger and starts the next round, pi' <= pi retries
once, and two rounds without promotion stop the league with pi_L, the last
champion. Top right, a sketch of the landing success over A round by round,
the mean as a line and the worst case as the lower edge of its band: each
attack lowers them and each defense lifts them, until they plateau.

Reads nothing under results/: the run counts of the sweeps are those of
Table 6, the shares of the curriculum those of Sec. III.E, and the success
curves sketch the measured ones of Fig. 6.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from style import (ATTACK, FM, FS, FULL, INK, LEAGUE, MUTED, NOMINAL, ROBUST,
                   badge, save, setup, shade, side_lander, tint)

ADV = "#8B63CF"                  # adversary strokes and labels
FROZEN = "#7D8898"               # padlock
GOLD = "#F2C94C"                 # crown and star
STOP = "#A07A12"                 # the stop branch (dark gold, legible as text)
# Shades of the adversaries, from easy to hard for the champion.
HARD = ["#D2C2EE", "#B49BE0", "#9574CF", "#7550B5", "#553691"]
FT = 7.4                         # names (pt)
setup()
plt.rcParams["mathtext.cal"] = "cmsy10"  # the calligraphic A of the population
W, H = FULL, 2.96
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])          # in inches
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
ax.set_aspect("equal")
REN = fig.canvas.get_renderer()


def lander(x, yg, color, w=0.28, z=6, light=False):
    """Lander standing on yg, centred on x. Returns the height of its top."""
    u = w / 4.2
    side_lander(ax, x, yg + 1.9 * u, data_unit=u,
                body=tint(color, 0.42 if light else 0.9),
                edge=shade(color, 0.62), z=z)
    return yg + 2.8 * u


def token(x, y, r=0.055, color=ATTACK, z=6, ring=None, fc=None, mark="white", lw=1.0):
    """Adversary: a disc with a lightning bolt."""
    ax.add_patch(Circle((x, y), r, fc=fc or color, ec=ring or "white",
                        lw=0.5 if ring is None else lw, zorder=z))
    bolt = np.array([(0.15, 0.72), (-0.33, -0.05), (0.02, -0.05), (-0.17, -0.72),
                     (0.36, 0.12), (0.0, 0.12)])
    ax.add_patch(Polygon(bolt * r + (x, y), fc=mark, ec="none", zorder=z + 0.1))


def padlock(x, y, s=0.06, color=FROZEN, z=9):
    ax.add_patch(Arc((x, y + 0.2 * s), 0.72 * s, 1.1 * s, theta1=0, theta2=180,
                     color=color, lw=0.9, zorder=z))
    for dx in (-0.36 * s, 0.36 * s):
        ax.plot([x + dx] * 2, [y + 0.2 * s, y], color=color, lw=0.9, zorder=z,
                solid_capstyle="butt")
    ax.add_patch(FancyBboxPatch((x - 0.55 * s, y - 0.62 * s), 1.1 * s, 0.82 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.12 * s}",
                                fc=color, ec="none", zorder=z))
    ax.add_patch(Circle((x, y - 0.26 * s), 0.13 * s,
                        fc="white", ec="none", zorder=z + 0.1))


def crown(x, y, s=0.09, z=9):
    """The champion's crown, base centred at (x, y), width s."""
    pts = np.array([(-0.5, 0), (-0.5, 0.5), (-0.25, 0.22), (0, 0.62), (0.25, 0.22),
                    (0.5, 0.5), (0.5, 0)])
    ax.add_patch(Polygon(pts * s + (x, y), closed=True, fc=GOLD, ec=shade(GOLD, 0.55),
                         lw=0.5, zorder=z, joinstyle="miter"))


def star(x, y, r=0.04, z=9):
    a = np.pi / 2 + np.arange(10) * np.pi / 5
    rr = np.where(np.arange(10) % 2 == 0, r, 0.45 * r)
    ax.add_patch(Polygon(np.c_[x + rr * np.cos(a), y + rr * np.sin(a)], fc=GOLD,
                         ec=shade(GOLD, 0.55), lw=0.5, zorder=z, joinstyle="miter"))


def bell(x, y, color=ROBUST, w=0.28, h=0.13):
    """Random disturbances, centred on (x, y): a law drawn once per episode."""
    u = np.linspace(-1, 1, 80)
    f = np.exp(-0.5 * (u / 0.36) ** 2)
    y0 = y - h / 2
    ax.fill_between(x + u * w / 2, y0, y0 + h * f,
                    color=tint(color, 0.18), lw=0, zorder=4)
    ax.plot(x + u * w / 2, y0 + h * f, color=color, lw=1.0, zorder=4.2)
    ax.plot([x - w / 2, x + w / 2], [y0, y0], color=MUTED, lw=0.5, zorder=4.1)
    u0 = 0.3                          # one draw, off the mean: not zero
    ax.plot([x + u0 * w / 2] * 2, [y0, y0 + h * np.exp(-0.5 * (u0 / 0.36) ** 2)],
            color=color, lw=0.6, ls=(0, (1.5, 1.2)), zorder=4.1)


def flat(x, y, color=NOMINAL, w=0.28):
    """No disturbance."""
    ax.plot([x - w / 2, x + w / 2], [y, y], color=color, lw=1.1, zorder=4)
    ax.add_patch(Circle((x, y), 0.022, fc=color, ec="white", lw=0.5, zorder=4.2))


def pool(x, y, r=0.034):
    """The population: alpha_0 (ringed) among the adversaries of every round,
    darker = harder for the champion."""
    shades = [[None, 3, 1], [4, 0, 2], [1, 3, 0]]
    for i in range(3):
        for j in range(3):
            px, py = x + (j - 1) * 2.35 * r, y + (1 - i) * 2.35 * r
            if shades[i][j] is None:
                token(px, py, r=r, fc=ATTACK, ring=INK)
            else:
                token(px, py, r=r, fc=HARD[shades[i][j]])


def deck(x, n, color, trains, ins=0.04, up=0.05):
    """A sweep: a deck of step cards, one per run, the best one (star) drawn
    out in front."""
    w = CW - G
    for k in (3, 2, 1):
        ax.add_patch(FancyBboxPatch((x - w / 2 + ins * k, CB + up * k),
                                    w - 2 * ins * k, CT - CB,
                                    boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=tint(color, 0.1) if trains == "top" else "white",
                                    ec=tint(color, 0.55 - 0.07 * k), lw=0.6,
                                    zorder=0.65 - 0.01 * k))
    w0, w1 = text_width(n, FT, fontweight="bold"), text_width("runs")
    x0, yb = x - (w0 + 0.035 + w1) / 2, CT + 3 * up + 0.05
    say(x0, yb, n, INK, FT, ha="left", va="baseline", fontweight="bold")
    say(x0 + w0 + 0.035, yb, "runs", MUTED, FS, ha="left", va="baseline")
    star(x + w / 2 - 0.01, CT - 0.01)


def diamond(x, y, s=0.055, color=INK):
    ax.add_patch(Polygon([(x, y + s), (x + s, y), (x, y - s), (x - s, y)],
                         fc=color, ec="white", lw=0.6, zorder=8))


def arrow(p, q, color=MUTED, lw=0.9, ms=5.5, z=3, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms,
                                 color=color, lw=lw, linestyle=ls, zorder=z,
                                 shrinkA=0, shrinkB=0))


def path(pts, color, lw=0.9, ms=5.5, z=3):
    """Polyline whose last segment ends in an arrowhead."""
    pts = np.asarray(pts, float)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, zorder=z,
            solid_joinstyle="miter", solid_capstyle="butt")
    arrow(tuple(pts[-2] + 0.6 * (pts[-1] - pts[-2])), tuple(pts[-1]),
          color=color, lw=lw, ms=ms, z=z)


def say(x, y, s, color=MUTED, size=FS, ha="center", va="center", linespacing=1.1, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va,
                   linespacing=linespacing, **kw)


def width(t):
    return t.get_window_extent(REN).width / fig.dpi


def box(x0, x1, y0, y1, color, fc=None, lw=0.7, r=0.05, z=0.5, ls="-", ec=None):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc or tint(color, 0.07), ec=ec or tint(color, 0.5),
                                lw=lw, zorder=z, ls=ls))


def card(x, w, color, trains=None):
    """One step, landers on top and disturbances below. The half that trains is
    tinted with its colour."""
    x0, style = x - w / 2, "round,pad=0,rounding_size=0.06"
    base = ax.add_patch(FancyBboxPatch((x0, CB), w, CT - CB, boxstyle=style,
                                       fc="white", ec="none", zorder=0.7))
    if trains:
        lo, hi = (YSEP, CT) if trains == "top" else (CB, YSEP)
        half = ax.add_patch(Rectangle((x0, lo), w, hi - lo, fc=tint(color, 0.1),
                                      ec="none", zorder=0.75))
        half.set_clip_path(base)
    else:
        ax.plot([x0 + 0.06, x0 + w - 0.06], [YSEP] * 2,
                color=tint(INK, 0.18), lw=0.5, zorder=0.78, ls=(0, (3, 2)))
    ax.add_patch(FancyBboxPatch((x0, CB), w, CT - CB, boxstyle=style, fc="none",
                                ec=tint(color, 0.55), lw=0.8, zorder=0.8))


def name(x, y, main, sub=None, size=FT, sym=None):
    """Name under a glyph (top at y), symbols larger than words, and an
    optional muted line below it. A subscripted symbol at the end of that line
    (sym) is set at the math size, so that its subscript stays legible."""
    say(x, y, main, INK, size, va="top")
    if not sub:
        return
    t = say(x, y - 0.215, sub, MUTED, FS, va="baseline", ha="left")
    w0 = width(t)
    if sym is None:
        t.set_x(x - w0 / 2)
        return
    m = say(x, y - 0.215, sym, MUTED, FM, va="baseline", ha="left")
    w1 = width(m)
    t.set_x(x - (w0 + 0.025 + w1) / 2)
    m.set_x(x - (w0 + 0.025 + w1) / 2 + w0 + 0.025)


def text_width(s, size=FS, **kw):
    t = say(0, 0, s, INK, size, ha="left", **kw)
    w = width(t)
    t.remove()
    return w


def chip_width(s):
    return 0.16 + text_width(s, FT, fontweight="bold")


def chip(x, y, n, s, color):
    """Step badge and name, centred on x."""
    w = chip_width(s)
    say(x - w / 2 + 0.16, y, s, INK, FT, ha="left", fontweight="bold")
    badge(ax, x - w / 2 + 0.065, y, n, color, r_pt=4.7, fontsize=6.5)
    return x - w / 2, x + w / 2


def tag(x, y, s, color):
    """Settings a policy trains with, at its top right."""
    say(x, y, s, shade(color, 0.85), FM, ha="left")


def mix(xc, yc, w=0.76, h=0.44, g=0.035):
    """The mixed curriculum as a treemap: the population A fills half, random
    and nominal a quarter each."""
    x0, y0 = xc - w / 2, yc - h / 2
    subs = [((x0, xc - g / 2), (y0, y0 + h), ADV),
            ((xc + g / 2, x0 + w), (y0 + h / 2 + g / 2, y0 + h), ROBUST),
            ((xc + g / 2, x0 + w), (y0, y0 + h / 2 - g / 2), NOMINAL)]
    for (a, b), (c, d), col in subs:
        ax.add_patch(FancyBboxPatch((a, c), b - a, d - c,
                                    boxstyle="round,pad=0,rounding_size=0.035",
                                    fc=tint(col, 0.1), ec=tint(col, 0.6), lw=0.7,
                                    zorder=1))
    (a, b), (c, d), _ = subs[0]
    say((a + b) / 2, d - 0.035, r"$\mathcal{A}$  50%", shade(ADV, 0.8), FS,
        va="top", fontweight="bold")
    # Room on the left of the pool for the arrow that adds the new adversaries.
    pool((a + b) / 2 + 0.025, (c + d) / 2 - 0.05, r=0.031)
    for k, ((a, b), (c, d), col) in enumerate(subs[1:]):
        if k == 0:
            bell(a + 0.068, (c + d) / 2, color=col, w=0.09, h=0.07)
        else:
            flat(a + 0.068, (c + d) / 2, color=col, w=0.09)
        say(b - 0.025, (c + d) / 2, "25%", shade(col, 0.8), FS,
            ha="right", fontweight="bold")
    return x0


def panel(xc, yc, w=0.76, h=0.44, g=0.035):
    """What both landers are scored on, in full: every adversary of the
    population, random and nominal."""
    x0, y0 = xc - w / 2, yc - h / 2
    hh = (h - 2 * g) / 3
    for k, (col, s) in enumerate(((ADV, r"all of $\mathcal{A}$"),
                                  (ROBUST, "random"), (NOMINAL, "nominal"))):
        c = y0 + h - k * (hh + g) - hh
        ax.add_patch(FancyBboxPatch((x0, c), w, hh,
                                    boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=tint(col, 0.1), ec=tint(col, 0.6), lw=0.7,
                                    zorder=1))
        yc_ = c + hh / 2
        if k == 0:
            for j in range(3):
                token(x0 + 0.07 + 0.065 * j, yc_, r=0.028, fc=HARD[4 - j])
        elif k == 1:
            bell(x0 + 0.135, yc_, color=col, w=0.16, h=0.075)
        else:
            flat(x0 + 0.135, yc_, color=col, w=0.16)
        say(x0 + 0.265, yc_, s, shade(col, 0.8), FS, ha="left", fontweight="bold")


# Grid (in). Margin, gap between the panels and gap between the cards.
M, GUT, G = 0.04, 0.10, 0.07
C0, CW = M + 0.22, 0.78
XW = [C0 + CW * (k + 0.5) for k in range(4)]      # warm-up columns
WX = (M, C0 + 4 * CW + 0.05)                      # warm-up panel
LX = (WX[1] + GUT, W - M)                         # league panel
LW = 0.86                                         # league cards
x5 = LX[0] + 0.05 + LW / 2
x6, x7 = x5 + LW + G, x5 + 2 * (LW + G)           # attack, defend, compare
xe = (x7 + LW / 2 + LX[1]) / 2                    # exit
PY = (0.32, H - M)                                # both panels
KY = (M, 0.25)                                    # key strip
# Step chips, under a header for the titles and the sketch.
Y_CHIP = PY[1] - 0.54
Y_TITLE = (Y_CHIP + 0.065 + PY[1]) / 2
CT, CB = Y_CHIP - 0.43, PY[0] + 0.08              # step cards
YG = CT - 0.32                                    # ground line of every lander
YLN = YG - 0.045                                  # lander names
YD = YLN - 0.62                                   # centre of the disturbances
YDN = YD - 0.27                                   # disturbance names
YSEP = (YLN - 0.27 + YD + 0.22) / 2               # between the rows

box(*WX, *PY, INK, fc=tint(INK, 0.025), lw=0.8, r=0.08, ec=tint(INK, 0.35))
box(*LX, *PY, LEAGUE, fc=tint(LEAGUE, 0.035), lw=0.8, r=0.08, ec=tint(LEAGUE, 0.45))
say(WX[0] + 0.12, Y_TITLE, "Warm-up: four hyperparameter sweeps", INK, FM,
    ha="left", fontweight="bold")
say(LX[0] + 0.12, Y_TITLE, "League: one round", LEAGUE, FM,
    ha="left", fontweight="bold")
for y, s in ((YG + 0.02, "Landing policy"), (YD, "Disturbance")):
    say(WX[0] + 0.11, y, s, MUTED, FS, rotation=90, fontweight="bold")

for x, c, t in zip(XW, (NOMINAL, ROBUST, ADV, LEAGUE),
                   ("top", "top", "bottom", "top")):
    card(x, CW - G, c, t)
card(x5, LW, ADV, "bottom")
card(x6, LW, LEAGUE, "top")
card(x7, LW, INK)

CHIPS = [("1", "Nominal", NOMINAL), ("2", "Stochastic", ROBUST),
         ("3", "Adversary", ADV), ("4", "Fine-tune", LEAGUE),
         ("5", "Attack", ADV), ("6", "Defend", LEAGUE), ("7", "Compare", INK)]
# Warm-up chips: the outer ones centred on their cards, the inner ones spaced
# with equal gaps between them.
ws = [chip_width(s) for _, s, _ in CHIPS[:4]]
gap = (XW[3] - ws[3] / 2 - XW[0] - ws[0] / 2 - ws[1] - ws[2]) / 3
XCH = [XW[0], XW[0] + ws[0] / 2 + gap + ws[1] / 2]
XCH += [XCH[1] + ws[1] / 2 + gap + ws[2] / 2, XW[3]]
spans = [chip(x, Y_CHIP, n, s, c)
         for (n, s, c), x in zip(CHIPS, XCH + [x5, x6, x7])]
for (a0, a1), (b0, b1) in zip(spans[:-1], spans[1:]):
    arrow((a1 + 0.025, Y_CHIP), (b0 - 0.025, Y_CHIP), MUTED, lw=0.7, ms=4.5)

# Warm-up.
for x, n, c, t in zip(XW, ("400", "100", "48", "24"), (NOMINAL, ROBUST, ADV, LEAGUE),
                      ("top", "top", "bottom", "top")):
    deck(x, n, c, t)

lander(XW[0], YG, NOMINAL)
tag(XW[0] + 0.13, YG + 0.2, r"$\theta_0$*", NOMINAL)
name(XW[0], YLN, r"$\pi_0$", "from scratch", FM)
lander(XW[1], YG, ROBUST)
tag(XW[1] + 0.13, YG + 0.2, r"$\theta_S$*", ROBUST)
name(XW[1], YLN, r"$\pi_S$", "from", FM, sym=r"$\pi_0$")
lander(XW[2], YG, ROBUST)
padlock(XW[2] + 0.2, YG + 0.15)
name(XW[2], YLN, r"$\pi_S$", "frozen", FM)
lander(XW[3], YG, ROBUST, light=True)
tag(XW[3] + 0.13, YG + 0.2, r"$\theta_L$*", LEAGUE)
name(XW[3], YLN, r"$\pi_S$", "fine-tuned copy", FM)

flat(XW[0], YD, w=0.3)
name(XW[0], YDN, "nominal", "$s_0$")
bell(XW[1], YD, w=0.3, h=0.16)
name(XW[1], YDN, "random", r"$s \leq s_8$")
token(XW[2], YD, r=0.085)
tag(XW[2] + 0.11, YD + 0.11, r"$\theta_\alpha$*", ADV)
name(XW[2], YDN, r"$\alpha_0$", "from scratch", FM)
token(XW[3], YD, r=0.085)
padlock(XW[3] + 0.16, YD + 0.08)
name(XW[3], YDN, r"$\alpha_0$", "frozen", FM)

# League.
YA = YG + 0.035                                   # arrows of the lander row
# Arrows of the policies handed from one step to the next.
FLOW = dict(lw=0.8, ms=5)
# 5 attack: eight new adversaries train against the frozen champion, two seeds
# (rows) of four strategies (columns): from scratch, warm-started from the
# strongest of A (its dark shade), low severity (small) and every past
# champion (outlined).
top5 = lander(x5, YG, LEAGUE)
crown(x5, top5 + 0.005)
padlock(x5 + 0.2, YG + 0.15)
name(x5, YLN, r"champion $\pi$", "round 1:", sym=r"$\pi_S$")
# Centre of the new adversaries and of the pool.
YJ = YD - 0.05
STRATEGIES = (dict(), dict(fc=HARD[4]), dict(r=0.034),
              dict(fc="white", ring=ATTACK, mark=ATTACK, lw=0.9))
for j, kw in enumerate(STRATEGIES):
    for i in range(2):
        token(x5 - 0.165 + 0.11 * j, YJ + 0.055 - 0.11 * i, **{"r": 0.047, **kw})
tag(x5 + 0.17, YJ + 0.17, r"$\theta_\alpha$*", ADV)
name(x5, YDN, "new adversaries", r"4 strategies $\times$ 2")

# 6 defend: the challenger, a copy of the champion, trains on the mixed
# curriculum.
lander(x6, YG, LEAGUE, light=True)
tag(x6 + 0.13, YG + 0.2, r"$\theta_L$*", LEAGUE)
name(x6, YLN, r"challenger $\pi\prime$", "fine-tuned copy")
arrow((x5 + 0.27, YA), (x6 - 0.19, YA), tint(LEAGUE, 0.5), **FLOW)
xm0 = mix(x6, YD)
# Into the pool, clear of the card.
arrow((x5 + 0.235, YJ), (xm0 + 0.085, YJ), tint(ADV, 0.85), lw=1.1, ms=6)
say(x5 + 0.32, YJ - 0.03, "add", shade(ADV, 0.85), FS, va="top")
name(x6, YDN, "mixed curriculum", r"favors harder $\alpha$")

# 7 compare: the challenger against the champion on the same episodes.
XC, XP = x7 - 0.2, x7 + 0.2
lander(XC, YG, LEAGUE, light=True, w=0.25)
topp = lander(XP, YG, LEAGUE, w=0.25)
crown(XP, topp + 0.005, s=0.08)
say(x7, YG + 0.07, "vs", MUTED, FT, fontstyle="italic")
name(XC, YLN, r"$\pi\prime$", size=FM)
name(XP, YLN, r"$\pi$", size=FM)
arrow((x6 + 0.19, YA), (XC - 0.16, YA), tint(LEAGUE, 0.5), **FLOW)
panel(x7, YD)
name(x7, YDN, "evaluation", "same episodes")

# Exit: the last champion.
tope = lander(xe, YG, LEAGUE)
crown(xe, tope + 0.005)
name(xe, YLN, r"$\pi_L$", "last champion", FM)

# Decision: three outcomes leave one node, above the cards.
DS = 0.055                                        # half diagonal of the node
YN, YO = CT + 0.12, Y_CHIP - 0.15
YT = YN + 0.025                                   # baseline of the outcomes
diamond(x7, YN)
ax.plot([x7, x7], [CT, YN - DS], color=tint(INK, 0.6), lw=0.8, zorder=3)
path([(x7, YN + DS), (x7, YO), (x5, YO), (x5, CT)], tint(LEAGUE, 0.65), lw=1.1, ms=6)
say((x5 + x6) / 2, YT, r"$\pi\prime > \pi$: promote", LEAGUE, FS,
    va="bottom", fontweight="bold")
path([(x7 - DS, YN), (x6, YN), (x6, CT)], tint(MUTED, 0.6), lw=0.8)
say((x6 + x7) / 2, YT, r"$\pi\prime \leq \pi$: retry once", MUTED, FS, va="bottom")
path([(x7 + DS, YN), (xe, YN), (xe, YG + 0.27)], tint(STOP, 0.7), lw=1.0)
say((x7 + LX[1]) / 2, YT, r"$\approx$ for 2 rounds: stop", STOP, FS,
    va="bottom", fontweight="bold")

# The league round by round, a sketch: landing success over A, the mean as a
# line and the worst case as the lower edge of its band. Each attack lowers
# them and each defense lifts them, until they plateau. Mean success for the
# champions of rounds 1-6 (after) and once the new adversaries of their round
# arrive (before), and the worst case likewise.
m_after = np.array([68, 81, 88, 91.5, 93.5, 94.5])
m_before = np.r_[40, m_after[:-1] - [22, 14, 9, 6, 4]]
w_after = np.array([45, 62, 72, 78, 81.5, 83])
w_before = np.r_[12, w_after[:-1] - [24, 17, 12, 8, 5]]
SX, SY = (LX[1] - 1.5, LX[1] - 0.1), (Y_CHIP + 0.11, PY[1] - 0.08)


def sk(k, v):
    """Round boundary k (0 to 8) and success v (%) of the sketch, in inches."""
    return SX[0] + (SX[1] - SX[0]) * (k + 0.3) / 8.6, SY[0] + (SY[1] - SY[0]) * v / 100


ax.plot([SX[0], SX[0], SX[1]], [SY[1], SY[0], SY[0]],
        color=tint(INK, 0.45), lw=0.5, zorder=2, solid_joinstyle="miter")
q0, q1 = sk(6, 0), sk(8.3, 100)
ax.add_patch(Rectangle(q0, q1[0] - q0[0], q1[1] - q0[1],
                       fc=tint(STOP, 0.12), ec="none", zorder=1))
# Drops and rises of rounds 1-6, then the plateau.
ks = np.r_[np.repeat(np.arange(7), 2)[1:-1], 8]
mean = np.array([sk(k, v) for k, v in
                 zip(ks, np.r_[np.c_[m_before, m_after].ravel(), m_after[-1]])])
worst = np.array([sk(k, v) for k, v in
                  zip(ks, np.r_[np.c_[w_before, w_after].ravel(), w_after[-1]])])
ax.add_patch(Polygon(np.r_[mean, worst[::-1]], closed=True,
                     fc=tint(LEAGUE, 0.16), ec="none", zorder=2.5))
ax.plot(*worst.T, color=tint(LEAGUE, 0.4), lw=0.45, zorder=2.6)
# The mean: attacks in purple, champions in blue.
for k in range(6):
    if k:
        ax.plot(*zip(sk(k, m_after[k - 1]), sk(k, m_before[k])),
                color=ADV, lw=1.0, zorder=3, solid_capstyle="butt")
    ax.plot(*zip(sk(k, m_before[k]), sk(k + 1, m_after[k])),
            color=LEAGUE, lw=1.0, zorder=3)
    ax.scatter(*sk(k, m_before[k]), s=7, color="white", edgecolor=ADV, lw=0.7, zorder=4)
    ax.scatter(*sk(k + 1, m_after[k]), s=9, color=LEAGUE, edgecolor="white", lw=0.5,
               zorder=5)
ax.plot(*zip(sk(6, m_after[-1]), sk(8, m_after[-1])),
        color=STOP, lw=0.9, ls=(0, (1.5, 1.2)), zorder=3)
ax.scatter(*zip(sk(7, m_after[-1]), sk(8, m_after[-1])),
           s=7, color="white", edgecolor=STOP, lw=0.7, marker="s", zorder=5)
say(*sk(7.15, 30), "plateau", STOP, FS)
say(SX[0] - 0.07, sum(SY) / 2, "landing\nsuccess", MUTED, FS, ha="right")
say(*sk(3.5, 17), "round", MUTED, FS)

# Key, glyphs and labels spread with equal gaps across the strip.
box(M, W - M, *KY, INK, fc="white", lw=0.6, r=0.05, ec=tint(INK, 0.3))
YK = sum(KY) / 2
items = [(lambda x: lander(x, YK - 0.065, LEAGUE, w=0.2), "landing policy"),
         (lambda x: token(x, YK, r=0.045), "adversary policy"),
         (lambda x: box(x - 0.07, x + 0.07, YK - 0.055, YK + 0.055, INK,
                        fc=tint(INK, 0.1), lw=0.6, r=0.02, z=5, ec=tint(INK, 0.45)),
          "trains"),
         (lambda x: padlock(x, YK + 0.01), "frozen"),
         (lambda x: crown(x, YK - 0.03, s=0.09), "champion"),
         (lambda x: star(x, YK, r=0.045), r"best run of a sweep, its settings $\theta$*"),
         (lambda x: diamond(x, YK, s=0.045), "decision"),
         (lambda x: token(x, YK, r=0.045, ring=INK), r"first in $\mathcal{A}$:")]
# From the centre of each glyph to the end of its label.
ends = [0.12 + text_width(lab) for _, lab in items]
ends[-1] += 0.03 + text_width(r"$\alpha_0$", FM)
kx, kx1 = M + 0.15, W - M - 0.08
step = (kx1 - kx - sum(ends)) / (len(items) - 1)
for (draw, lab), e in zip(items, ends):
    draw(kx)
    t = say(kx + 0.12, YK, lab, INK, FS, ha="left")
    kx += e + step
# The last label goes on with alpha_0 at the math size, on the same baseline.
t.set_va("baseline")
t.set_y(YK - 0.03)
say(t.get_position()[0] + width(t) + 0.03, YK - 0.03, r"$\alpha_0$", INK, FM,
    ha="left", va="baseline")
save(fig, "fig_pipeline_lanes")
