"""Fig. 4 of the paper: the training pipeline.

The step numbers run along one row joined by arrows, each name under its number,
and all lettering is 8.65 pt (8 pt on the page). Every step is one card, landers
on top and disturbances below. Its tinted half is the side that trains, with the
settings tagged at its top right, while the other half is fixed (padlock when it
is a frozen policy).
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
Table 4, the shares of the curriculum those of Sec. III.E, and the success
curves sketch the measured ones of Fig. 6.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from style import (ATTACK, FULL, INK, LEAGUE, MIN_PT, MUTED, NOMINAL, ROBUST,
                   badge, save, setup, shade, side_lander, tint)

ADV = "#8B63CF"                  # adversary strokes and labels
FROZEN = "#7D8898"               # padlock
GOLD = "#F2C94C"                 # crown and star
STOP = "#A07A12"                 # the stop branch (dark gold, legible as text)
# Shades of the adversaries, from easy to hard for the champion.
HARD = ["#D2C2EE", "#B49BE0", "#9574CF", "#7550B5", "#553691"]
# Labels, names and symbols (pt), all at the smallest lettering of the paper.
FS = FT = FM = MIN_PT
setup()
plt.rcParams["mathtext.cal"] = "cmsy10"  # the calligraphic A of the population
W, H = FULL, 3.57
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
    shades = [[None, 3, 1, 4], [0, 2, 3, 1]]
    for i in range(2):
        for j in range(4):
            px, py = x + (j - 1.5) * 2.35 * r, y + (0.5 - i) * 2.35 * r
            if shades[i][j] is None:
                token(px, py, r=r, fc=ATTACK, ring=INK)
            else:
                token(px, py, r=r, fc=HARD[shades[i][j]])


def deck(x, n, color, trains, ins=0.04, up=0.05):
    """A sweep: a deck of step cards, one per run, the best one (star) drawn
    out in front."""
    w = CW - GW
    for k in (3, 2, 1):
        ax.add_patch(FancyBboxPatch((x - w / 2 + ins * k, CB + up * k),
                                    w - 2 * ins * k, CT - CB,
                                    boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=tint(color, 0.1) if trains == "top" else "white",
                                    ec=tint(color, 0.55 - 0.07 * k), lw=0.6,
                                    zorder=0.65 - 0.01 * k))
    w0, w1 = text_width(n, FT, fontweight="bold"), text_width("runs")
    x0, yb = x - (w0 + 0.035 + w1) / 2, (CT + 3 * up + Y_NAME - 0.06) / 2 - 0.04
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
    """Name under a glyph (top at y) and an optional muted line below it, which
    may end in a symbol (sym). The name is set on a baseline, so that words and
    symbols line up across the cards."""
    say(x, y - 0.105, main, INK, size, va="baseline")
    if not sub:
        return
    t = say(x, y - SUB, sub, MUTED, FS, va="baseline", ha="left")
    w0 = width(t)
    if sym is None:
        t.set_x(x - w0 / 2)
        return
    m = say(x, y - SUB, sym, MUTED, FM, va="baseline", ha="left")
    w1 = width(m)
    t.set_x(x - (w0 + 0.025 + w1) / 2)
    m.set_x(x - (w0 + 0.025 + w1) / 2 + w0 + 0.025)


def text_width(s, size=FS, **kw):
    t = say(0, 0, s, INK, size, ha="left", **kw)
    w = width(t)
    t.remove()
    return w


RB = 5.6 / 72                    # radius of a step badge (in)


def chip(x, n, s, color):
    """Step badge with its name below, both centred on x."""
    badge(ax, x, Y_BADGE, n, color, r_pt=5.6, fontsize=FS)
    say(x, Y_NAME, s, INK, FT, va="center_baseline", fontweight="bold")


def tag(x, y, s, color):
    """Settings a policy trains with, at its top right."""
    say(x, y, s, shade(color, 0.85), FM, ha="left")


def mix(xc, yc, w=0.76, h=0.44, g=0.03):
    """The mixed curriculum as a treemap: the population A fills the lower half,
    random and nominal a quarter each above it. Returns the left edge and the
    centre height of the population."""
    x0, y0 = xc - w / 2, yc - h / 2
    subs = [((x0, x0 + w), (y0, yc - g / 2), ADV),
            ((x0, xc - g / 2), (yc + g / 2, y0 + h), ROBUST),
            ((xc + g / 2, x0 + w), (yc + g / 2, y0 + h), NOMINAL)]
    for (a, b), (c, d), col in subs:
        ax.add_patch(FancyBboxPatch((a, c), b - a, d - c,
                                    boxstyle="round,pad=0,rounding_size=0.035",
                                    fc=tint(col, 0.1), ec=tint(col, 0.6), lw=0.7,
                                    zorder=1))
    (a, b), (c, d), _ = subs[0]
    # Room on the left of the pool for the arrow that adds the new adversaries.
    pool(a + 0.235, (c + d) / 2, r=0.031)
    say(b - 0.04, (c + d) / 2, r"$\mathcal{A}$ 50%", shade(ADV, 0.8), FS,
        ha="right", va="center_baseline", fontweight="bold")
    for k, ((a, b), (c, d), col) in enumerate(subs[1:]):
        if k == 0:
            bell(a + 0.078, (c + d) / 2, color=col, w=0.09, h=0.085)
        else:
            flat(a + 0.078, (c + d) / 2, color=col, w=0.09)
        say(b - 0.03, (c + d) / 2, "25%", shade(col, 0.8), FS,
            ha="right", va="center_baseline", fontweight="bold")
    return x0, (subs[0][1][0] + subs[0][1][1]) / 2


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
                token(x0 + 0.065 + 0.07 * j, yc_, r=0.03, fc=HARD[4 - j])
        elif k == 1:
            bell(x0 + 0.135, yc_, color=col, w=0.16, h=0.075)
        else:
            flat(x0 + 0.135, yc_, color=col, w=0.16)
        say(x0 + 0.275, yc_, s, shade(col, 0.8), FS, ha="left", va="center_baseline",
            fontweight="bold")


# Grid (in). Margin and gap between the panels.
M, GUT = 0.03, 0.07
GW, G = 0.04, 0.04                                # gap between cards: warm-up, league
C0, CW = M + 0.195, 0.77
XW = [C0 + CW * (k + 0.5) for k in range(4)]      # warm-up columns
WX = (M, C0 + 4 * CW - GW + 0.05)                 # warm-up panel
LX = (WX[1] + GUT, W - M)                         # league panel
LW, LW7 = 0.975, 0.89                             # league cards: attack and defend, compare
x5 = LX[0] + 0.05 + LW / 2
x6 = x5 + LW + G                                  # attack, defend, compare
x7 = x6 + LW / 2 + G + LW7 / 2
xe = (x7 + LW7 / 2 + LX[1]) / 2                   # exit
KY = (M, M + 0.40)                                # key strip, two rows
PY = (KY[1] + 0.06, H - M)                        # both panels
Y_TITLE = PY[1] - 0.24
Y_BADGE = PY[1] - 0.58                            # step numbers, joined by arrows
Y_NAME = Y_BADGE - 0.18                           # step names
CT = Y_NAME - 0.53                                # top of the step cards
YG = CT - 0.32                                    # ground line of every lander
YLN = YG - 0.045                                  # lander names
SUB = 0.255                                       # top of a name to the baseline of the line below
YSEP = YLN - SUB - 0.085                          # between the rows
DH = 0.50                                         # height of the disturbance glyphs
YD = YSEP - 0.07 - DH / 2                         # centre of the disturbances
YDN = YD - DH / 2 - 0.07                          # disturbance names
CB = PY[0] + 0.07                                 # bottom of the step cards

box(*WX, *PY, INK, fc=tint(INK, 0.025), lw=0.8, r=0.08, ec=tint(INK, 0.35))
box(*LX, *PY, LEAGUE, fc=tint(LEAGUE, 0.035), lw=0.8, r=0.08, ec=tint(LEAGUE, 0.45))
say(WX[0] + 0.12, Y_TITLE, "Warm-up: four hyperparameter sweeps", INK, FM,
    ha="left", fontweight="bold")
say(LX[0] + 0.12, Y_TITLE, "League: one round", LEAGUE, FM,
    ha="left", fontweight="bold")
for y, s in (((CT + YSEP) / 2 + 0.05, "Landing policy"),
             ((YSEP + CB) / 2 - 0.02, "Disturbance")):
    say(WX[0] + 0.105, y, s, MUTED, FS, rotation=90, fontweight="bold")

for x, c, t in zip(XW, (NOMINAL, ROBUST, ADV, LEAGUE),
                   ("top", "top", "bottom", "top")):
    card(x, CW - GW, c, t)
card(x5, LW, ADV, "bottom")
card(x6, LW, LEAGUE, "top")
card(x7, LW7, INK)

CHIPS = [("1", "Nominal", NOMINAL), ("2", "Stochastic", ROBUST),
         ("3", "Adversary", ADV), ("4", "Fine-tune", LEAGUE),
         ("5", "Attack", ADV), ("6", "Defend", LEAGUE), ("7", "Compare", INK)]
# Every chip is centred on its card, and arrows join the badges.
XCH = XW + [x5, x6, x7]
for (n, s, c), x in zip(CHIPS, XCH):
    chip(x, n, s, c)
for a, b in zip(XCH[:-1], XCH[1:]):
    arrow((a + RB + 0.05, Y_BADGE), (b - RB - 0.05, Y_BADGE), MUTED, lw=0.7, ms=4.5)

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
name(XW[3], YLN, r"copy of $\pi_S$", "fine-tuned", FM)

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

# 6 defend: the challenger, a copy of the champion, trains on the mixed
# curriculum.
lander(x6, YG, LEAGUE, light=True)
tag(x6 + 0.13, YG + 0.2, r"$\theta_L$*", LEAGUE)
name(x6, YLN, r"challenger $\pi\prime$", "fine-tuned copy")
arrow((x5 + 0.27, YA), (x6 - 0.19, YA), tint(LEAGUE, 0.5), **FLOW)
# YJ: centre of the pool and of the new adversaries.
xm0, YJ = mix(x6, YD, w=LW - 0.08, h=DH)
name(x6, YDN, "mixed curriculum", r"favors harder $\alpha$")

# The new adversaries, left of the arrow that adds them.
XJ = x5 - 0.15
STRATEGIES = (dict(), dict(fc=HARD[4]), dict(r=0.034),
              dict(fc="white", ring=ATTACK, mark=ATTACK, lw=0.9))
for j, kw in enumerate(STRATEGIES):
    for i in range(2):
        token(XJ - 0.165 + 0.11 * j, YJ + 0.055 - 0.11 * i, **{"r": 0.047, **kw})
tag(XJ + 0.13, YJ + 0.19, r"$\theta_\alpha$*", ADV)
# Into the pool, clear of the card.
arrow((XJ + 0.235, YJ), (xm0 + 0.075, YJ), tint(ADV, 0.85), lw=1.1, ms=6)
say((XJ + 0.235 + xm0 + 0.075) / 2 - 0.02, YJ + 0.035, "add", shade(ADV, 0.85), FS,
    va="baseline")
name(x5, YDN, "new adversaries", r"4 strategies $\times$ 2")

# 7 compare: the challenger against the champion on the same episodes.
XC, XP = x7 - 0.25, x7 + 0.25
lander(XC, YG, LEAGUE, light=True, w=0.25)
topp = lander(XP, YG, LEAGUE, w=0.25)
crown(XP, topp + 0.005, s=0.08)
say(x7, YG + 0.07, "vs", MUTED, FT, fontstyle="italic")
name(XC, YLN, r"$\pi\prime$", size=FM)
name(XP, YLN, r"$\pi$", size=FM)
arrow((x6 + 0.19, YA), (XC - 0.16, YA), tint(LEAGUE, 0.5), **FLOW)
panel(x7, YD, w=LW7 - 0.10, h=DH)
name(x7, YDN, "evaluation", "same episodes")

# Exit: the last champion.
tope = lander(xe, YG, LEAGUE)
crown(xe, tope + 0.005)
name(xe, YLN, r"$\pi_L$", "last", FM)
say(xe, YLN - SUB - 0.15, "champion", MUTED, FS, va="baseline")

# Decision: three outcomes leave one node, above the cards.
DS = 0.055                                        # half diagonal of the node
YN, YO = CT + 0.11, Y_NAME - 0.11
# Baselines of the outcomes, each next to its path.
YT1, YT2 = YN + 0.18, YN + 0.045
diamond(x7, YN)
ax.plot([x7, x7], [CT, YN - DS], color=tint(INK, 0.6), lw=0.8, zorder=3)
path([(x7, YN + DS), (x7, YO), (x5, YO), (x5, CT)], tint(LEAGUE, 0.65), lw=1.1, ms=6)
say(x5 + 0.07, YT1, r"$\pi\prime > \pi$: promote", LEAGUE, FS,
    ha="left", va="baseline", fontweight="bold")
path([(x7 - DS, YN), (x6, YN), (x6, CT)], tint(MUTED, 0.6), lw=0.8)
say(x7 - 0.08, YT2, r"$\pi\prime \leq \pi$: retry once", MUTED, FS,
    ha="right", va="baseline")
path([(x7 + DS, YN), (xe, YN), (xe, YG + 0.27)], tint(STOP, 0.7), lw=1.0)
say(x7 + 0.09, YT1, r"$\approx$ for 2 rounds:", STOP, FS,
    ha="left", va="baseline", fontweight="bold")
say(x7 + 0.09, YT2, "stop", STOP, FS, ha="left", va="baseline", fontweight="bold")

# The league round by round, a sketch: landing success over A, the mean as a
# line and the worst case as the lower edge of its band. Each attack lowers
# them and each defense lifts them, until they plateau. Mean success for the
# champions of rounds 1-6 (after) and once the new adversaries of their round
# arrive (before), and the worst case likewise.
m_after = np.array([68, 81, 88, 91.5, 93.5, 94.5])
m_before = np.r_[40, m_after[:-1] - [22, 14, 9, 6, 4]]
w_after = np.array([45, 62, 72, 78, 81.5, 83])
w_before = np.r_[12, w_after[:-1] - [24, 17, 12, 8, 5]]
SX, SY = (LX[1] - 1.7, LX[1] - 0.1), (PY[1] - 0.44, PY[1] - 0.07)


def sk(k, v):
    """Round boundary k (0 to 8) and success v (%) of the sketch, in inches."""
    return SX[0] + (SX[1] - SX[0]) * (k + 0.3) / 8.9, SY[0] + (SY[1] - SY[0]) * v / 100


ax.plot([SX[0], SX[0], SX[1]], [SY[1], SY[0], SY[0]],
        color=tint(INK, 0.45), lw=0.5, zorder=2, solid_joinstyle="miter")
q0, q1 = sk(6, 0), sk(8.6, 100)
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
say(*sk(7.3, 32), "plateau", STOP, FS)
say(SX[0] - 0.07, sum(SY) / 2, "landing\nsuccess", MUTED, FS, ha="right", linespacing=1.0)
say(*sk(3.6, 20), "round", MUTED, FS)

# Key: two rows of four columns, the columns spread with equal gaps across the
# strip.
box(M, W - M, *KY, INK, fc="white", lw=0.6, r=0.05, ec=tint(INK, 0.3))
YK1, YK2 = KY[1] - 0.115, KY[0] + 0.115
items = [[(lambda x, y: lander(x, y - 0.065, LEAGUE, w=0.2), "landing policy"),
          (lambda x, y: token(x, y, r=0.045), "adversary policy")],
         [(lambda x, y: box(x - 0.07, x + 0.07, y - 0.055, y + 0.055, INK,
                            fc=tint(INK, 0.1), lw=0.6, r=0.02, z=5, ec=tint(INK, 0.45)),
           "trains"),
          (lambda x, y: padlock(x, y + 0.01), "frozen")],
         [(lambda x, y: crown(x, y - 0.03, s=0.09), "champion"),
          (lambda x, y: diamond(x, y, s=0.045), "decision")],
         [(lambda x, y: star(x, y, r=0.045), r"best run of a sweep, its settings $\theta$*"),
          (lambda x, y: token(x, y, r=0.045, ring=INK), r"first in $\mathcal{A}$: $\alpha_0$")]]
DXK = 0.15                                        # glyph centre to the start of its label
# From the centre of the glyphs to the end of the longer label of each column.
ends = [DXK + max(text_width(lab) for _, lab in col) for col in items]
kx, kx1 = M + 0.17, W - M - 0.10
step = (kx1 - kx - sum(ends)) / (len(items) - 1)
for col, e in zip(items, ends):
    for (draw, lab), y in zip(col, (YK1, YK2)):
        draw(kx, y)
        say(kx + DXK, y, lab, INK, FS, ha="left", va="center_baseline")
    kx += e + step
save(fig, "fig_pipeline_lanes")
