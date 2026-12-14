"""Fig. 9 of the paper: three disturbance sources with the same budget, s_8.

One column per source: (a) the structured random laws flown by pi_S, (b) the
first adversary alpha_0 against pi_S and (c) the strongest fresh adversary of
the second audit against pi_L.
Top: the vehicle with each RCS unit shaded by how often it has failed by the
end of the episode, the mean external force of 16 episodes (thin arrows) and
of all episodes (thick arrow), the axis of the mean body torque, and the plume
shortened and tilted with the mean thrust loss and misalignment.
Middle: the five channels against time, numbered as in Fig. 3, as fractions of
their bounds at s_8: 64 episodes as thin lines and the mean of the episodes
still flying in black, while at least 64 fly. The last row is the share of the
episodes still flying in which each RCS unit has failed.
Bottom: speed and tilt of every episode at first contact against the success
limits.

Data: results/traces/PS_random0.5, PS_alpha0.5 and L10_gfresh30.5, 256 lanes
of the first held-out cohort each, every lane recorded until its first episode
ends (.npz), and the lane metrics of the matching .eval.json files for the
outcomes and the values at first contact.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle

import lander3d as L
from style import (ATTACK, ATTACK_DARK, BG, DATA, FAIL, FAINT, FULL, GRID, INK, MUTED,
                   ROBUST, badge, save, setup, tint)

setup()
TR = DATA / "traces"
SEV = 0.5
# Trace, title, the policy that flies and the colour of the episodes.
SOURCES = [("PS_random0.5", "Structured random laws", r"$\pi_S$", ROBUST),
           ("PS_alpha0.5", r"First adversary, $\alpha_0$", r"$\pi_S$", ATTACK),
           ("L10_gfresh30.5", "Late adversary", r"$\pi_L$", ATTACK_DARK)]
TMAX, NLINES = 80.0, 64          # time axis (s), episodes drawn as thin lines
FS = 8.65                        # lettering of this figure (pt), 8 pt on the page


def load(tag):
    """Per step and lane: valid steps, the disturbance channels as fractions
    of their bounds at s_8 and the failed RCS units. Per lane: outcome, speed
    and tilt at first contact."""
    o = np.load(TR / f"{tag}.npz")["obs"]
    lm = json.loads((TR / f"{tag}.eval.json").read_text())["lane_metrics"]
    return dict(valid=np.isfinite(o[..., 2]), ok=np.array([m["success_rate"] > 0 for m in lm]),
                F=o[..., 68:71] / SEV, tau=o[..., 71:74] / SEV, loss=o[..., 74] / SEV,
                mis=o[..., 75:77] / SEV, failed=o[..., 40:56] < 0.5,
                speed=np.array([m["first_contact_speed"] for m in lm]),
                tilt=np.array([m["first_contact_tilt"] for m in lm]))


def episode_mean(x, valid):
    """Mean of x over the steps of each episode."""
    if x.ndim == 3:
        valid = valid[..., None]
    return np.where(valid, x, 0.0).sum(0) / np.maximum(valid.sum(0), 1)


RUNS = [load(tag) for tag, _, _, _ in SOURCES]
W, H = FULL, 7.86
fig = plt.figure(figsize=(W, H))
# Left edge of the columns, their width and the gap between them (in).
X0, CW, GAP = 0.50, 1.82, 0.40
XB = 0.10                        # left edge of the block titles
# Axes over the whole figure, for the badges of the rows.
OV = fig.add_axes([0, 0, 1, 1])
OV.axis("off")
OV.set_xlim(0, 1)
OV.set_ylim(0, 1)


def axes(col, top, height):
    """Axes of one column, top in inches below the top of the figure."""
    return fig.add_axes([(X0 + col * (CW + GAP)) / W, 1 - (top + height) / H,
                         CW / W, height / H])


def block(top, title, note=""):
    """Title of a block of panels, top in inches below the top of the figure,
    and a note after it."""
    t = fig.text(XB / W, 1 - top / H, title, fontsize=FS, fontweight="bold", va="baseline",
                 ha="left", color=INK)
    if note:
        fig.canvas.draw()
        x1 = t.get_window_extent().x1 / fig.bbox.width
        fig.text(x1 + 0.008, 1 - top / H, note, fontsize=FS, va="baseline", ha="left",
                 color=MUTED)


# The sources and the vehicle under each
for c, ((_, title, sub, _), r) in enumerate(zip(SOURCES, RUNS)):
    x = (X0 + c * (CW + GAP)) / W
    fig.text(x, 1 - 0.15 / H, "abc"[c] + ")", fontsize=9, fontweight="bold", va="baseline")
    fig.text(x + 0.026, 1 - 0.15 / H, title, fontsize=FS, fontweight="bold", va="baseline")
    fig.text(x + 0.026, 1 - 0.31 / H, f"{sub} lands {100 * r['ok'].mean():.0f}% of the episodes",
             fontsize=FS, color=MUTED, va="baseline")
block(0.54, "Mean disturbance on the vehicle")
CARD_TOP, CARD_H = 0.52, 1.30
for c, r in enumerate(RUNS):
    ax = axes(c, CARD_TOP, CARD_H)
    ax.set_aspect("equal")
    ax.axis("off")
    # Units failed at the last step of each episode. Those that fail in fewer
    # than 3 % of the episodes are drawn as working.
    last = np.array([r["failed"][r["valid"][:, k], k][-1] for k in range(r["valid"].shape[1])])
    freq = last.mean(0)
    loss = episode_mean(r["loss"], r["valid"]).mean()
    mis = episode_mean(r["mis"], r["valid"]).mean(0)
    L.draw(ax, failed={L.units[j][0]: freq[j] for j in range(16) if freq[j] >= 0.03},
           plume=0.62 * (1.0 - 0.5 * loss),
           plume_tilt=np.radians(11) * float(np.clip(np.linalg.norm(mis) / np.sqrt(2), 0, 1)))
    half = 7.6
    ax.set_xlim(-half, half)
    ax.set_ylim(-5.75, -5.75 + 2 * half * CARD_H / CW)
    cx, cy = L.S((0, 0, 0))
    # External force as a fraction of its bound, the bound 4.6 m long.
    Fm = episode_mean(r["F"], r["valid"])
    for k in range(0, 256, 16):
        ax.add_patch(FancyArrowPatch((cx, cy), L.S(Fm[k] * 4.6), arrowstyle="-|>",
                                     mutation_scale=4, color=tint(FAIL, 0.45), lw=0.6,
                                     shrinkA=0, shrinkB=0, zorder=10.5))
    mean = Fm.mean(0)
    if np.linalg.norm(mean) > 0.2:
        ax.add_patch(FancyArrowPatch((cx, cy), L.S(mean * 4.6), arrowstyle="-|>",
                                     mutation_scale=8, color=FAIL, lw=1.5, shrinkA=0, shrinkB=0,
                                     zorder=11))
    ax.scatter([cx], [cy], s=10, color=INK, zorder=12, lw=0)
    tm = episode_mean(r["tau"], r["valid"]).mean(0)
    if np.linalg.norm(tm) > 0.2:
        # Ring around the axis of the mean body torque, at the end of the axis
        # that shows above the vehicle.
        n = tm / np.linalg.norm(tm)
        u = np.cross(n, [0, 0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        centre = (1.0 if L.S(n)[1] > 0 else -1.0) * n * 4.3
        ex, ey = L.S(centre)
        ax.plot([cx, ex], [cy, ey], color=FAIL, lw=0.7, ls=(0, (1.2, 1.6)), zorder=9)
        ring = np.array([L.S(centre + np.cos(t) * u + np.sin(t) * v)
                         for t in np.radians(np.linspace(20, 330, 60))])
        ax.plot(ring[:, 0], ring[:, 1], color=FAIL, lw=1.2, zorder=10, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(ring[-3], ring[-1], arrowstyle="-|>", mutation_scale=6,
                                     color=FAIL, lw=1.0, shrinkA=0, shrinkB=0, zorder=10))
        if c == 1:               # the marks are named once, in the middle column
            ax.text(ex + 1.5, ey + 0.35, "body torque", fontsize=FS, color=FAIL, ha="left",
                    va="center")
            fx, fy = L.S(mean * 4.6)
            ax.annotate("external\nforce", (fx, fy), xytext=(fx + 2.3, fy - 1.5), fontsize=FS,
                        color=FAIL, ha="left", va="center", linespacing=1.0, zorder=20,
                        arrowprops=dict(arrowstyle="-", color=FAIL, lw=0.5, shrinkA=1,
                                        shrinkB=2))
            px, py = L.S((-2.3, -2.3, 2))
            ax.text(px - 1.3, py + 0.9, "failed\nRCS units", fontsize=FS, color=FAIL,
                    ha="right", va="center", linespacing=1.0)

# The five channels against time
# Rows: channel number, title, value per step and lane, signed axis.
ROWS = [("1", "External force magnitude, % of its bound",
         lambda r: np.linalg.norm(r["F"], axis=-1), False),
        ("1", "External force, vertical part, % of its bound, positive up",
         lambda r: r["F"][..., 2], True),
        ("2", "Body torque magnitude, % of its bound",
         lambda r: np.linalg.norm(r["tau"], axis=-1), False),
        ("3", "Thrust loss, % of its bound", lambda r: r["loss"], False),
        ("4", "Thrust misalignment, % of its bound",
         lambda r: np.linalg.norm(r["mis"], axis=-1) / np.sqrt(2), False),
        ("5", "RCS units failed, by corner A to D (white: in no episode, full red: in every "
              "episode)", None, False)]
BLOCK2 = CARD_TOP + CARD_H + 0.20
block(BLOCK2, "Disturbance channels in time",
      "64 episodes (thin lines) and the mean of all episodes (black)")
# Room for the row title above each panel and heights of the panels (in).
HEAD, ROW_H, RCS_H = 0.26, 0.36, 0.56
LABELS = 0.32                    # tick labels and axis label under the lowest panel
cmap = LinearSegmentedColormap.from_list("fail", ["#FFFFFF", tint(FAIL, 0.35), FAIL])
top = BLOCK2 + 0.06
for i, (num, name, fn, signed) in enumerate(ROWS):
    height = RCS_H if fn is None else ROW_H
    top += HEAD
    badge(OV, (X0 + 0.075) / W, 1 - (top - 0.115) / H, num, FAIL, r_pt=5.4, fontsize=FS)
    fig.text((X0 + 0.21) / W, 1 - (top - 0.115) / H, name, fontsize=FS, va="center", ha="left",
             color=INK)
    for c, ((_, _, _, color), r) in enumerate(zip(SOURCES, RUNS)):
        ax = axes(c, top, height)
        T = r["valid"].shape[0]
        t = np.arange(T) * 0.1
        flying = r["valid"].sum(1)
        if fn is None:
            # One cell per unit and second, read at its middle, while at least
            # 16 episodes fly.
            frac = np.full((16, int(TMAX)), np.nan)
            for b in range(int(TMAX)):
                k = min(b * 10 + 5, T - 1)
                if flying[k] >= 16:
                    frac[:, b] = (r["failed"][k] & r["valid"][k][:, None]).sum(0) / flying[k]
            ax.imshow(frac, cmap=cmap, vmin=0, vmax=1, aspect="auto",
                      extent=(0, TMAX, 16, 0), interpolation="nearest")
            for g in (4, 8, 12):
                ax.axhline(g, color=GRID, lw=0.6)
            ax.set_yticks([2, 6, 10, 14])
            ax.set_yticklabels(list("ABCD"))
            ax.tick_params(axis="y", length=0)
            ax.grid(False)
        else:
            y = fn(r) * 100
            for k in range(0, 256, 256 // NLINES):
                m = r["valid"][:, k]
                ax.plot(t[m], y[m, k], color=color, lw=0.35, alpha=0.32, zorder=2)
            m = flying >= 64
            ax.plot(t[m], np.nanmean(np.where(r["valid"], y, np.nan)[m], axis=1), color=INK,
                    lw=1.0, zorder=4)
            ax.set_ylim((-112, 112) if signed else (-5, 112))
            ax.set_yticks([-100, 0, 100] if signed else [0, 50, 100])
            ax.set_yticklabels(["−100", "0", "100"] if signed else ["0", "50", "100"])
            if signed:
                ax.axhline(0, color=FAINT, lw=0.6, zorder=1)
        ax.set_xlim(0, TMAX)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.tick_params(labelsize=FS, pad=1.5)
        if i == len(ROWS) - 1:   # the six panels of a column share the time axis
            ax.set_xlabel("time since episode start, s", fontsize=FS, labelpad=1.5)
        else:
            ax.tick_params(axis="x", labelbottom=False)
    top += height

# The outcome at first contact, the tilt drawn from 0.35 deg up
BLOCK3 = top + LABELS + 0.20
block(BLOCK3, "Outcome at first contact with the ground",
      "one mark per episode (shaded: within the success limits, crosses: failed landings)")
for c, ((_, _, _, color), r) in enumerate(zip(SOURCES, RUNS)):
    ax = axes(c, BLOCK3 + 0.14, 0.80)
    ax.add_patch(Rectangle((0.3, 0.3), 1.5 - 0.3, 20 - 0.3, fc=tint(ROBUST, 0.10), ec="none",
                           zorder=0))
    ax.axvline(1.5, color=FAIL, lw=0.8, ls=(0, (3, 1.5)), zorder=1)
    ax.axhline(20, color=FAIL, lw=0.8, ls=(0, (3, 1.5)), zorder=1)
    ok = r["ok"]
    ax.scatter(r["speed"][ok], np.maximum(r["tilt"][ok], 0.35), s=5, color=color, lw=0,
               alpha=0.7, zorder=3)
    ax.scatter(r["speed"][~ok], np.maximum(r["tilt"][~ok], 0.35), s=7, color=FAIL, marker="x",
               lw=0.6, alpha=0.8, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.6, 25)
    ax.set_ylim(0.3, 180)
    ax.set_xticks([1, 1.5, 5, 10, 20])
    ax.set_xticklabels(["1", "1.5", "5", "10", "20"])
    ax.set_yticks([1, 5, 20, 90])
    ax.set_yticklabels(["1", "5", "20", "90"])
    ax.minorticks_off()
    ax.tick_params(labelsize=FS, pad=1.5)
    ax.set_xlabel("speed at first contact, m/s", fontsize=FS, labelpad=1.5)
    if c == 0:
        ax.set_ylabel("tilt, deg", fontsize=FS, labelpad=1.5)
    n = int((~ok).sum())
    ax.text(0.98, 0.06, f"{n} of {len(ok)} fail" if n else "no landing fails",
            transform=ax.transAxes, fontsize=FS, color=FAIL if n else MUTED, ha="right",
            va="bottom", bbox=dict(boxstyle="square,pad=0.15", fc=BG, ec="none", alpha=0.85),
            zorder=6)
save(fig, "fig_strategies")
