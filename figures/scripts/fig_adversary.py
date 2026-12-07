"""Fig. 9 of the paper: how the first audit's strongest adversary wins at s_8.

The adversary is the first fresh adversary of the round-8 audit, trained
against pi_L^(8).
a) Vertical force (positive up), thrust loss and body torque as fractions of
   their bounds, averaged in height bands of the lowest foot, in the episodes
   pi_L^(8) wins (solid) and loses (dashed).
b) Speed at first contact of every episode against the 1.5 m/s limit, for
   pi_L^(8) and pi_L.
c) Success by spawn altitude for pi_L^(8) and for pi_L, which never trained
   against this adversary, with 95 % Wilson intervals.

Data: results/traces/L8_fresh00.5.npz and L10_fresh00.5.npz, pi_L^(8) and pi_L
against this adversary in 256 lanes of the first held-out cohort, each lane
recorded until its first episode ends, and the lane metrics of the matching
.eval.json files for the outcomes and first-contact speeds.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from style import (ATTACK, ATTACK_DARK, DATA, FAIL, FS, FULL, GRID, INK, LEAGUE,
                   LEAGUE_RAMP, MUTED, letter, save, setup, wilson)

setup()
TR = DATA / "traces"
SEV = 0.5


def load(tag):
    """Per lane and step: valid steps, height of the lowest foot and the
    realized disturbance as a fraction of its bound. Per lane: outcome, spawn
    altitude and speed at first contact."""
    o = np.load(TR / f"{tag}.npz")["obs"]
    lm = json.loads((TR / f"{tag}.eval.json").read_text())["lane_metrics"]
    valid = np.isfinite(o[..., 0])
    alt = o[..., 2] * 3000.0
    near = o[..., 56] < 0.999          # lowest-foot height resolved below 50 m
    # CM height above the lowest foot, from the steps with the foot 10-50 m up.
    off = np.nanmedian((alt - o[..., 56] * 50.0)[valid & near & (o[..., 56] > 0.2)])
    return dict(valid=valid, ok=np.array([e["success_rate"] > 0 for e in lm]),
                h=np.where(near, o[..., 56] * 50.0, alt - off), alt0=alt[0],
                v=np.array([e["first_contact_speed"] for e in lm]),
                Fz=o[..., 70] * 2500.0 / (2500.0 * SEV),
                loss=o[..., 74] * 0.2 / (0.2 * SEV),
                tau=np.linalg.norm(o[..., 71:74], axis=-1) * 2500.0 / (2500.0 * SEV))


L8, L10 = load("L8_fresh00.5"), load("L10_fresh00.5")
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(FULL, 2.25), gridspec_kw=dict(
    wspace=0.32, width_ratios=[1.45, 1.0, 0.95], left=0.07, right=0.99,
    top=0.80, bottom=0.19))

# a: the realized disturbance by height, bands with 30 samples or fewer left out
edges = np.geomspace(0.3, 1000.0, 23)
mid = np.sqrt(edges[1:] * edges[:-1])
QTY = [("Fz", "vertical force (up)", ATTACK), ("loss", "thrust loss", ATTACK_DARK),
       ("tau", "body torque", MUTED)]
for key, label, color in QTY:
    for won, ls in ((True, "-"), (False, (0, (3, 1.5)))):
        m = L8["valid"] & (L8["ok"] == won)[None, :]
        h, q = L8["h"][m], L8[key][m]
        idx = np.digitize(h, edges) - 1
        y = np.array([q[idx == b].mean() if (idx == b).sum() > 30 else np.nan
                      for b in range(len(mid))])
        ax.plot(mid, y, color=color, lw=1.2, ls=ls, zorder=3)
ax.axhline(0, color=GRID, lw=0.8, zorder=1)
ax.set_xscale("log")
ax.set_xlim(1000, 0.3)                            # descent runs left to right
ax.set_xticks([1000, 100, 10, 1])
ax.set_xticklabels(["1000", "100", "10", "1"])
ax.set_ylim(-0.4, 1.08)
ax.set_yticks([0, 0.5, 1])
ax.set_yticklabels(["0", "50%", "100%"])
ax.set_xlabel("height of the lowest foot (m)")
ax.set_ylabel("fraction of the bound")
handles = ([Line2D([], [], color=c, lw=1.2) for _, _, c in QTY]
           + [Line2D([], [], color=INK, lw=1.0),
              Line2D([], [], color=INK, lw=1.0, ls=(0, (3, 1.5)))])
labels = [label for _, label, _ in QTY] + ["lander wins", "lander loses"]
# Legend filled by column: quantities on the first row, outcomes on the second.
order = [0, 3, 1, 4, 2]
ax.legend([handles[i] for i in order], [labels[i] for i in order],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=FS,
          frameon=False, handlelength=1.8, columnspacing=0.9, handletextpad=0.4,
          labelspacing=0.25, borderaxespad=0.2)
letter(ax, "a", -0.16, 1.27)

# b: speed at first contact
bins = np.arange(0.9, 2.0, 0.04)
for run, color, label in ((L8, LEAGUE_RAMP[2], r"$\pi_L^{(8)}$"),
                          (L10, LEAGUE, r"$\pi_L$")):
    bx.hist(run["v"], bins=bins, histtype="stepfilled", color=color, alpha=0.18, lw=0)
    bx.hist(run["v"], bins=bins, histtype="step", color=color, lw=1.2, label=label)
bx.axvline(1.5, color=FAIL, lw=1.0, ls=(0, (3, 1.5)), zorder=4)
top = bx.get_ylim()[1] * 1.16                     # room for the limit label
bx.set_ylim(0, top)
bx.text(1.52, top * 0.985, "limit", color=FAIL, fontsize=FS, ha="left", va="top")
bx.set_xlim(0.9, 1.95)
bx.set_xlabel("speed at first contact (m/s)")
bx.set_ylabel("episodes")
bx.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=FS,
          frameon=False, handlelength=1.6, columnspacing=1.0, borderaxespad=0.2)
letter(bx, "b", -0.22, 1.27)

# c: success by spawn altitude
bands = [(50, 300), (300, 600), (600, 1000)]
xs = np.arange(len(bands))
for run, color, label, dx in ((L8, LEAGUE_RAMP[2], r"$\pi_L^{(8)}$", -0.09),
                              (L10, LEAGUE, r"$\pi_L$", 0.09)):
    p, lo, hi = [], [], []
    for a, b in bands:
        m = (run["alt0"] >= a) & (run["alt0"] < b)
        k, n = int(run["ok"][m].sum()), int(m.sum())
        w0, w1 = wilson(k / n, n)
        p.append(k / n)
        lo.append(k / n - w0)
        hi.append(w1 - k / n)
    cx.errorbar(xs + dx, np.array(p) * 100,
                yerr=[np.array(lo) * 100, np.array(hi) * 100], color=color,
                marker="o", ms=3.2, lw=1.2, elinewidth=0.8, capsize=0, mec="white",
                mew=0.5, label=label, zorder=3)
cx.set_xticks(xs)
cx.set_xticklabels([f"{a}-{b}" for a, b in bands])
cx.set_xlim(-0.4, len(bands) - 0.6)
cx.set_ylim(0, 105)
cx.set_yticks([0, 25, 50, 75, 100])
cx.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)])
cx.set_xlabel("spawn altitude (m)")
cx.set_ylabel("landing success")
cx.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=FS,
          frameon=False, handlelength=1.6, columnspacing=1.0, borderaxespad=0.2)
letter(cx, "c", -0.28, 1.27)
save(fig, "fig_adversary")
print(f"success against this adversary: pi_L^(8) {L8['ok'].mean():.3f}, "
      f"pi_L {L10['ok'].mean():.3f}")
