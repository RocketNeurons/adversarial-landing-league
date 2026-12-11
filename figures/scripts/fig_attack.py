"""Fig. 12 of the paper: how the first adversary alpha_0 wins against pi_S.

a) Success of pi_S against alpha_0 with groups of its channels switched off,
   by severity, with 95 % Wilson intervals.
b) Share of episodes in which each RCS unit fails at s_4, alpha_0 against the
   structured random laws.
c) Altitude of every RCS failure at s_4, same episodes.

Data: results/ablation/PS_alpha<s>_abl-<groups switched off>.eval.json for a,
and PS_alpha0.25_abl-none and PS_random0.25_abl-none (.probe.json, one record
per finished episode, and .eval.json) for b and c, which keep the first
episodes of every lane up to the quota of the evaluation.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from style import (ATTACK, ATTACK_DARK, BG, DATA, FULL, GRID, INK, LS_ATTACK,
                   ROBUST, letter, save, setup, slev, tint, wilson)

setup()
ABL = DATA / "ablation"
SEV = [0.1875, 0.25, 0.375, 0.5]


def outages(tag):
    """Share of the episodes in which each unit fails, and the altitude of
    every failure."""
    rec = json.loads((ABL / f"{tag}.probe.json").read_text())
    n = json.loads((ABL / f"{tag}.eval.json").read_text())["episodes"]
    quota = round(n / len({x["lane"] for x in rec}))
    seen, kept = {}, []
    for x in rec:
        seen[x["lane"]] = seen.get(x["lane"], 0) + 1
        if seen[x["lane"]] <= quota:
            kept.append(x)
    counts, alts = np.zeros(16), []
    for x in kept:
        for u, a in zip(x["units"], x["alt"]):
            counts[u] += 1
            alts.append(a)
    return counts / len(kept), alts


fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(FULL, 2.05), gridspec_kw=dict(
    wspace=0.34, width_ratios=[1.12, 1.42, 0.95], left=0.075, right=0.995,
    top=0.93, bottom=0.2))

# a: channel ablation
for key, label, color, ls, mk in (
        ("none", "full adversary", ATTACK_DARK, LS_ATTACK, "o"),
        ("force+thrust+misalign", "outages + torque", ATTACK, (0, (4, 2)), "s"),
        ("force+torque+thrust+misalign", "outages only", tint(ATTACK, 0.55), (0, (1, 1.2)), "D"),
        ("rcs", "all but outages", INK, LS_ATTACK, "^")):
    ev = [json.loads((ABL / f"PS_alpha{s}_abl-{key}.eval.json").read_text())
          for s in SEV]
    p = [e["env"]["success_rate"] for e in ev]
    lo = [y - wilson(y, e["episodes"])[0] for y, e in zip(p, ev)]
    hi = [wilson(y, e["episodes"])[1] - y for y, e in zip(p, ev)]
    ax.errorbar(SEV, p, yerr=[lo, hi], color=color, ls=ls, marker=mk, ms=3.4, lw=1.3,
                elinewidth=0.7, capsize=0, label=label, mec="white", mew=0.5)
ax.set_xlim(0.17, 0.52)
ax.set_ylim(-0.03, 1.05)
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_xticks(SEV)
ax.set_xticklabels([slev(v) for v in SEV])
ax.set_xlabel("severity level")
ax.set_ylabel(r"landing success of $\pi_S$")
ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.10), fontsize=5.8, handlelength=2.2,
          labelspacing=0.3, handletextpad=0.5)
letter(ax, "a", -0.28, 1.04, va="bottom")

# b: which units fail
units = [f"{c}{d}" for c in "ABCD"
         for d in (("+x", "−x") if c in "AD" else ("+y", "−y")) + ("+z", "−z")]
rnd, att = outages("PS_random0.25_abl-none"), outages("PS_alpha0.25_abl-none")
w = 0.38
for (share, _), off, color, label in ((rnd, -w / 2, ROBUST, "structured random"),
                                      (att, w / 2, ATTACK, "learned adversary")):
    bx.bar(np.arange(16) + off, share, width=w, color=color, alpha=0.9, lw=0, label=label)
for j in (3.5, 7.5, 11.5):
    bx.axvline(j, color=GRID, lw=0.8)
bx.legend(loc="upper left", bbox_to_anchor=(0.0, 0.955), fontsize=5.8, handlelength=0.8,
          handletextpad=0.45, labelspacing=0.35, borderaxespad=0.3, borderpad=0.1, frameon=True,
          facecolor=BG, edgecolor="none", framealpha=1)     # between two gridlines
bx.set_xticks(range(16))
bx.set_xticklabels(units, fontsize=5.4, rotation=90)
bx.set_xlim(-0.6, 15.6)
bx.set_ylabel("episodes with the unit failed")
bx.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
letter(bx, "b", -0.17, 1.04, va="bottom")

# c: when the outages hit
bins = np.linspace(0, 1000, 26)
for (_, alts), color, label in ((rnd, ROBUST, "structured random"),
                                (att, ATTACK, "learned adversary")):
    cx.hist(alts, bins=bins, density=True, histtype="stepfilled", color=color, alpha=0.25, lw=0)
    cx.hist(alts, bins=bins, density=True, histtype="step", color=color, lw=1.3, label=label)
cx.legend(loc="upper right", fontsize=5.9)
cx.set_yticks([])
cx.set_xlabel("altitude at failure, $s_4$ (m)")
cx.set_ylabel("density")
letter(cx, "c", -0.12, 1.04, va="bottom")
save(fig, "fig_attack", bbox_inches="tight", pad_inches=0.02)
