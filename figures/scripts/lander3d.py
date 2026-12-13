"""Lander geometry, with the 16 RCS units in simulator order and the torque
authority they leave after outages, and the orthographic drawing of Figs. 3
and 9."""
import itertools

import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, Polygon

from style import EDGE, FAIL, INK, METAL, PLUME, tint

# Half side of the body, foot offset and foot height (m).
h, foot, fz = 2.0, 4.0, -3.5
corners = {"A": (h, h, h), "B": (-h, -h, h), "C": (h, -h, h), "D": (-h, h, h)}
lateral_axis = {"A": 0, "B": 1, "C": 1, "D": 0}
units = []                            # (name, position, force direction)
for c in "ABCD":
    pos, k = np.array(corners[c], float), lateral_axis[c]
    for s in (1, -1):
        d = np.zeros(3)
        d[k] = s
        units.append((f"{c}{'+' if s > 0 else '-'}{'xy'[k]}", pos, d))
    for s in (1, -1):
        units.append((f"{c}{'+' if s > 0 else '-'}z", pos, np.array([0, 0, s], float)))
# Torque of each unit (N·m).
TAU = np.array([np.cross(pos, 440.0 * d) for _, pos, d in units])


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


az, el = np.radians(-28), np.radians(20)
Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
R = Rx @ Rz
LIGHT = np.array([-0.45, -0.75, 0.85])
LIGHT /= np.linalg.norm(LIGHT)


def P(p):
    q = R @ np.asarray(p, float)
    return np.array([q[0], q[2]]), q[1]   # screen xy, depth (larger = further)


def S(p):
    return P(p)[0]


def _box(ax, c, half, z, lw):
    """Axis-aligned box centred at c with half extents half, camera-facing
    faces only, shaded by LIGHT."""
    c, half = np.asarray(c, float), np.asarray(half, float)
    for axis in range(3):
        for s in (-1, 1):
            n = np.zeros(3)
            n[axis] = s
            if (R @ n)[1] >= 0:
                continue
            o = [i for i in range(3) if i != axis]
            quad = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = c.copy()
                p[axis] += s * half[axis]
                p[o[0]] += a * half[o[0]]
                p[o[1]] += b * half[o[1]]
                quad.append(S(p))
            k = float(np.clip(np.dot(n, LIGHT), -1, 1))
            fc = METAL[int(np.clip(round((1 - k) * 1.6), 0, 3))]
            ax.add_patch(Polygon(quad, closed=True, fc=fc, ec=EDGE, lw=lw, joinstyle="round",
                                 zorder=z))


def draw(ax, failed, plume, plume_tilt):
    """Draw the lander with the units named in failed in red and the plume at
    plume times its full length, tilted by plume_tilt (rad). When failed maps
    each name to how often the unit fails (0 to 1), the red is as strong as
    that share. Returns screen points: centre of mass, nozzle exit and the RCS
    pod of each corner."""
    pts = {}
    legs = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            top = np.array([sx * h * 0.95, sy * h * 0.95, -h * 0.9])
            ft = np.array([sx * foot, sy * foot, fz])
            mid = np.array([sx * h * 0.95, sy * h * 0.95, h * 0.05])
            legs.append((P(ft)[1], top, ft, mid))
    for d, top, ft, mid in sorted(legs, key=lambda t: -t[0]):  # back to front
        z = 1 if d > 0.5 else 6
        for a, b, w in ((top, ft, 1.25), (mid, ft, 0.8)):
            (x0, y0), (x1, y1) = S(a), S(b)
            ax.plot([x0, x1], [y0, y1], color="#7c838f", lw=w, solid_capstyle="round", zorder=z)
        fx, fy = S(ft)
        ax.add_patch(Ellipse((fx, fy), 1.15, 0.42, fc=METAL[2], ec="#7c838f", lw=0.6,
                             zorder=z + 0.1))
    # Main engine: plume, then the bell from throat to exit.
    nz_top, nz_bot = -h, -h - 1.25
    ex = np.array([np.sin(plume_tilt), 0.0, -np.cos(plume_tilt)])
    for k, (length, width, alpha) in enumerate(((3.4, 0.55, 0.35), (2.6, 0.42, 0.55),
                                                (1.7, 0.3, 0.8))):
        base = np.array([0, 0, nz_bot])
        tip = base + ex * length * plume
        side = np.array([np.cos(plume_tilt), 0, np.sin(plume_tilt)])
        poly = [S(base - side * 0.62), S(base + side * 0.62), S(tip + side * width * 0.3),
                S(tip - side * width * 0.3)]
        ax.add_patch(Polygon(poly, closed=True, fc=PLUME, ec="none", alpha=alpha,
                             zorder=2 + 0.01 * k))
    zs = np.linspace(0, 1, 12)
    prof = 0.28 + 0.36 * zs ** 1.6
    left = [S((-r, 0, nz_top + (nz_bot - nz_top) * t)) for r, t in zip(prof, zs)]
    right = [S((r, 0, nz_top + (nz_bot - nz_top) * t)) for r, t in zip(prof, zs)]
    ax.add_patch(Polygon(left + right[::-1], closed=True, fc="#565e6c", ec="#2f3540", lw=0.6,
                         zorder=3))
    (cx, cy), _ = P((0, 0, nz_bot))
    ax.add_patch(Ellipse((cx, cy), 2 * 0.64 * 0.98, 0.42, fc="#2f3540", ec="#2f3540", lw=0.6,
                         zorder=3.1))
    pts["nozzle"] = np.array([cx, cy])
    # Body with a darker lower skirt band.
    _box(ax, (0, 0, 0), (h, h, h), z=5, lw=0.7)
    for axis, s in ((0, 1), (1, -1), (0, -1), (1, 1)):
        n = np.zeros(3)
        n[axis] = s
        if (R @ n)[1] >= 0:
            continue
        quad = []
        for a, zz in ((-1, -h), (1, -h), (1, -h * 0.62), (-1, -h * 0.62)):
            p = np.zeros(3)
            p[axis] = s * h
            p[1 - axis] = a * h
            p[2] = zz
            quad.append(S(p))
        ax.add_patch(Polygon(quad, closed=True, fc="#9aa1ad", ec=EDGE, lw=0.6, alpha=0.55,
                             zorder=5.05))
    pts["com"] = S((0, 0, 0))
    # RCS pods and the force arrow of each unit.
    for c, pos in corners.items():
        pos = np.array(pos, float)
        out = np.array([pos[0], pos[1], 0.0])
        out /= np.linalg.norm(out)
        pod = pos + 0.32 * out
        _box(ax, pod, (0.28, 0.28, 0.24), z=8 if P(pod)[1] < 1.0 else 4.6, lw=0.5)
        pts[c] = S(pod)
        for name, _, d in units:
            if name[0] != c:
                continue
            dead = name in failed
            start = pod + 0.36 * d + (0.12 * out if d[2] != 0 else 0)
            end = start + (0.95 if d[2] == 0 else 0.75) * d
            color = FAIL if dead else (INK if d[2] == 0 else "#7d828c")
            if dead and isinstance(failed, dict):
                color = tint(FAIL, 0.18 + 0.82 * float(failed[name]))
            z = (8.5 if P(start)[1] < 1.2 else 4.4) + (0.2 if dead else 0)
            ax.add_patch(FancyArrowPatch(S(start), S(end), arrowstyle="-|>", mutation_scale=5.5,
                                         color=color, lw=1.5 if dead else 0.9, shrinkA=0, shrinkB=0,
                                         zorder=z))
    return pts
