"""Shared style of the paper figures.

Page widths, fonts, colours, a lander glyph and labels, and save(), which
writes every figure to figures/ as PNG and PDF.
"""
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.mathtext import MathTextParser
from matplotlib.offsetbox import HPacker, TextArea
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D, Bbox, ScaledTranslation

FIG = Path(__file__).resolve().parents[1]   # figures/, where the PDFs go
DATA = FIG.parent / "results"               # the data behind every figure

COL, FULL = 3.4, 7.0                        # AIAA column and page widths (in)
# Smallest lettering (pt). A full-width figure is drawn 7.0 in wide and set
# 6.5 in wide in the manuscript, so 8.65 pt here is 8 pt on the page, the
# minimum that AIAA asks for. setup() raises every smaller size to it, so the
# sizes below and in the scripts only matter where they are larger.
MIN_PT = 8.65
# In-plot words and symbols (pt), before the minimum.
FS, FM = 6.5, 8.6

INK, MUTED, FAINT, GRID, BG = "#1f2328", "#5f6673", "#9ca3af", "#e9ebef", "#ffffff"
NOMINAL = "#6B7480"        # slate: no disturbance, nominal lander pi_0
ROBUST = "#14A083"         # teal: structured random, stochastic lander pi_S
LEAGUE = "#2459A6"         # blue: league landers pi_L
# The league blue from light to dark.
LEAGUE_RAMP = ["#C9D8F0", "#9DB8E3", "#6F97D2", "#4677BE", "#2459A6", "#173F7C"]
ATTACK = "#9F7BD8"         # purple: learned adversaries
ATTACK_DARK = "#6A47A8"    # adversary text, arrows and outlines
# Red marks failures (crash, failed hardware) and is never a policy colour.
FAIL = "#D1242F"
# Working RCS unit, lighter than FAIL so that the two differ in grayscale too.
WORK = "#5DAE73"
# Hardware faces, lit to shaded.
METAL = ["#F4F5F7", "#E2E5EA", "#CDD2DA", "#B3B9C3"]
EDGE, PLUME, GROUND = "#596170", "#F9C98B", "#EEEAE3"
# Line style per condition.
LS_ATTACK, LS_RANDOM, LS_NOMINAL = "-", (0, (4, 2)), (0, (1, 1.6))
MATH = MathTextParser("path")


def min_lettering():
    """Raise every font size below MIN_PT to it. Subscripts and superscripts
    stay smaller, as mathtext scales them from the size of their symbol."""
    props = font_manager.FontProperties
    if getattr(props, "_floored", False):
        return
    size = props.get_size_in_points
    props.get_size_in_points = lambda self: max(size(self), MIN_PT)
    props._floored = True


def setup():
    """Arial, the font of the paper, when it is installed, otherwise DejaVu
    Sans, for text and mathematics, and the minimum lettering size."""
    min_lettering()
    family = "DejaVu Sans"
    for d in (Path("/mnt/c/Windows/Fonts"), Path.home() / ".local/share/fonts"):
        for f in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
            if (d / f).exists():
                font_manager.fontManager.addfont(str(d / f))
                family = "Arial"
    mpl.rcParams.update({
        "font.family": family, "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
        "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8,
        "legend.frameon": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.4, "lines.markersize": 3.2, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "pdf.fonttype": 42, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": BG,
        "axes.facecolor": BG, "axes.titlepad": 3, "axes.labelpad": 2.5,
        "mathtext.fontset": "custom", "mathtext.rm": family, "mathtext.it": family + ":italic",
        "mathtext.bf": family + ":bold", "mathtext.sf": family, "mathtext.cal": family,
    })


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", facecolor=BG, dpi=300)


def letter(ax, s, x, y):
    """Panel label: a), b), c)."""
    ax.text(x, y, s + ")", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top",
            ha="left", color=INK)


def slev(s):
    """Label of the severity level s_j = j / 16."""
    return rf"$s_{{{int(round(float(s) * 16))}}}$"


def wilson(p, n, z=1.96):
    """Wilson score interval of a success rate p measured over n episodes."""
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def tint(hex_color, a):
    """Mix a colour with white: a = 1 keeps the colour, a = 0 gives white."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(int(round(255 - (255 - c) * a)) for c in (r, g, b))


def shade(hex_color, a):
    """Mix a colour with black: a = 1 keeps the colour, a = 0 gives black."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(int(round(c * a)) for c in (r, g, b))


def badge(ax, x, y, text, color, r_pt=5.0, fontsize=6.2, z=12, transform=None):
    """Numbered disc of fixed printed radius."""
    tr = transform or ax.transData
    ax.scatter([x], [y], s=(2 * r_pt) ** 2, color=color, edgecolor=BG, lw=0.8, zorder=z,
               transform=tr, clip_on=False)
    ax.text(x, y, text, fontsize=fontsize, fontweight="bold", color="white", ha="center",
            va="center_baseline", zorder=z + 0.1, transform=tr, clip_on=False)


def side_lander(ax, x, y, size_in=0.16, tilt_deg=0.0, body=METAL[1], edge=EDGE, z=6,
                data_unit=None):
    """Side view of the lander (body, RCS pods, engine bell, legs) centred at
    data point (x, y).

    The body is 2 x 1.7 units and the feet are 1.9 units below its centre. A
    unit is size_in / 4 inches on the page, or data_unit in data coordinates on
    an axis of equal aspect."""
    if data_unit:
        T = Affine2D().rotate_deg(-tilt_deg).scale(data_unit).translate(x, y) + ax.transData
        size_in = 0.25
    else:
        T = (Affine2D().rotate_deg(-tilt_deg).scale(size_in / 4.0) + ax.figure.dpi_scale_trans
             + ScaledTranslation(x, y, ax.transData))
    lw = max(0.5, 3.2 * size_in)
    for d in (-1, 1):
        ax.plot([d * 0.75, d * 1.75], [-0.55, -1.85], color=edge, lw=lw, transform=T,
                zorder=z - 0.2)
        ax.plot([d * 0.95, d * 1.75], [0.05, -1.85], color=edge, lw=lw * 0.7, transform=T,
                zorder=z - 0.2)
        ax.plot([d * 1.45, d * 2.1], [-1.9, -1.9], color=edge, lw=lw * 1.3, transform=T,
                zorder=z - 0.1, solid_capstyle="round")
    ax.add_patch(Polygon([(-0.3, -0.85), (0.3, -0.85), (0.45, -1.3), (-0.45, -1.3)],
                         fc="#4a5160", ec="none", transform=T, zorder=z))
    ax.add_patch(FancyBboxPatch((-1.0, -0.85), 2.0, 1.7, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=body, ec=edge, lw=lw * 0.9, transform=T, zorder=z + 0.1))
    ax.add_patch(Rectangle((-1.0, 0.45), 2.0, 0.4, fc=shade(body, 0.92), ec="none", transform=T,
                           zorder=z + 0.15, alpha=0.6))
    for x0 in (-1.2, 1.0):      # RCS pods at the two visible top corners
        ax.add_patch(Rectangle((x0, 0.5), 0.2, 0.28, fc=edge, ec="none", transform=T,
                               zorder=z + 0.2))


class Symbol(TextArea):
    """Math symbol whose box ends at its advance width. The PDF backend rounds
    a mathtext box up to whole points, which would open a gap of up to 1 pt
    before the comma or word that follows the symbol."""

    def get_bbox(self, renderer):
        bb = super().get_bbox(renderer)
        w = MATH.parse(self._text.get_text(), dpi=7200,
                       prop=self._text.get_fontproperties()).width / 100   # pt
        return Bbox.from_bounds(bb.x0, bb.y0, renderer.points_to_pixels(w), bb.height)


def rich(pieces, color=INK):
    """Label of '$...$' symbols at FM and words at FS, the words carrying
    their own spaces."""
    return HPacker(
        children=[Symbol(p, textprops=dict(fontsize=FM, color=color)) if p.startswith("$")
                  else TextArea(p, textprops=dict(fontsize=FS, color=color)) for p in pieces],
        align="baseline", pad=0, sep=0)
