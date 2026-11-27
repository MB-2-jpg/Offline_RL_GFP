"""Shared figure style and palette.

Colour choices follow the rules the figures need rather than taste:

  * eta spans decades and is *ordered*, so it is encoded with a single-hue
    sequential ramp (light = smooth guidance, dark = sharp guidance), never a
    rainbow and never a categorical cycle.
  * the few named series (actor vs VaBC, or one controller vs another) use a
    fixed categorical order from a CVD-validated palette, assigned by identity
    and never re-assigned when a plot shows fewer series.
  * grid and spines are recessive; marks are thin; legends are always present
    when more than one series is drawn.
"""

import matplotlib as mpl

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

#: CVD-validated categorical order. The first three slots are safe for any
#: pairing; past three, prefer facets over more hues.
CATEGORICAL = [
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#4a3aa7",  # 7 violet
    "#e34948",  # 8 red
]

#: Fixed roles, so a series keeps its colour across every figure.
ROLE = {
    "actor": CATEGORICAL[0],
    "vabc": CATEGORICAL[1],
    "constant": CATEGORICAL[0],
    "spread": CATEGORICAL[2],
    "target_sharpness": CATEGORICAL[1],
    "target_ess": CATEGORICAL[4],
    "anneal": CATEGORICAL[6],
    "oscillate": CATEGORICAL[7],
    "relative_mass": CATEGORICAL[3],
    "policy_gap": CATEGORICAL[5],
    "policy_dispersion": CATEGORICAL[6],
    "fql": "#52514e",      # the eta=0 limit: a reference line, not a series
    "paper": "#0b0b0b",
    "data": "#8a8984",
}

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8984"
GRID = "#e4e3df"

#: Single-hue sequential ramp for eta (light -> dark == smooth -> sharp).
ETA_CMAP = LinearSegmentedColormap.from_list(
    "eta_blue", ["#cfe0f5", "#7eaae8", "#2a78d6", "#1b4e8c", "#102c4f"]
)


def style():
    """Apply the figure style. Call once at the top of a notebook."""
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "legend.labelcolor": INK_SECONDARY,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "lines.solid_capstyle": "round",
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 9.5,
        }
    )


def eta_colors(etas, cmap=ETA_CMAP):
    """Map a list of etas to the sequential ramp, in log space.

    eta == 0 (guidance off) is not on the temperature scale at all, so it is
    returned as the neutral reference colour.
    """
    etas = list(etas)
    pos = [e for e in etas if e > 0]
    if not pos:
        return {e: ROLE["fql"] for e in etas}
    lo, hi = np.log10(min(pos)), np.log10(max(pos))
    span = max(hi - lo, 1e-9)
    out = {}
    for e in etas:
        if e <= 0:
            out[e] = ROLE["fql"]
        else:
            out[e] = cmap(0.12 + 0.88 * (np.log10(e) - lo) / span)
    return out


def eta_label(eta):
    """Axis/legend label for an eta value."""
    if eta == 0:
        return r"$\eta\!=\!0$ (off, = FQL)"
    return rf"$\eta\!=\!10^{{{int(round(np.log10(eta)))}}}$"


def annotate_regimes(ax, y=0.97):
    """Mark the paper's three filtering regimes (its Fig. 2) on a log-eta axis."""
    for lo, hi, text in (
        (1e-8, 1e-5, "strong\nfiltering"),
        (1e-5, 1e-1, "moderate"),
        (1e-1, 1e2, "soft\nfiltering"),
    ):
        ax.axvspan(lo, hi, color=INK, alpha=0.025, lw=0)
        ax.text(
            np.sqrt(lo * hi), y, text, transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=7.5, color=INK_MUTED, linespacing=1.2,
        )
    for x in (1e-5, 1e-1):
        ax.axvline(x, color=GRID, lw=0.8, zorder=0)


def finish(ax, title=None, xlabel=None, ylabel=None, legend=None):
    """Apply titles/labels and a legend when more than one series is drawn."""
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    handles, labels = ax.get_legend_handles_labels()
    if legend is None:
        legend = len(labels) > 1
    if legend and labels:
        ax.legend(loc="best")
    return ax
