"""One shared look for every report figure (static PNGs for the report/slides).

Palette = the validated reference categorical order (blue, orange, aqua, ...).
Charts with >= 4 categories either use one colour (single series) or emphasis
(highlight PRAMANA, grey the rest) instead of cycling hues.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA = SERIES[0], SERIES[1], SERIES[2]
MUTED = "#c4c4c4"          # de-emphasised marks
INK = "#191919"            # primary text
INK2 = "#666666"           # secondary text (ticks, axis titles, legend)
GRID = "#e7e7e7"           # hairline gridlines
AXIS = "#c2c2c2"           # baseline / axis
STATUS = {"ACCEPT": "#0aac23", "REVIEW": "#fbb315", "FLAG": "#dc3c3d"}


def apply():
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
        }
    )


def hbar(ax, labels, values, colors, fmt="{:.1f}", xlabel=None, title=None):
    """Thin horizontal bars with the value at the tip (selective labelling)."""
    y = range(len(labels))
    ax.barh(list(y), values, height=0.42, color=colors, edgecolor="none")
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    span = max(values) if len(values) else 1
    for yi, v in zip(y, values):
        ax.text(v + span * 0.01, yi, fmt.format(v), va="center", ha="left", color=INK, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)
    return ax
