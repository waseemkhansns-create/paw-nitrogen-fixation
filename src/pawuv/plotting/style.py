"""Shared article style: 9.5 in wide figures, 14 pt axis labels, 12 pt ticks and panel titles,
11 pt grey annotations with a white halo, frameless DejaVu Sans Mono legends."""

from __future__ import annotations

from contextlib import contextmanager

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt

WIDTH_IN = 9.5
FONT_SIZE, TICK_SIZE, ANNOT_SIZE = 14, 12, 11
LEGEND_PROP = {"family": "DejaVu Sans Mono", "size": 10}
ANNOT_COLOR = "#52514e"
HALO = [pe.withStroke(linewidth=3, foreground="white")]

#: method colours of the PI-CNN comparison
METHOD_COLORS = {"NO2": "#c0392b", "NO3": "#2471a3", "cnn": "#d35400", "hyb": "#7d3c98", "cls": "#1e8449",
                 "grey": "#7f8c8d"}
#: distinct series colours of the monitoring figures, assigned in plot order
SERIES_COLORS = ["#e41a1c", "#1f77b4", "#2ca02c", "#000000", "#e7298a", "#ff7f0e", "#8c564b", "#9467bd",
                 "#17becf", "#bcbd22"]

_BASE = {"figure.dpi": 130, "font.size": 11, "axes.grid": True, "grid.alpha": 0.25,
         "axes.spines.top": False, "axes.spines.right": False}
_MONITORING = {"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
               "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.edgecolor": "#8a8984",
               "axes.labelcolor": "#2b2b2a", "xtick.color": "#52514e", "ytick.color": "#52514e",
               "lines.linewidth": 1.6, "legend.frameon": False, "font.size": 10}
_DISCHARGE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
              "mathtext.default": "regular", "axes.grid": False, "axes.spines.top": True, "axes.spines.right": True}

STYLES = {"base": _BASE, "monitoring": _MONITORING, "discharge": _DISCHARGE}


@contextmanager
def article_style(kind: str = "base"):
    """Temporarily apply one of the article styles (``base``, ``monitoring``, ``discharge``)."""
    with plt.rc_context(STYLES[kind]):
        yield


def label_axes(ax, xlabel: str | None = None, ylabel: str | None = None, title: str | None = None) -> None:
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FONT_SIZE)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FONT_SIZE)
    if title:
        ax.set_title(title, fontsize=TICK_SIZE, fontweight="bold")
    ax.tick_params(labelsize=TICK_SIZE)


def annotate_band(ax, text: str, xy: tuple[float, float], xytext: tuple[float, float], fontsize: int = ANNOT_SIZE):
    """Grey band label with an arrow and a white halo."""
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=fontsize, color=ANNOT_COLOR, ha="center",
                path_effects=HALO, arrowprops=dict(arrowstyle="->", color=ANNOT_COLOR, lw=1.2))
