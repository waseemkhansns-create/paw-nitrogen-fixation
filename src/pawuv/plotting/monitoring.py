"""Fig. 9 (PAW during the treatment) and Fig. 10 (PAW during storage)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..monitoring import exponential_decay
from .style import LEGEND_PROP, annotate_band, article_style, label_axes


def _spectra_panel(ax, traces: list[dict], header: str, x_range, y_range, annotations, annot_size: int = 11):
    """``traces``: dict(wl, A, color, ls, label); ``annotations``: (text, λ arrow, x text, y text or None,
    peak absorbance)."""
    ax.plot([], [], color="none", label=header)              # column header as first legend row
    for t in traces:
        ax.plot(t["wl"], t["A"], color=t["color"], ls=t["ls"], lw=2, label=t["label"])
    ax.set_xlim(*x_range)
    if y_range is not None:
        ax.set_ylim(*y_range)
    ylo, yhi = ax.get_ylim()
    for txt, wl0, tx, ty_frac, peak in annotations:
        py = peak * 1.02
        ty = py + 0.10 * (yhi - ylo) if ty_frac is None else ylo + ty_frac * (yhi - ylo)
        annotate_band(ax, txt, (wl0, py), (tx, ty), fontsize=annot_size)
    label_axes(ax, "Wavelength (nm)", "Absorbance")
    leg = ax.legend(prop=LEGEND_PROP, frameon=False, loc="upper right", ncol=1, handlelength=1.6)
    leg.get_texts()[0].set_fontweight("bold")
    return leg


def _points_and_fit(ax, t, y, model, label, title, ylabel, loc):
    ax.plot(t, y, "o", ms=8, color="red", markeredgecolor="white", markeredgewidth=1.2, zorder=3,
            label="Measured data")
    tf = np.linspace(np.min(t), np.max(t), 200)
    ax.plot(tf, model(tf), "-", color="blue", lw=2, zorder=2, label=label)
    label_axes(ax, "Treatment time (min)", ylabel, title)
    ax.legend(prop=LEGEND_PROP, frameon=False, loc=loc, handlelength=1.6)


def figure_9(traces: list[dict], annotations: list[tuple], water: pd.DataFrame, cond_fit: dict, ph_fit: dict, *,
             x_range, y_range) -> plt.Figure:
    """Top: absorbance during the treatment. Bottom: conductivity (linear fit) and pH (exponential fit)
    against treatment time. ``water`` has t_min, conductivity_uS_cm, pH."""
    with article_style():
        fig = plt.figure(figsize=(9.5, 9.5), dpi=150)
        gs = fig.add_gridspec(2, 2, height_ratios=[5.5, 4], hspace=0.30)
        ax_top, ax_c, ax_p = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
        header = f"{'Treatment time':<15} {'cond. µS/cm':>11}   {'pH':>4}"
        _spectra_panel(ax_top, traces, header, x_range, y_range, annotations)

        c = water.dropna(subset=["conductivity_uS_cm"])
        _points_and_fit(ax_c, c.t_min, c.conductivity_uS_cm, lambda x: cond_fit["slope"] * x + cond_fit["intercept"],
                        f"$\\sigma$ = {cond_fit['slope']:.2f}$t$ {cond_fit['intercept']:+.1f}\n$R^2$ = {cond_fit['r2']:.3f}",
                        "Conductivity", "Conductivity (µS/cm)", "lower right")
        p = water.dropna(subset=["pH"])
        _points_and_fit(ax_p, p.t_min, p.pH, lambda x: exponential_decay(x, ph_fit["a"], ph_fit["tau"], ph_fit["c"]),
                        f"$pH$ = {ph_fit['a']:.2f}e$^{{-t/{ph_fit['tau']:.0f}}}$ {ph_fit['c']:+.2f}\n$R^2$ = {ph_fit['r2']:.3f}",
                        "pH", "pH", "upper right")
    return fig


def figure_10(traces: list[dict], annotations: list[tuple], *, x_range, y_range) -> plt.Figure:
    """Absorbance during storage; solid = room temperature, dotted = refrigerator."""
    with article_style():
        fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)
        header = f"{'Time after treatm.':<18} {'cond. µS/cm':>11}  {'pH':>5}"
        leg = _spectra_panel(ax, traces, header, x_range, y_range, annotations, annot_size=10)
        ylo, yhi = ax.get_ylim()
        ax.legend([Line2D([], [], color="#52514e", ls="-", lw=2), Line2D([], [], color="#52514e", ls=":", lw=2)],
                        ["solid = stored at room temperature", "dotted = stored in a refrigerator"], fontsize=10,
                        frameon=True, framealpha=0.9, edgecolor="#cccccc", facecolor="white", loc="lower center",
                        bbox_to_anchor=(300, ylo + 0.85 * (yhi - ylo)), bbox_transform=ax.transData, handlelength=1.6)
        ax.add_artist(leg)
        fig.tight_layout()
    return fig
