"""Fig. 2 (voltage, current and discharge energy) and Fig. 3 (optical emission spectra)."""

from __future__ import annotations

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from .style import FONT_SIZE, TICK_SIZE, article_style

V_COLOR, I_COLOR, INSET_BG = "red", "blue", "#5cfcfc"
ANNOT = 12


def _shadow_box(ax, x, y, text):
    t = ax.text(x, y, text, transform=ax.transAxes, fontsize=ANNOT, ha="left", va="center", zorder=10,
                bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="black", lw=0.8))
    t.get_bbox_patch().set_path_effects([pe.SimplePatchShadow(offset=(5, -5), shadow_rgbFace="black", alpha=1.0),
                                         pe.Normal()])


def _waveform_panel(ax, d, v_lim, i_lim, v_major, i_major, v_grid):
    ax_i = ax.twinx()
    ax.plot(d.t_us, d.V_kV, color=V_COLOR, ls=(0, (6, 2, 1, 2)), lw=1.4, zorder=3)
    ax_i.plot(d.t_us, d.I_A, color=I_COLOR, ls="-", lw=1.4, zorder=3)
    ax.set_xlim(-1, 7)
    ax.set_ylim(*v_lim)
    ax_i.set_ylim(*i_lim)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(v_major))
    ax.yaxis.set_minor_locator(MultipleLocator(v_grid))
    ax_i.yaxis.set_major_locator(MultipleLocator(i_major))
    ax.grid(True, which="major", axis="x", color="0.45", ls=":", lw=0.8)
    ax.grid(True, which="both", axis="y", color="0.45", ls=":", lw=0.8)
    ax_i.grid(False)
    ax.set_xlabel("Time [µs]", fontsize=FONT_SIZE)
    ax.set_ylabel("Voltage [kV]", fontsize=FONT_SIZE)
    ax_i.set_ylabel("Current [A]", fontsize=FONT_SIZE)
    for a in (ax, ax_i):
        a.tick_params(labelsize=TICK_SIZE, direction="out")
    ax.tick_params(axis="y", which="minor", length=0)
    ax.set_zorder(ax_i.get_zorder() + 1)
    ax.patch.set_visible(False)


def figure_2(wave: dict[str, pd.DataFrame]) -> plt.Figure:
    """Voltage/current at the beginning (a) and end (b) of the batch; energy inset (c)."""
    with article_style("discharge"):
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(9.5, 6), dpi=150)
        _waveform_panel(ax_a, wave["low"], (-15, 15), (-0.75, 0.75), 5, 0.5, 5)
        _shadow_box(ax_a, 0.52, 0.83, "Initial (low) H$_2$O conductivity")
        ax_a.legend(handles=[Line2D([], [], color=V_COLOR, ls=(0, (6, 2, 1, 2)), lw=1.4, label="voltage"),
                             Line2D([], [], color=I_COLOR, ls="-", lw=1.4, label="current")],
                    loc="lower left", bbox_to_anchor=(0.20, 0.03), ncol=2, frameon=False, fontsize=TICK_SIZE,
                    handlelength=3, columnspacing=2)
        _waveform_panel(ax_b, wave["high"], (-1, 15), (-0.1, 1.5), 5, 0.5, 2.5)
        _shadow_box(ax_b, 0.14, 0.86, "Final (high) H$_2$O conductivity")
        for ax, lab in ((ax_a, "(a)"), (ax_b, "(b)")):
            ax.text(-0.115, 0.95, lab, transform=ax.transAxes, fontsize=FONT_SIZE + 2, ha="left", va="center")

        bg = ax_b.inset_axes([0.528, 0.12, 0.472, 0.88])
        bg.set_facecolor(INSET_BG)
        bg.set_xticks([])
        bg.set_yticks([])
        for s in bg.spines.values():
            s.set_visible(False)
        bg.set_zorder(5)
        ax_c = ax_b.inset_axes([0.60, 0.34, 0.37, 0.61])
        ax_c.set_zorder(6)
        en = wave["energy"]
        ax_c.plot(en.t_min, en.E_MJ, ls="none", marker="D", ms=6.5, mfc="#ffe600", mec="black", mew=0.8)
        ax_c.set_xlim(-5, 125)
        ax_c.set_ylim(-0.02, 0.42)
        ax_c.xaxis.set_major_locator(MultipleLocator(20))
        ax_c.yaxis.set_major_locator(MultipleLocator(0.1))
        ax_c.set_xlabel("Time [min]", fontsize=TICK_SIZE - 1, labelpad=2)
        ax_c.set_ylabel("Energy [MJ]", fontsize=TICK_SIZE - 1, labelpad=2)
        ax_c.tick_params(labelsize=TICK_SIZE - 2, direction="out", pad=2)
        ax_c.grid(False)
        ax_c.text(0.25, 0.80, "(c)", transform=ax_c.transAxes, fontsize=FONT_SIZE + 2, ha="center", va="center")
        fig.tight_layout(h_pad=1.2)
    return fig


# ---------------------------------------------------------------- Fig. 3
_COLOR = {"Positive": "blue", "Negative": "red"}
BANDS_UV = [("SPS(2,4)", 371.0, 0.7, "center"), ("SPS(1,3)", 375.5, 0.0, "center"),
            ("SPS(0,2)", 380.5, 1.4, "left"), ("SPS(4,7)", 385.8, 0.0, "center"),
            ("SPS(3,6)", 389.4, 0.0, "center"), ("FNS(0,0)", 391.4, 0.0, "center"),
            ("SPS(2,5)", 394.3, 0.0, "center"), ("SPS(1,4)", 399.8, 0.0, "center"),
            ("SPS(0,3)", 405.9, 0.0, "center")]
NORM_UV, NORM_NIR = 380.3, 777.3
FPS_HEADS = [727.3, 738.7, 750.4, 762.6, 774.0]


def _peak_height(d, wl0, half=0.6):
    m = (d.wavelength_nm >= wl0 - half) & (d.wavelength_nm <= wl0 + half)
    return float(np.nanmax(d.loc[m, ["Positive", "Negative"]].to_numpy()))


def _norm_marker(ax, wl0, half_w):
    ax.plot([wl0 - half_w, wl0 + half_w], [1.0, 1.0], color="black", lw=1)
    ax.annotate("", xy=(wl0, 1.0), xytext=(wl0, 1.09),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1, mutation_scale=10))


def _underlined(ax, text, x1, x2, y_line, x_arrow, y_tip):
    ax.plot([x1, x2], [y_line, y_line], color="black", lw=1)
    ax.text(0.5 * (x1 + x2), y_line + 0.015, text, ha="center", va="bottom", fontsize=11)
    ax.annotate("", xy=(x_arrow, y_tip), xytext=(x_arrow, y_line),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1, mutation_scale=12, shrinkA=0, shrinkB=0))


def _style_oes(ax, xlim, x_major, x_minor, ylim=(0, 1.1)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(MultipleLocator(x_major))
    ax.xaxis.set_minor_locator(MultipleLocator(x_minor))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.tick_params(labelsize=TICK_SIZE, direction="out")
    ax.set_xlabel("Wavelength [nm]", fontsize=FONT_SIZE)
    ax.set_ylabel("Intensity [a.u.]", fontsize=FONT_SIZE)
    leg = ax.legend(loc="upper right", fontsize=TICK_SIZE, frameon=True, fancybox=False, edgecolor="black",
                    framealpha=1, handlelength=2.2)
    leg.get_frame().set_linewidth(0.8)
    leg.get_frame().set_path_effects([pe.SimplePatchShadow(offset=(4, -4), shadow_rgbFace="black", alpha=1.0),
                                      pe.Normal()])


def figure_3(uv: pd.DataFrame, nir: pd.DataFrame) -> plt.Figure:
    """Normalised emission of both polarities: (a) N2 SPS / N2+ FNS, (b) O I, N I, N2 FPS."""
    with article_style("discharge"):
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(9.5, 6), dpi=150)
        for ax, d in ((ax_a, uv), (ax_b, nir)):
            for pol in ("Positive", "Negative"):
                ax.plot(d.wavelength_nm, d[pol], color=_COLOR[pol], lw=2, label=f"{pol} polarity")
        _style_oes(ax_a, (370, 409), 5, 1)
        for lab, wl0, dx, ha in BANDS_UV:
            y = 0.98 if lab == "SPS(0,2)" else _peak_height(uv, wl0) + 0.04
            ax_a.text(wl0 + dx, y, lab, ha=ha, va="bottom" if lab != "SPS(0,2)" else "top", fontsize=11)
        _norm_marker(ax_a, NORM_UV, 1.4)

        _style_oes(ax_b, (700, 875), 20, 5, ylim=(-0.03, 1.1))
        _underlined(ax_b, "O$^{I}$(3p $^{1}$D→3s $^{1}$D$^{0}$)", 703, 733, 0.25, 715.6, 0.11)
        _underlined(ax_b, "N$^{I}$(3p $^{4}$S$^{0}$→3s $^{4}$P)", 728, 758, 0.85, 746.8, 0.53)
        _underlined(ax_b, "O$^{I}$(3p $^{3}$F→3s $^{3}$D$^{0}$)", 784, 814, 0.25, 794.8, 0.09)
        _underlined(ax_b, "N$^{I}$(3p $^{4}$P$^{0}$→3s $^{4}$P)", 806, 834, 0.54, 821.6, 0.42)
        _underlined(ax_b, "O$^{I}$(3p $^{3}$P→3s $^{3}$S$^{0}$)", 830, 859, 0.34, 844.6, 0.27)
        _underlined(ax_b, "N$^{I}$(3p $^{4}$D$^{0}$→3s $^{4}$P)", 846, 874, 0.54, 868.0, 0.30)
        ax_b.text(782, 0.95, "O$^{I}$(3p $^{5}$P→3s $^{5}$S$^{0}$)", ha="left", va="bottom", fontsize=11)
        ax_b.annotate("", xy=(778.5, 0.93), xytext=(814, 0.93),
                      arrowprops=dict(arrowstyle="-|>", color="black", lw=1, mutation_scale=14))
        _norm_marker(ax_b, NORM_NIR, 2.8)
        ax_b.plot([720, FPS_HEADS[-1]], [0.60, 0.60], color="black", lw=1.2, ls=(0, (1.5, 1.5)))
        for h in FPS_HEADS:
            ax_b.plot([h, h], [0.56, 0.64], color="black", lw=1)
        ax_b.text(763, 0.67, "FPS(Δν = +3)", ha="center", va="bottom", fontsize=11)
        for ax, lab in ((ax_a, "a)"), (ax_b, "b)")):
            ax.text(-0.075, 1.04, lab, transform=ax.transAxes, fontsize=FONT_SIZE + 2, ha="left", va="center")
        fig.tight_layout(h_pad=0.6)
    return fig
