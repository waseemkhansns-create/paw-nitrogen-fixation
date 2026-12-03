"""Figs. 4–8: single-salt dilution series, calibration, conductivity check, ε(λ) and the 1:1 mixture."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from ..calibration import AbsorptivitySpectrum, PeakCalibration
from .style import ANNOT_COLOR, ANNOT_SIZE, HALO, LEGEND_PROP, TICK_SIZE, article_style, label_axes

#: panel layout of the two dilution-series figures (Fig. 4a nitrate, 4b nitrite)
SERIES_LAYOUT = {
    "NO3": dict(full_xlim=(230, 400), full_ylim=(-0.1, 1.75), limit_line_to_nm=290, limit_label="text",
                zoom_xlim=(260, 380), zoom_ylim=(-0.015, 0.3), shade_baseline=True),
    "NO2": dict(full_xlim=(230, 520), full_ylim=(-0.1, 3.0), limit_line_to_nm=350, limit_label="arrow",
                zoom_xlim=(300, 420), zoom_ylim=(-0.03, 1.0), shade_baseline=False),
}


def figure_4(axis_nm: np.ndarray, spectra: np.ndarray, conc_mM: np.ndarray, *, species: str, label: str,
             peak_nm: float, a_max: float, baseline_window_nm=None) -> plt.Figure:
    """Dilution series: full range (left) and zoom on the n→π* band (right). ``spectra`` is
    (n_pixels, n_standards) smoothed absorbance, standards in increasing number."""
    lay = SERIES_LAYOUT[species]
    with article_style():
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), dpi=150)
        cmap = plt.get_cmap("plasma")
        order = np.argsort(-np.arange(len(conc_mM)))           # highest standard number first
        for i, j in enumerate(order):
            c = cmap(i / max(len(order) - 1, 1))
            for ax in axes:
                ax.plot(axis_nm, spectra[:, j], color=c, ls="-", lw=2,
                        label=f"{conc_mM[j]:>5.1f}" if ax is axes[0] else None)
        ax = axes[0]
        x0, x1 = lay["full_xlim"]
        ax.axhline(a_max, c="red", lw=2, ls=":", xmax=(lay["limit_line_to_nm"] - x0) / (x1 - x0))
        if lay["limit_label"] == "text":
            ax.text(232, a_max + 0.04, f"A = {a_max:g} (stray-light limit)", ha="left", fontsize=ANNOT_SIZE,
                    color="red", path_effects=HALO)
        else:
            ax.annotate(f"A = {a_max:g}\n(stray-light limit)", xy=(lay["limit_line_to_nm"], a_max),
                        xytext=(405, 0.25), fontsize=ANNOT_SIZE, color="red", ha="left", va="center",
                        path_effects=HALO,
                        arrowprops=dict(arrowstyle="->", color="red", lw=1.2, shrinkA=2, shrinkB=2))
        ax.set(xlim=lay["full_xlim"], ylim=lay["full_ylim"])
        ax.set_title("Full dilution series", fontsize=TICK_SIZE, fontweight="bold")
        h, lab = ax.get_legend_handles_labels()
        ax.legend(h[::-1], lab[::-1], prop=LEGEND_PROP, frameon=False, loc="upper right", ncol=2,
                  handlelength=1.6, columnspacing=1.0, title=f"[{label}] (mM)",
                  title_fontproperties={**LEGEND_PROP, "weight": "bold"})
        ax = axes[1]
        ax.axvline(peak_nm, c="green", lw=2, ls="-.")
        if lay["shade_baseline"] and baseline_window_nm is not None:
            ax.axvspan(*baseline_window_nm, color="black", alpha=0.10, lw=0)
        ax.set(xlim=lay["zoom_xlim"], ylim=lay["zoom_ylim"])
        ax.set_title(f"{label} $n\\rightarrow\\pi^*$ band ({peak_nm:.0f} nm)", fontsize=TICK_SIZE, fontweight="bold")
        for ax in axes:
            label_axes(ax, "Wavelength (nm)", "Absorbance")
        fig.tight_layout()
    return fig


def figure_5(cals: list[PeakCalibration], labels: dict[str, str]) -> plt.Figure:
    """Beer–Lambert calibration at the band maximum, standards inside the linear range only."""
    with article_style():
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), dpi=150)
        for ax, cal in zip(axes, cals):
            x, y = cal.conc_mM[cal.used] / 1e3, cal.a_peak[cal.used]
            f = cal.fit
            ax.plot(x, y, "o", ms=9, color="red", markeredgecolor="white", markeredgewidth=1.3, zorder=3,
                    label="Measured data")
            xf = np.linspace(x.min(), x.max(), 200)
            ax.plot(xf, f["slope"] * xf + f["intercept"], "-", color="blue", lw=2, zorder=2,
                    label=f"$A$ = {f['slope']:.3f}$c$ {f['intercept']:+.3f}\n$R^2$ = {f['r2']:.3f}")
            ax.set(xlim=(-0.002, x.max() * 1.12), ylim=(-0.05, max(y.max() * 1.12, 0.1)))
            lab = labels[cal.species]
            label_axes(ax, f"{lab} concentration (M)", f"Absorbance at {cal.wavelength_nm:.1f} nm",
                       f"{lab} calibration")
            ax.legend(prop=LEGEND_PROP, frameon=False, loc="upper left", handlelength=1.6, labelspacing=0.9)
        fig.tight_layout()
    return fig


def figure_6(panels: list[tuple[str, float, pd.DataFrame, dict]], labels: dict[str, str]) -> plt.Figure:
    """Absorbance at the band maximum against conductivity. ``panels``: (species, λ, data, fit)."""
    with article_style():
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), dpi=150)
        for ax, (sp, lam, df, fit) in zip(axes, panels):
            x, y = df.conductivity_uS_cm.to_numpy(), df.absorbance.to_numpy()
            ax.plot(x, y, "o", ms=9, color="red", markeredgecolor="white", markeredgewidth=1.3, zorder=3,
                    label="Measured data")
            xf = np.linspace(x.min(), x.max(), 200)
            ax.plot(xf, fit["slope"] * xf + fit["intercept"], "-", color="blue", lw=2, zorder=2,
                    label=f"$A$ = {fit['slope']:.2e}$\\sigma$ {fit['intercept']:+.4f}\n$R^2$ = {fit['r2']:.4f}")
            ax.set(xlabel="Conductivity $\\sigma$ (µS/cm)", ylabel=f"Absorbance at {lam:.1f} nm")
            ax.set_title(f"{labels[sp]} A vs conductivity", fontsize=TICK_SIZE, fontweight="bold")
            ax.tick_params(labelsize=TICK_SIZE)
            ax.legend(prop=LEGEND_PROP, frameon=False, loc="upper left", handlelength=1.6, labelspacing=0.9)
        fig.tight_layout()
    return fig


def figure_7(eps_no2: AbsorptivitySpectrum, eps_no3: AbsorptivitySpectrum, fit_window_nm, *,
             x_range_nm=(250, 450)) -> plt.Figure:
    """Measured molar-absorptivity spectra; grey: CLS fit window."""
    with article_style():
        fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)
        ax.axvspan(*fit_window_nm, color="grey", alpha=0.12, lw=0, zorder=0,
                   label=f"CLS fit range ({fit_window_nm[0]:.0f}–{fit_window_nm[1]:.0f} nm)")
        for e, color, lab in ((eps_no2, "red", r"$\varepsilon$(NO$_2^-$)"), (eps_no3, "blue", r"$\varepsilon$(NO$_3^-$)")):
            m = e.axis_nm >= x_range_nm[0]
            ax.plot(e.axis_nm[m], e.epsilon[m], color=color, ls="-", lw=2, zorder=3, label=lab)
        ax.set_xlim(*x_range_nm)
        # y range set by the bands inside the fit window, so the steep tail below 265 nm is clipped
        eps_max = max(np.nanmax(e.epsilon[(e.axis_nm >= fit_window_nm[0]) & (e.axis_nm <= fit_window_nm[1])])
                      for e in (eps_no2, eps_no3))
        ax.set_ylim(0, eps_max * 1.30)
        ylo, yhi = ax.get_ylim()
        for e, txt, tx in ((eps_no3, f"NO$_3^-$ $n\\rightarrow\\pi^*$ ({eps_no3.peak_nm:.0f} nm)", eps_no3.peak_nm - 15),
                           (eps_no2, f"NO$_2^-$ $n\\rightarrow\\pi^*$ ({eps_no2.peak_nm:.0f} nm)", eps_no2.peak_nm + 50)):
            py = float(np.interp(e.peak_nm, e.axis_nm, e.epsilon)) * 1.02
            ax.annotate(txt, xy=(e.peak_nm, py), xytext=(tx, ylo + 0.62 * (yhi - ylo)), fontsize=ANNOT_SIZE,
                        color=ANNOT_COLOR, ha="center", path_effects=HALO,
                        arrowprops=dict(arrowstyle="->", color=ANNOT_COLOR, lw=1.2))
        label_axes(ax, "Wavelength (nm)", r"Molar absorptivity $\varepsilon$ (M$^{-1}$ cm$^{-1}$)")
        ax.legend(prop=LEGEND_PROP, frameon=False, loc="upper right", ncol=1, handlelength=1.6)
        fig.tight_layout()
    return fig


def figure_8a(axis_nm: np.ndarray, spectra: np.ndarray, conc_mM: np.ndarray, *, a_ceiling: float,
              peaks_nm: dict[str, float]) -> plt.Figure:
    """1:1 mixture dilution series: full range and zoom on both bands."""
    c_no2, c_no3 = "#c0392b", "#2980b9"
    with article_style():
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), dpi=150)
        cmap = plt.get_cmap("plasma")
        order = np.argsort(-np.arange(len(conc_mM)))
        for i, j in enumerate(order):
            c = cmap(i / max(len(order) - 1, 1))
            for ax in axes:
                ax.plot(axis_nm, spectra[:, j], color=c, ls="-", lw=2,
                        label=f"{conc_mM[j]:>5.1f}" if ax is axes[0] else None)
        ax = axes[0]
        xlim = (230, 520)
        ax.axhline(a_ceiling, c="red", lw=2, ls=":", xmax=(300 - xlim[0]) / (xlim[1] - xlim[0]))
        ax.annotate(f"A = {a_ceiling:g}\n(stray-light limit)", xy=(300, a_ceiling), xytext=(405, 0.55),
                    fontsize=ANNOT_SIZE, color="red", ha="left", va="center", path_effects=HALO,
                    arrowprops=dict(arrowstyle="->", color="red", lw=1.2, shrinkA=2, shrinkB=2))
        ax.set(xlim=xlim, ylim=(-0.1, 2.5))
        ax.set_title("Full mixture dilution series", fontsize=TICK_SIZE, fontweight="bold")
        h, lab = ax.get_legend_handles_labels()
        ax.legend(h[::-1], lab[::-1], prop=LEGEND_PROP, frameon=False, loc="upper right", ncol=2, handlelength=1.6,
                  columnspacing=1.0, title="[NO$_2^-$] = [NO$_3^-$] (mM)",
                  title_fontproperties={**LEGEND_PROP, "weight": "bold"})
        ax = axes[1]
        ax.axvline(peaks_nm["NO2"], c=c_no2, lw=2, ls="-.")
        ax.axvline(peaks_nm["NO3"], c=c_no3, lw=2, ls="-.")
        ax.set(xlim=(260, 420), ylim=(-0.01, 0.4))
        ax.set_title(f"$n\\rightarrow\\pi^*$ bands ({peaks_nm['NO3']:.0f} / {peaks_nm['NO2']:.0f} nm)",
                     fontsize=TICK_SIZE, fontweight="bold")
        ax.text(peaks_nm["NO2"] + 3, 0.375, "NO$_2^-$", color=c_no2, fontsize=ANNOT_SIZE, ha="left", va="top",
                path_effects=HALO)
        ax.text(peaks_nm["NO3"] - 3, 0.375, "NO$_3^-$", color=c_no3, fontsize=ANNOT_SIZE, ha="right", va="top",
                path_effects=HALO)
        for ax in axes:
            label_axes(ax, "Wavelength (nm)", "Absorbance")
        fig.tight_layout()
    return fig


def figure_8b(results: pd.DataFrame) -> plt.Figure:
    """Expected and CLS-fitted concentrations of the mixture standards inside the linear range."""
    res = results[results.used].reset_index(drop=True)
    x, w = np.arange(len(res)), 0.25
    with article_style():
        fig, ax = plt.subplots(figsize=(9.5, 4), dpi=150)
        kw = dict(width=w, edgecolor="white", linewidth=0.8, zorder=3)
        ax.bar(x - w, res.expected_mM, color="green", label="Expected (1:1 mixture)", **kw)
        ax.bar(x, res.NO2_mM, color="red", label="NO$_2^-$ (CLS-fitted)", **kw)
        ax.bar(x + w, res.NO3_mM, color="blue", label="NO$_3^-$ (CLS-fitted)", **kw)
        ax.set_yscale("log")
        ax.set_ylim(0.3, 150)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:.2f}" for v in res.expected_mM])
        label_axes(ax, "Expected concentration (mM)", "Concentration (mM)")
        ax.legend(prop=LEGEND_PROP, frameon=False, loc="upper right", ncol=1, handlelength=1.6)
        fig.tight_layout()
    return fig
