"""Fig. 11: PAW produced without and with the passive cooler — spectra, CLS fits and the repeat."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..quantification import MOLAR_MASS_G_MOL, RunAnalysis
from ..wavelength import window
from .style import LEGEND_PROP, annotate_band, article_style, label_axes

COOLER_COLOR = {1: "#e41a1c", 4: "#1f77b4"}


def figure_11(run_a: RunAnalysis, summary_a: pd.DataFrame, summary_b: pd.DataFrame, samples: dict[int, str], *,
              fit_window_nm, s_r_mM: float, run_labels=("first", "week later"),
              x_range=(245, 420), y_range=(-0.02, 0.17)) -> plt.Figure:
    """Top: absorbance of the two samples (first measurement). Bottom: CLS fits of both and the
    nitrate concentration of both measurements (error bars: replicate SD, else pooled s_r)."""
    m_no3 = MOLAR_MASS_G_MOL["NO3"]
    steps = list(samples)
    file_of = {int(r.step): r.file for _, r in run_a.session.series.drop_duplicates("step").iterrows()}
    x = run_a.axis_nm
    tidy = run_a.tidy[run_a.tidy.species == "NO3"].drop_duplicates("step").set_index("step")
    w = window(x, *fit_window_nm)
    ymin = min(float(np.nanmin(run_a.absorbance[file_of[s]][w])) for s in steps)
    ymax = max(float(np.nanmax(run_a.absorbance[file_of[s]][w])) for s in steps)
    pad = (ymax - ymin) * 0.12

    with article_style():
        fig, axs = plt.subplot_mosaic([["spec", "spec", "spec"], ["cls1", "cls2", "bar"]], figsize=(9.5, 5.5),
                                      dpi=150, gridspec_kw={"height_ratios": [1.15, 1.0],
                                                            "width_ratios": [1.0, 1.0, 0.85]})
        # ---- spectra
        ax = axs["spec"]
        for s in steps:
            ax.plot(x, run_a.absorbance[file_of[s]], color=COOLER_COLOR[s], lw=2,
                    label=f"{samples[s].replace('cooler', 'passive stainless-steel cooler')}")
        ax.set_xlim(*x_range)
        ax.set_ylim(*y_range)
        ylo, yhi = ax.get_ylim()
        for txt, wl0, tx, ty in (("NO$_3^-$ $n\\rightarrow\\pi^*$ (302 nm)", 302, 302, 0.88),
                                 ("HNO$_2$ vibronic band", 365, 365, 0.45)):
            peak = max(float(run_a.absorbance[file_of[s]][np.argmin(np.abs(x - wl0))]) for s in steps)
            annotate_band(ax, txt, (wl0, peak * 1.02), (tx, ylo + ty * (yhi - ylo)))
        label_axes(ax, "Wavelength (nm)", "Absorbance")
        ax.legend(prop=LEGEND_PROP, frameon=False, loc="upper right", handlelength=1.6)

        # ---- CLS panels
        axs["cls2"].sharey(axs["cls1"])
        axs["cls2"].tick_params(labelleft=False)
        for key, s in zip(("cls1", "cls2"), steps):
            ax = axs[key]
            fit = run_a.cls[file_of[s]]
            ax.plot(x[w], run_a.absorbance[file_of[s]][w], color=COOLER_COLOR[s], lw=2)
            row = tidy.loc[s]
            conc = (f"= {row.c_cls_mM * m_no3:.0f} mg/L" if row.detected
                    else f"< {row.LOD_mM * m_no3:.0f} mg/L (n.d.)")
            ax.plot(fit.fit_axis_nm, fit.fitted, color="black", lw=2,
                    label=f"CLS fit\nNO$_3^-$ {conc}\nR$^2$ = {fit.r2:.4f}")
            ax.legend(prop=LEGEND_PROP, frameon=False, loc="upper right", handlelength=1.6, labelspacing=0.35)
            ax.set_xlim(*fit_window_nm)
            ax.set_ylim(ymin - pad, ymax + pad)
            label_axes(ax, "Wavelength (nm)", None, samples[s])
        axs["cls1"].set_ylabel("Absorbance", fontsize=14)

        # ---- first vs repeat
        ax = axs["bar"]
        xs, wid, all_v = np.arange(len(steps), dtype=float), 0.38, []
        for j, (summ, style, lod_ls) in enumerate(((summary_a, "open", "--"), (summary_b, "filled", "-"))):
            sm = summ[summ.species == "NO3"].set_index("step")
            off = (j - 0.5) * (wid + 0.02)
            vals, errs = [], []
            for i, s in enumerate(steps):
                v = float(sm.loc[s, "c_cls_mM"]) * m_no3
                sd = float(sm.loc[s, "c_cls_mM_sd"])
                sd = sd if np.isfinite(sd) else s_r_mM
                vals.append(v)
                errs.append(sd * m_no3)
                c = COOLER_COLOR[s]
                kw = (dict(facecolor="white", edgecolor=c, linewidth=1.8) if style == "open"
                      else dict(facecolor=c, edgecolor=c, linewidth=1.0))
                ax.bar(xs[i] + off, v, width=wid, zorder=3, **kw)
            ax.errorbar(xs + off, vals, yerr=errs, fmt="none", ecolor="0.25", elinewidth=1.2, capsize=3.5, zorder=5)
            all_v += vals
            ax.axhline(float(sm.LOD_mM.iloc[0]) * m_no3, color="0.35", ls=lod_ls, lw=1.2, zorder=6)
        ax.set_ylim(0, max(all_v) * 1.55)
        ax.set_xticks(xs)
        ax.set_xticklabels([samples[s].replace(" cooler", "") for s in steps])
        label_axes(ax, "Cooler", "NO$_3^-$ (mg/L)", "Reproducibility test")
        ax.grid(False, axis="x")
        ax.legend(handles=[Patch(facecolor="white", edgecolor="0.25", linewidth=1.8, label=run_labels[0]),
                           Patch(facecolor="0.25", edgecolor="0.25", label=run_labels[1]),
                           Line2D([], [], color="0.35", ls="--", lw=1.2, label="LOD")],
                  prop=LEGEND_PROP, frameon=False, loc="upper left", handlelength=1.6)
        fig.tight_layout()
    return fig
