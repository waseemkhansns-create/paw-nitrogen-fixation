"""Fig. 12 (nitrate in six PAW samples, three read-outs), Fig. B.1 (holdout mixture) and
Fig. B.2 (PAW reconstructions and residuals)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.container import BarContainer
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from ..quantification import MOLAR_MASS_G_MOL
from .style import FONT_SIZE, LEGEND_PROP, TICK_SIZE, article_style, label_axes
from .style import METHOD_COLORS as C

M_NO3 = MOLAR_MASS_G_MOL["NO3"]


def figure_12(readout: pd.DataFrame, codes: list[str], descriptions: dict[str, str], lod_no3_cnn_mM: float) -> plt.Figure:
    """Nitrate (mg/L) by PI-CNN, PI-CNN + LS and CLS; error bars = standard uncertainties."""
    xx = np.arange(len(readout))
    with article_style():
        fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)
        for off, code, col, name in ((-0.27, "CNN", "cnn", "PI-CNN"), (0.0, "HYB", "hyb", "PI-CNN + LS"),
                                     (0.27, "CLS", "cls", "CLS")):
            err = readout[f"NO3_{code}_u" if code != "CLS" else "NO3_CLS_se"]
            ax.bar(xx + off, M_NO3 * readout[f"NO3_{code}_mM"], 0.27, yerr=M_NO3 * err, color=C[col], capsize=3,
                   label=name)
        ax.axhline(M_NO3 * lod_no3_cnn_mM, color=C["NO3"], ls="--", lw=1.2,
                   label=f"NO₃⁻ LOD (PI-CNN) {M_NO3 * lod_no3_cnn_mM:.1f} mg/L")
        ax.set_xticks(xx, codes)
        ax.set(ylabel="NO₃⁻ (mg/L)", ylim=(-0.3 * M_NO3, 1.45 * M_NO3 * readout.NO3_CNN_mM.max()))
        for cont in ax.containers:
            if isinstance(cont, BarContainer):
                ax.bar_label(cont, fmt="%.0f", fontsize=10, padding=2, rotation=45)
        h, lab = ax.get_legend_handles_labels()
        ax.add_artist(ax.legend(h, lab, ncol=1, loc="upper right", fontsize=8.5))
        code_text = "\n".join(f"{c}: {descriptions[c]}" for c in codes)
        ax.legend([Line2D([], [], color="none")], [code_text], loc="upper left", bbox_to_anchor=(-0.04, 1.0),
                  fontsize=8.5, labelspacing=0.9, frameon=False)
        fig.tight_layout()
    return fig


def figure_b1(m: pd.DataFrame) -> plt.Figure:
    """Holdout 1:1 mixture: parity, fitted NO2-/NO3- ratio and recovery of both anions."""
    species = (("NO2", "NO₂⁻", "o"), ("NO3", "NO₃⁻", "s"))
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    r = m.in_range
    mi = m[r]
    with article_style():
        fig, axes = plt.subplots(1, 3, figsize=(9.5, 4), dpi=150)
        # a) parity
        ax, x = axes[0], m.expected_mM[r]
        for sp, lab, mk in species:
            filled = sp == "NO2"
            ax.errorbar(x, m[f"{sp}_CNN_mM"][r], yerr=m[f"{sp}_CNN_u"][r], fmt=mk, ms=7, color=C[sp],
                        mfc=C[sp] if filled else "white", mew=1.5, capsize=2, elinewidth=1,
                        label=f"{lab} PI-CNN", zorder=3)
            ax.plot(x, m[f"{sp}_HYB_mM"][r], "d", ms=6, color=C["hyb"], mew=1.5, mfc=C["hyb"] if filled else "white",
                    alpha=0.9, label=f"{lab} PI-CNN + LS", zorder=4)
            ax.plot(x, m[f"{sp}_CLS_mM"][r], "x", ms=7, mew=1.5, color=C[sp], label=f"{lab} CLS", zorder=5)
        vals = [x.to_numpy(float)]
        for sp, _, _ in species:
            vals += [m[f"{sp}_{k}_mM"][r].to_numpy(float) for k in ("CNN", "HYB", "CLS")]
            vals.append((m[f"{sp}_CNN_mM"] - m[f"{sp}_CNN_u"])[r].to_numpy(float))
        vals = np.concatenate(vals)
        vals = vals[np.isfinite(vals) & (vals > 0)]
        lim = (min(0.3, vals.min() / 1.6), max(150, vals.max() * 1.6))
        ax.plot(lim, lim, color="black", ls="--", lw=1, zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.xaxis.set_major_formatter(plain)
        ax.yaxis.set_major_formatter(plain)
        label_axes(ax, "Expected (mM)", "Predicted (mM)", "Parity (holdout mixture)")
        h, lab = ax.get_legend_handles_labels()
        order = [f"{name} {k}" for _, name, _ in species for k in ("PI-CNN", "PI-CNN + LS", "CLS")]
        hl = dict(zip(lab, h))
        ax.legend([hl[k] for k in order], order, prop=LEGEND_PROP, frameon=False, loc="upper left", handlelength=1.2,
                  borderaxespad=0.3, labelspacing=0.35)
        # b) ratio
        ax = axes[1]
        ax.plot(mi.step, mi.ratio_CNN, "o-", ms=7, lw=2, color=C["cnn"], label="PI-CNN")
        ax.plot(mi.step, mi.ratio_HYB, "d-", ms=7, lw=2, color=C["hyb"], label="PI-CNN + LS")
        ax.plot(mi.step, mi.ratio_CLS, "s--", ms=6, lw=2, color=C["cls"], label="CLS")
        ax.axhline(1, color="black", lw=1, ls=":")
        label_axes(ax, "Mixture standard", "c(NO₂⁻) / c(NO₃⁻)", "Ratio test (expected 1)")
        ax.legend(prop=LEGEND_PROP, frameon=False, loc="upper left", handlelength=1.6)
        # c) recovery
        ax = axes[2]
        for sp, lab, _ in species:
            filled = sp == "NO2"
            for code, name, mk, ls, alpha in (("CNN", "PI-CNN", "o", "-", 1.0), ("HYB", "PI-CNN + LS", "d", ":", 1.0),
                                              ("CLS", "CLS", "x", "--", 0.7)):
                ax.plot(mi.step, mi[f"rec_{sp}_{code}_pct"], marker=mk, ls=ls, lw=2, ms=6, mew=1.5, color=C[sp],
                        mfc=C[sp] if (filled or mk == "x") else "white", alpha=alpha, label=f"{lab} {name}")
        ax.axhline(100, color="black", lw=1, ls=":")
        label_axes(ax, "Mixture standard", "Recovery (%)", "Recovery test (expected 100 %)")
        ax.legend(prop=LEGEND_PROP, frameon=False, loc="lower left", handlelength=2.0, borderaxespad=0.3,
                  labelspacing=0.35)
        fig.tight_layout(w_pad=0.8)
    return fig


def figure_b2(grid_nm: np.ndarray, spectra: np.ndarray, readout: pd.DataFrame, extras: dict,
              codes: list[str]) -> plt.Figure:
    """Measured spectra with the PI-CNN reconstruction; residuals of the three read-outs."""
    n = len(codes)
    recon, cls_recon, hyb_recon = extras["pred"]["recon"], extras["cls_recon"], extras["hyb_recon"]
    with article_style():
        fig, axes = plt.subplots(2, n, figsize=(9.5, 5.5), dpi=150, sharex=True, sharey="row",
                                 gridspec_kw=dict(height_ratios=[3, 1.3]), squeeze=False)
        for i in range(n):
            top, bot = axes[0, i], axes[1, i]
            top.plot(grid_nm, spectra[i] * 1e3, color="black", lw=2)
            top.plot(grid_nm, recon[i] * 1e3, color=C["cnn"], lw=1.5)
            top.set_title(codes[i], fontsize=TICK_SIZE, fontweight="bold")
            top.set_ylim(-8, 50)
            top.text(0.97, 0.96, "NO₃⁻ (mg/L)\n"
                     f"CNN  {M_NO3 * readout.NO3_CNN_mM[i]:5.0f}\n"
                     f"+LS  {M_NO3 * readout.NO3_HYB_mM[i]:5.0f}\n"
                     f"CLS  {M_NO3 * readout.NO3_CLS_mM[i]:5.0f}",
                     transform=top.transAxes, va="top", ha="right", fontsize=9, family="DejaVu Sans Mono",
                     multialignment="left")
            bot.axhline(0, color="grey", lw=0.8)
            bot.plot(grid_nm, (spectra[i] - recon[i]) * 1e3, color=C["cnn"], lw=1.2)
            bot.plot(grid_nm, (spectra[i] - hyb_recon[i]) * 1e3, color=C["hyb"], lw=1.2, alpha=0.9)
            bot.plot(grid_nm, (spectra[i] - cls_recon[i]) * 1e3, color=C["cls"], lw=1.2, alpha=0.8)
            bot.set_ylim(-6, 6)
            for ax in (top, bot):
                ax.tick_params(labelsize=TICK_SIZE)
        lo, hi = float(np.nanmin(grid_nm)), float(np.nanmax(grid_nm))
        span = hi - lo
        axes[1, 0].set_xticks([t for t in MaxNLocator(3).tick_values(lo, hi)
                               if lo + 0.08 * span <= t <= hi - 0.12 * span])
        axes[0, 0].set_ylabel("Absorbance (mAU)", fontsize=FONT_SIZE)
        axes[1, 0].set_ylabel("Residual\n(mAU)", fontsize=FONT_SIZE)
        fig.supxlabel("Wavelength (nm)", fontsize=FONT_SIZE, y=0.02)
        fig.legend(handles=[Line2D([], [], color="black", lw=2, label="measured"),
                            Line2D([], [], color=C["cnn"], lw=2, label="PI-CNN"),
                            Line2D([], [], color=C["hyb"], lw=2, label="PI-CNN + LS"),
                            Line2D([], [], color=C["cls"], lw=2, label="CLS")],
                   prop=LEGEND_PROP, frameon=False, loc="upper center", ncol=4, handlelength=1.6, columnspacing=1.8,
                   bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.4, h_pad=0.4)
    return fig


def training_curves(history: pd.DataFrame) -> plt.Figure:
    """Supervised and physics losses of every ensemble member."""
    with article_style():
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
        for _, h in history.groupby("member"):
            axes[0].plot(h.epoch, h.train_sup, color=C["grey"], lw=0.8)
            axes[0].plot(h.epoch, h.val_sup, color=C["cnn"], lw=1.2)
            axes[1].plot(h.epoch, h.val_phys, color=C["cnn"], lw=1.2)
            axes[2].plot(h.epoch, h.real_val_sup, color=C["NO3"], lw=1.2)
        axes[0].set(yscale="log", title="Supervised loss (grey: training, orange: synthetic validation)")
        axes[1].set(title="Physics term ln(1 + χ²), synthetic validation")
        axes[2].set(yscale="log", title="Supervised loss, real validation standards")
        for ax in axes:
            ax.set_xlabel("Epoch")
        fig.tight_layout()
    return fig
