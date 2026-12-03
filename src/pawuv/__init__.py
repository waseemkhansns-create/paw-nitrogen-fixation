"""pawuv — reagent-free UV absorption diagnostics of nitrate and nitrite in plasma-activated water.

Companion code for:

    W. Khan, J. Fujera, P. Hoffer, M. Šimek,
    "Quantitative n→π* UV absorption diagnostics for real-time tracking of nitrogen
    fixation in streamer–spark plasma-activated water".

The package is organised by the physical processing chain:

    io            read Andor Solis ``.asc`` exports and group them into measurement sessions
    wavelength    pixel → wavelength, anchored on the D2 Balmer-β line (485.999 nm)
    preprocessing absorbance, baseline zero, de-spiking, Savitzky–Golay smoothing, grids
    calibration   dilution series, Beer–Lambert fits, per-pixel molar-absorptivity spectra
    unmixing      classical least-squares (CLS) spectral unmixing
    quantification noise floor, detection limits, PAW read-outs, reproducibility statistics
    monitoring    in-situ PAW monitoring during treatment and storage
    discharge     electrical waveforms and optical emission of the discharge
    picnn         physics-informed convolutional neural network (PI-CNN)
    plotting      one function per article figure, shared article style
    results       tables, figures and key numbers written to the output folder
"""

__version__ = "1.0.0"
