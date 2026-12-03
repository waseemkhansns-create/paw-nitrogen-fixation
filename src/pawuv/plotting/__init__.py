"""Article figures. Every function returns a ``matplotlib.figure.Figure`` and never saves it;
saving is done by :class:`pawuv.results.ResultStore` so that all figures land in one place.

    discharge     Fig. 2 (voltage, current, energy), Fig. 3 (optical emission)
    calibration   Figs. 4–8 (dilution series, calibration, conductivity, ε(λ), mixture)
    monitoring    Fig. 9 (during treatment), Fig. 10 (during storage)
    paw           Fig. 11 (cooler and week-later repeat)
    picnn         Fig. 12, Fig. B.1, Fig. B.2
"""
