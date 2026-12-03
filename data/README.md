# Raw data

All measurements used in the article — nothing else. 135 files, 7.8 MB; every file is listed with its
SHA-256 checksum in [`MANIFEST.sha256`](MANIFEST.sha256) and verified by notebook 00.

## Instrument

| | |
| --- | --- |
| Light source | Ocean Optics DH-2000, deuterium lamp |
| Sample | 10 mm quartz cuvette in a fibre-coupled holder |
| Spectrograph | Horiba Jobin-Yvon iHR320, 150 g/mm UV-blazed grating (`Gr150I_pos40nm`) |
| Detector | Andor iStar DH740 ICCD, 2048 pixels, full vertical binning |
| Acquisition | 500 accumulations × 0.35 s per spectrum; kinetic exports (`kin5x500`) contain 5 such frames |

File names encode the settings: `Gr150I_pos40nm_slit10um_kin1x500_gwidth250ms_exp350ms_D2_<sample>.asc`.
Every `.asc` file is an Andor Solis ASCII export: comma-separated rows (pixel, counts per frame), followed by
the acquisition header (`Date and Time`, exposure, accumulations, …).

## Contents

```
raw/
├── halogen_wavelength_calibration.asc   pixel → wavelength (Andor export with a calibrated axis)
├── uv_absorption/                       sessions analysed with the time-interpolated DI reference
│   ├── ACSII_260903/    NaNO3 dilution series, standards 01–19 + 2 DI references       Figs. 4–7, Table A.1
│   ├── ACSII_260904/    NaNO2 dilution series, standards 01–20 + 2 DI references       Figs. 4–7, Table A.1
│   ├── ACSII_260909/    1:1 NaNO2/NaNO3 mixture, 9 two-fold dilutions                  Fig. 8, Fig. B.1
│   ├── ACSII_260917/    PAW 01–07 (PAW 05, 06 = untreated controls)                    detection limits, reproducibility
│   ├── ACSII_260921/    PAW 01–07 four days later; PAW 04 three times                   reproducibility
│   ├── ACSII_261109/    PAW 01–04 re-measured                                          Fig. 11 (first), PI-CNN data set
│   ├── ACSII_261125/    PAW 01 and 04 re-measured                                       Fig. 11 (repeat)
│   └── ACSII_261125_picnn/  the six PAW samples of Fig. 12, one DI reference            Figs. 12, B.2
├── paw_storage_2026-10/                 PAW treated 2 h on 2026-10-05, stored in air / refrigerator
│   ├── ACSII_261005 … ACSII_261012, ACSII_261125/                                      Fig. 10
│   └── lab_notes.txt    conductivity (two meters), temperature, pH, TDS of every sample
├── paw_treatment_2026-11/               treatment of 2026-11-05, 2 h 41 min
│   ├── ACSII_261105/    PAW_sample_01 … 09 taken during the treatment + DI reference   Fig. 9
│   └── treatment_log.csv  conductivity and pH of every sample (and later storage readings)
└── discharge/
    ├── voltage_current_energy.xls   oscilloscope waveforms (low / high conductivity) and energy   Fig. 2
    ├── oes_uv_390nm.csv             emission 358–424 nm, positive / negative polarity             Fig. 3a
    └── oes_nir_780nm.csv            emission 644–919 nm, positive / negative polarity             Fig. 3b
```

Session folders keep their original names (`ACSII_YYMMDD`) so that they can be traced to the lab records.

## Notes

* **DI references.** Every session starts and ends with a deionised-water reference
  (`D2_with_DI_01/02`, `D2_DI`, `D2_DI_02`). Sessions with two references are analysed against a reference
  interpolated in time between them, which removes the drift of the lamp.
* **`ACSII_261125_picnn`** gathers the six spectra compared with the PI-CNN in Fig. 12, all recorded in one
  session on 2026-11-25 against the same DI reference. They are byte-identical copies of `uv_absorption/ACSII_261125`
  (PAW 01, 04 = batch 1), `paw_storage_2026-10/ACSII_261125` (batch 2, the PAW treated on 2026-10-05) and the
  2026-11-25 readings of the PAW treated on 2026-11-05 (batch 3); they are kept together because the article
  analyses them as one session.
* **Conductivity** values are temperature-compensated readings (µS/cm); the storage figure uses meter B.
* The calibration file is identical (same checksum) for all experiments; one copy is kept.

## Licence

CC BY 4.0 — please cite the article when you use these data.
