# V5_IGE_V1: summary analyses (release 1.3.0)

Version 1.3.0 adds `direct_ode/V5_IGE_V1/`, the summary analyses of this manuscript. They read only the saved outputs already in this repository; no model is refitted.

- `analysis/a_reference_check.py`: recomputes 83 values of the previous manuscript from the saved outputs (all reproduced).
- `analysis/b1_fit_quality.py`: fit to cases and admissions by version, end-of-window series and window metrics.
- `analysis/b3_forecast_paired.py`: paired forecast comparisons with ARIMA, persistence and case lag, by lead and variant period, with moving block bootstrap intervals.
- `analysis/b5_serology_effect.py`: agreement with blood donor surveys in percentage points.
- `analysis/c1_reconstruction_full.py`: continuous reconstruction over the full span of the fits, 8 August 2020 to 14 October 2022.
- `analysis/c3_scenario_diagnostics.py`: scenario envelope width and separation timing.
- `analysis/make_figures_v5.py` and `graphical_abstract_v51.py`: manuscript figures.
- `analysis/outputs/`: the outputs of the run used in the manuscript (12 December 2026, Python 3.14.3), each with a manifest of input and output SHA-256 hashes; `figures/`: the main figures.

Run from `direct_ode` after installing requirements-model.txt: `V5_IGE_V1\analysis\RUN_V5_ANALYSES.bat` (Windows) or the commands inside it. Figures use the separate figure environment (requirements-figures.txt). The raw HHS input remains the companion asset of release ode-v1.2.0 and can be retrieved with `python fetch_frozen_inputs.py`; the V5 analyses do not read it.

All code and results of release 1.2.0 are unchanged. Software is MIT licensed; third-party data retain provider terms.
