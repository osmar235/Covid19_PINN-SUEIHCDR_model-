# Analysis plan, V5 / Infection, Genetics and Evolution V1

**Frozen:** 12 December 2026, before Osmar's runs of the scripts listed below.
**Status:** post hoc. Written after the Epidemics desk rejection (submission of 20 November 2026) and after the saved outputs of Phases 16 to 19 had been inspected. This is not a prospective registration, and no result below is presented as confirmatory. No non-inferiority or equivalence margin is defined; none will be added afterwards.

**Disclosure about the smoke tests.** The scripts were smoke tested in the cloud on staged copies of the saved outputs. Scripts `a_reference_check.py`, `b3_forecast_paired.py`, `b5_serology_effect.py` and `c3_scenario_diagnostics.py` only summarize saved outputs and ran in full in those tests, so their results were seen before this plan was frozen. `b1_fit_quality.py` and `c1_reconstruction_full.py` were tested on truncated inputs only (6 origins; 8 to 10 weeks). The numbers used in the manuscript are those of Osmar's run on his computer, with the manifests it writes.

## 1. Rules common to all analyses

1. No model is refitted and no forecast is recomputed. Inputs are the saved outputs of the dated phases in the project root: `phase16_layer2_c1` (L2), `phase17_layer3_c1` (L3), `phase17b_layer3b` (L3B, primary), `phase19_layer3t` (L3T), `phase17b_serology_c1`, `phase18_scenarios`, `phase18b_projections_v2`.
2. Primary chain: one week reporting delay (delay 1). Other chains are not analysed here.
3. Every script writes to a new folder under `V5_IGE_V1\analysis\outputs`, refuses a non empty folder, and writes `run_manifest.json` (script and input SHA-256, versions, command) and `run_log.txt`.
4. Bootstrap: moving block bootstrap over chronologically ordered origins (or dates), the same scheme as `layer2_admissions.block_boot_ci`, 2000 resamples, seed 20261212 for new intervals. Intervals of the dated protocols are recomputed with their own seed (20261012, block 4) only as a check.
5. An interval that includes zero is reported as inconclusive. It is never read as equivalence.
6. Ties: |difference| at most 1e-9 admissions per day.
7. Predefined periods are those of `layer2_admissions.PERIODS`, assigned by origin date: Winter 2020 to 2021 (1 Oct 2020 to 31 Mar 2021), Alpha and Delta 2021 (1 Apr to 30 Nov 2021), Omicron BA.1 (1 Dec 2021 to 30 Apr 2022), BA.2 to BA.5 2022 (1 May to 31 Dec 2022). No other grouping is used.

## 2. Phase A, reference check (`a_reference_check.py`)

Recompute from the saved outputs the 83 numbers of the submitted manuscript and supplement that V5 carries forward (Table S4 mean errors for seven methods and three counties, the L3B minus ARIMA intervals, serology mean absolute differences and band counts, Phase 18 reconstruction ratios and scenario percentages, Phase 18B coverage and errors over the first four wholly future weeks). Pass: agreement within half a unit of the printed precision. Also records the SHA-256 of the model code.

## 3. Priority analyses

**B1, fit quality** (`b1_fit_quality.py`). For L2, L3, L3B and L3T and every origin, the fitted values compared with exactly the observations the fit used: seven day mean reported cases on window days 7 to 56, and every published HHS admission week inside the window. Metrics: MAE, RMSE, normalized MAE (MAE divided by the mean observed value) and mean absolute error of log(1 + x), plus mean signed error. Because windows overlap, window metrics are summarized across origins (median, IQR, 90th percentile), never pooled. The primary fit summary is the end of window series: the last fitted case date (origin minus 1 day) and the last fitted admission week of each origin, one value per origin. The figure of fitted trajectories uses this series only (single rule; no selection of origins). Deliverables `fit_metrics_by_origin.csv`, `fit_end_of_window_series.csv`, `fit_summary_end_of_window.csv`, `fit_summary_by_origin.csv`.

**B2, incremental comparison** (in `b1_fit_quality.py`). Paired end of window absolute errors for L2 to L3, L3 to L3B, L3B to L3T and L2 to L3B, by county and outcome: mean difference with a block 4 interval and counts of origins improved, tied, worsened. With the B3 forecast results and the B5 serology results this gives the table of what each extension improved and did not improve (RESULTS_AND_DECISIONS_V5_IGE_V1.md).

**B3, paired forecast comparisons** (`b3_forecast_paired.py`). Each version against ARIMA, persistence and the case lag comparator, per origin. Lead sets: h = 1 to 3 (the dated primary error); the weeks that begin after the origin (h = 2 to 4 with delay 1, wholly future weeks 1 to 3); each h from 1 to 4. An origin enters a lead set only when every week of the set has a published observation (the dated rule; San Diego has 110 origins for h = 1 to 3). Per summary: MAE of both methods, skill = 1 - MAE_model / MAE_benchmark with a block 4 interval, wins, ties and losses, mean difference with intervals for blocks of 2, 4 and 8 origins, the share of the model's summed error from the 10% of origins with the largest model error, and the mean difference without those origins (sensitivity only). Deliverables `forecast_paired_by_origin.csv`, `forecast_summary_by_county_lead_wave.csv`.

**B4, results by period** (in `b3_forecast_paired.py`). The same summaries within each predefined period.

**B5, serology effect in percentage points** (`b5_serology_effect.py`). On the 21 blood donor dates per county never used in fitting, model ever infected minus donor seroprevalence, in pp, for L2, L3 and L3B. Mean, median and IQR of absolute differences, mean signed difference, band counts (asymmetric -10 to +20 pp of layer3b; symmetric 5, 10 and 20 pp), paired reduction |L3| - |L3B| (and |L2| - |L3B|) with block 2 and block 4 intervals over dates, relative reduction 1 - mean|L3B| / mean|L3| with a block 4 interval. Eras: all dates, 2020 to 2021 (17 dates), 2022 (4 dates). Deliverables `serology_paired_dates.csv`, `serology_effect_summary.csv`.

## 4. Conditional analyses

**C1, continuous reconstruction over the full span** (`c1_reconstruction_full.py`). Feasible without refit: the Phase 18 reconstruction (`scenarios_phase18.build_weeks`, `run_path`, unchanged) extended to every week for which a fit exists, first window start (first origin minus 56 days, 8 Aug 2020) to last window start (last origin minus 56 days, 8 Oct 2022); the path ends on 14 Oct 2022 and the script computes and records the end date. L3B, delay 1. Reported: weekly observed and reconstructed admissions, totals and peak timing by predefined period and calendar month, donor dates inside the span, and a stitch check. Descriptive only; no pass or fail rule is attached.

**C2, comparison with the original 2020 SUEIHCDR.** Not feasible: the 2020 model was fitted to cases and deaths by a different procedure, has no admissions output on this grid, and running it would be a new fit. L2 is the internal baseline and is described as such, never as the original model. The difference from the 2020 model is described qualitatively.

**C3, scenario diagnostics** (`c3_scenario_diagnostics.py`). From Phase 18B: width of the five path envelope relative to the status quo by week ahead and by wholly future week, coverage, status quo error and ratio to observed (by realized growth or decline), first week ahead at which each scenario differs from the status quo by 1, 5 and 10%. From Phase 18: first week at which each hindsight scenario differs from the reconstruction by 1, 5 and 10%, and the largest difference. Descriptive only.

## 5. What will not be done

No new model version, no tuning, no change to the dated outputs, no new pass or fail criteria, no margins, no selection of counties, periods or origins after seeing results, no genomic analysis or genomic framing. Scenario results stay conditional model contrasts, issued retrospectively and specific to each origin; they are not causal or probabilistic estimates.
