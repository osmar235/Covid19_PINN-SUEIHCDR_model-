#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
B1 and B2 (ANALYSIS_PLAN_V5_IGE_V1.md): how well each model version represented the observations it was fitted to,
over all 114 weekly origins per county. Reads saved trajectories; no fitting and no new simulation.

For each version (L2, L3, L3B, L3T; primary chain, one week reporting delay) and origin t0, the window runs from
w0 = t0 - 56 to t0 - 1. The comparison uses exactly the observations the fit used (layer2_admissions.known_inputs):
  cases       seven day trailing mean of reported cases on window days 7 to 56 (dates w0 + 6 to t0 - 1),
              model: seven day trailing mean of the fitted daily reported cases on the same dates
  admissions  every published HHS week (mean admissions per day) lying wholly inside the window,
              model: mean of the fitted daily admissions over the same seven days
Two summaries are reported.
  window      per origin MAE, RMSE, normalized MAE (MAE / mean observed) and mean absolute log error over the
              whole window; windows overlap, so these are summarized per origin (median, IQR), not pooled
  end         one value per origin: the last fitted case date (t0 - 1) and the last published admission week.
              Consecutive origins give consecutive, non overlapping weeks, so this end of window series is the
              primary fit summary and the series drawn in the figure. It is fitted (retrospective), not a forecast.
Usage (project root):  python V5_IGE_V1\\analysis\\b1_fit_quality.py --out V5_IGE_V1\\analysis\\outputs\\b1_fit
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_common as V

ROOT = V.root_path()
import layer2_admissions as L2


def metrics(obs, mod):
    o = np.asarray(obs, float); m = np.asarray(mod, float); k = np.isfinite(o) & np.isfinite(m)
    o, m = o[k], m[k]
    if not len(o):
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "mean_obs": np.nan, "nmae": np.nan, "male": np.nan, "bias": np.nan}
    e = m - o
    return {"n": int(len(o)), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "mean_obs": float(o.mean()), "nmae": float(np.abs(e).mean() / o.mean()) if o.mean() > 0 else np.nan,
            "male": float(np.abs(np.log1p(np.maximum(m, 0)) - np.log1p(np.maximum(o, 0))).mean()),
            "bias": float(e.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="V5_IGE_V1/analysis/outputs/b1_fit")
    ap.add_argument("--adm-dir", default="phase15_admissions")
    ap.add_argument("--vax", default="data_epi/statewide-covid-19-vaccines-administered-by-county-booster-metric-archived.csv")
    ap.add_argument("--counties", default=",".join(V.COUNTIES))
    ap.add_argument("--max-origins", type=int, default=0, help="smoke tests only")
    A = ap.parse_args()
    out = V.new_out(A.out); log = V.Log(out); inputs = []
    counties = [c.strip() for c in A.counties.split(",")]
    D = {c: L2.load_county(str(ROOT), c, A.adm_dir, str(ROOT / A.vax), set()) for c in counties}
    inputs += [ROOT / "covid_confirmed_usafacts.csv", ROOT / "covid_county_population_usafacts.csv", ROOT / A.vax] + \
              [ROOT / A.adm_dir / f"weekly_{L2.CITY[c]}.csv" for c in counties]
    win_rows, end_rows, series_rows = [], [], []
    for name, folder in V.MODELS:
        tp = ROOT / folder / "trajectories.csv"; inputs.append(tp)
        T = pd.read_csv(tp, usecols=["county", "model", "delay", "origin", "date", "adm_model", "cases_model"])
        T = T[(T["model"] == name) & (T["delay"] == 1)].copy()
        T["origin"] = pd.to_datetime(T["origin"]); T["date"] = pd.to_datetime(T["date"])
        for c in counties:
            Tc = T[T["county"] == c]
            origins = sorted(Tc["origin"].unique())
            if A.max_origins:
                origins = origins[:A.max_origins]
            for t0 in origins:
                t0 = pd.Timestamp(t0); w0 = t0 - pd.Timedelta(days=L2.WINDOW)
                K = L2.known_inputs(D[c], t0, 1)
                tr = Tc[Tc["origin"] == t0].set_index("date").sort_index()
                days = pd.date_range(w0, t0 - pd.Timedelta(days=1), freq="D")
                if not set(days).issubset(tr.index):
                    raise RuntimeError(f"{name} {c} {t0.date()}: trajectory does not cover the window")
                m7 = tr["cases_model"].rolling(7).mean().reindex(days[6:])
                o7 = K["cases7"].reindex(days[6:])
                wk = K["wk"].dropna(); wk = wk[(wk.index >= w0) & (wk.index + pd.Timedelta(days=6) <= t0 - pd.Timedelta(days=1))]
                madm = np.array([tr.loc[ws:ws + pd.Timedelta(days=6), "adm_model"].mean() for ws in wk.index])
                per = L2.period_of(t0)
                for outcome, o, m in (("cases", o7.values, m7.values), ("admissions", wk.values, madm)):
                    win_rows.append({"model": name, "county": c, "origin": t0.date(), "period": per, "outcome": outcome,
                                     **metrics(o, m)})
                # end of window values
                end_rows.append({"model": name, "county": c, "origin": t0.date(), "period": per, "outcome": "cases",
                                 "target": (t0 - pd.Timedelta(days=1)).date(), "obs": float(o7.iloc[-1]),
                                 "fitted": float(m7.iloc[-1])})
                if len(wk):
                    end_rows.append({"model": name, "county": c, "origin": t0.date(), "period": per, "outcome": "admissions",
                                     "target": wk.index[-1].date(), "obs": float(wk.iloc[-1]), "fitted": float(madm[-1])})
            log(f"{name} {c}: {len(origins)} origins")
    W = pd.DataFrame(win_rows); W.to_csv(out / "fit_metrics_by_origin.csv", index=False)
    E = pd.DataFrame(end_rows); E["abs_err"] = (E["fitted"] - E["obs"]).abs()
    E["abs_log_err"] = (np.log1p(E["fitted"].clip(lower=0)) - np.log1p(E["obs"].clip(lower=0))).abs()
    E.to_csv(out / "fit_end_of_window_series.csv", index=False)

    # summaries: end of window series (primary), by model, county, outcome, and period
    rows = []
    for keys, g in E.groupby(["model", "county", "outcome"]):
        rows.append({"model": keys[0], "county": keys[1], "outcome": keys[2], "period": "all", **metrics(g["obs"], g["fitted"])})
        for p, gp in g.groupby("period"):
            rows.append({"model": keys[0], "county": keys[1], "outcome": keys[2], "period": p, **metrics(gp["obs"], gp["fitted"])})
    S = pd.DataFrame(rows); S.to_csv(out / "fit_summary_end_of_window.csv", index=False)

    # summaries: per origin window metrics (median and IQR across origins)
    rows = []
    for keys, g in W.groupby(["model", "county", "outcome"]):
        for p, gp in [("all", g)] + list(g.groupby("period")):
            q1, q3 = V.iqr(gp["nmae"])
            rows.append({"model": keys[0], "county": keys[1], "outcome": keys[2], "period": p, "n_origins": int(len(gp)),
                         "median_nmae": float(gp["nmae"].median()), "q1_nmae": q1, "q3_nmae": q3,
                         "mean_nmae": float(gp["nmae"].mean()), "median_male": float(gp["male"].median()),
                         "median_mae": float(gp["mae"].median()), "p90_nmae": float(gp["nmae"].quantile(0.9))})
    pd.DataFrame(rows).to_csv(out / "fit_summary_by_origin.csv", index=False)

    # B2: incremental comparisons on the end of window series (paired by county, outcome and origin)
    piv = E.pivot_table(index=["county", "outcome", "origin"], columns="model", values="abs_err").reset_index()
    rows = []
    for a, b in (("L2", "L3"), ("L3", "L3B"), ("L3B", "L3T"), ("L2", "L3B")):
        for (c, o), g in piv.groupby(["county", "outcome"]):
            g = g.dropna(subset=[a, b]).sort_values("origin"); d = (g[b] - g[a]).to_numpy()
            lo, hi = V.block_boot(d, 4)
            rows.append({"from": a, "to": b, "county": c, "outcome": o, "n": int(len(d)), "mae_from": float(g[a].mean()),
                         "mae_to": float(g[b].mean()), "mean_diff_to_minus_from": float(d.mean()),
                         "ci95_lo_block4": lo, "ci95_hi_block4": hi, "n_to_better": int((d < -V.TOL).sum()),
                         "n_tie": int((np.abs(d) <= V.TOL).sum()), "n_to_worse": int((d > V.TOL).sum())})
    pd.DataFrame(rows).to_csv(out / "fit_incremental_comparison.csv", index=False)
    log("\nEnd of window fit, all origins (MAE, normalized MAE):")
    log(S[S["period"] == "all"][["model", "county", "outcome", "n", "mae", "nmae", "male", "bias"]].round(3).to_string(index=False))
    V.write_manifest(out, __file__, vars(A), inputs + [Path(__file__).resolve().parent / "v5_common.py"])
    log(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
