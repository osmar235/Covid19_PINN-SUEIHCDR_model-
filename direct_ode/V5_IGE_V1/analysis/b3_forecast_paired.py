#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
B3 and B4 (ANALYSIS_PLAN_V5_IGE_V1.md): paired forecast comparisons of each model version against ARIMA and
persistence (and case lag, reported for completeness), per origin, by county, lead set and predefined period.
Reads the saved forecasts_weekly.csv of each phase; nothing is refitted or re-forecast.

Lead sets (primary chain, one week reporting delay; h counts weeks after the last published HHS week):
  hist_h1_3     mean absolute error over h = 1, 2, 3: the primary error of the dated protocols (Table S4)
  future_h2_4   mean absolute error over the weeks that begin after the origin (week_start > origin); with a one week
                delay these are h = 2, 3, 4, i.e. wholly future weeks 1 to 3. Where a published HHS week is missing, the
                last known week is older and fewer of the four forecast weeks are wholly future; the mean then uses the
                wholly future weeks available, and the origin is listed in future_week_calendar_exceptions.csv
An origin enters a lead set only when every week of the set has a published observation and, for future_h2_4, when
three wholly future weeks exist (the rule of the dated protocols, which require all of h = 1, 2, 3 for the primary
error; San Diego therefore has 110 origins for hist_h1_3).
  h1 .. h4      single leads
Per origin: model error, benchmark error, difference (model minus benchmark), and win / tie / loss (tie: |diff| <= 1e-9).
Summaries (county x lead set x period, where period = all or one of the four predefined periods of layer2):
  MAE, skill = 1 - MAE_model / MAE_benchmark, counts, mean difference with moving block bootstrap intervals
  (blocks of 2, 4 and 8 consecutive origins, 2000 resamples, seed 20261212), a block bootstrap interval for skill (block 4),
  and the share of the model's summed error contributed by the 10% of origins with the largest model error, with the mean
  difference recomputed without those origins (sensitivity, not a correction).
The saved intervals of the dated protocols (block 4, seed 20261012, hist_h1_3, all periods) are recomputed as a check.
Usage (project root):  python V5_IGE_V1\\analysis\\b3_forecast_paired.py --out V5_IGE_V1\\analysis\\outputs\\b3_forecast
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_common as V

ROOT = V.root_path()
import layer2_admissions as L2

SETS = {"hist_h1_3": None, "future_h2_4": None, "h1": [1], "h2": [2], "h3": [3], "h4": [4]}
BENCHES = ["ARIMA_ADM", "NAIVE_ADM", "CASELAG"]
EXCEPTIONS = set()   # origins whose wholly future weeks are not h = 2, 3, 4 (a gap in the published HHS weeks)


def origin_errors(F, model):
    """Per origin errors of one model for every lead set (rows: county, origin, set, err)."""
    g = F[F["model"] == model].copy()
    rows = []
    for (c, o), x in g.groupby(["county", "origin"]):
        x = x.set_index("h")
        if sorted(x.index) != [1, 2, 3, 4]:
            raise RuntimeError(f"{model} {c} {o.date()}: leads {sorted(x.index)}")
        fut = x[x["week_start"] > o]
        if list(fut.index) != [2, 3, 4]:
            EXCEPTIONS.add((c, o.date(), tuple(int(h) for h in fut.index)))
        e = x["abs_err"]
        vals = {"hist_h1_3": e.loc[[1, 2, 3]].mean(skipna=False),
                "future_h2_4": fut["abs_err"].mean(skipna=False) if len(fut) == 3 else np.nan,
                **{f"h{h}": e.loc[h] for h in (1, 2, 3, 4)}}
        for s, v in vals.items():
            if not np.isfinite(v):
                continue                      # a lead of the set has no published observation: origin not scored
            rows.append({"county": c, "origin": o, "period": x["period"].iloc[0], "set": s, "err": float(v)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="V5_IGE_V1/analysis/outputs/b3_forecast")
    ap.add_argument("--delay", type=int, default=1)
    A = ap.parse_args()
    out = V.new_out(A.out); log = V.Log(out); inputs = []
    F_all, bench_err = {}, {}
    for name, folder in V.MODELS:
        p = ROOT / folder / "forecasts_weekly.csv"; inputs.append(p)
        F = pd.read_csv(p, parse_dates=["origin", "week_start"]); F = F[F["delay"] == A.delay]
        F_all[name] = F
        for b in BENCHES:
            e = origin_errors(F, b).rename(columns={"err": "err_bench"})
            if b in bench_err:   # the benchmarks are recomputed in every phase from the same inputs: they must agree
                j = bench_err[b].merge(e, on=["county", "origin", "period", "set"], suffixes=("", "_new"))
                dmax = float((j["err_bench"] - j["err_bench_new"]).abs().max())
                log(f"benchmark {b} in {folder} vs first phase: n={len(j)}, max |difference| = {dmax:.3g}")
                if len(j) != len(e) or dmax > 1e-6:
                    raise RuntimeError(f"benchmark {b} differs between phases")
            else:
                bench_err[b] = e
    P = []
    for name, _ in V.MODELS:
        em = origin_errors(F_all[name], name).rename(columns={"err": "err_model"})
        for b in BENCHES:
            j = em.merge(bench_err[b], on=["county", "origin", "period", "set"], how="inner", validate="one_to_one")
            j.insert(3, "model", name); j.insert(4, "benchmark", V.BENCH[b])
            P.append(j)
    P = pd.concat(P, ignore_index=True).sort_values(["model", "benchmark", "county", "set", "origin"])
    P["diff"] = P["err_model"] - P["err_bench"]
    P["result"] = np.where(P["diff"] < -V.TOL, "win", np.where(P["diff"] > V.TOL, "loss", "tie"))
    P["origin"] = P["origin"].dt.date
    P.to_csv(out / "forecast_paired_by_origin.csv", index=False)
    pd.DataFrame(sorted(EXCEPTIONS), columns=["county", "origin", "wholly_future_h"]).to_csv(
        out / "future_week_calendar_exceptions.csv", index=False)
    log(f"calendar exceptions (wholly future leads not 2, 3, 4): {sorted(EXCEPTIONS)}")

    rows = []
    for (m, b, c, s), g in P.groupby(["model", "benchmark", "county", "set"]):
        for per, gp in [("all", g)] + list(g.groupby("period")):
            gp = gp.sort_values("origin"); d = gp["diff"].to_numpy(); em = gp["err_model"].to_numpy(); eb = gp["err_bench"].to_numpy()
            r = {"model": m, "benchmark": b, "county": c, "set": s, "period": per, "n": int(len(gp)),
                 "mae_model": float(em.mean()), "mae_bench": float(eb.mean()),
                 "skill": float(1 - em.mean() / eb.mean()) if eb.mean() > 0 else np.nan,
                 "wins": int((gp["result"] == "win").sum()), "ties": int((gp["result"] == "tie").sum()),
                 "losses": int((gp["result"] == "loss").sum()), "mean_diff": float(d.mean()), "median_diff": float(np.median(d))}
            for blk in (2, 4, 8):
                r[f"diff_lo_b{blk}"], r[f"diff_hi_b{blk}"] = V.block_boot(d, blk)
            r["skill_lo_b4"], r["skill_hi_b4"] = V.block_boot_pairs(em, eb, 4, lambda a, bb: 1 - a.mean() / bb.mean())
            k = max(1, int(np.ceil(0.10 * len(em)))); top = np.argsort(-em)[:k]
            r["top10_n"] = k; r["top10_share_model_error"] = float(em[top].sum() / em.sum()) if em.sum() > 0 else np.nan
            keep = np.setdiff1d(np.arange(len(em)), top)
            r["mean_diff_without_top10"] = float(d[keep].mean()) if len(keep) else np.nan
            r["skill_without_top10"] = float(1 - em[keep].mean() / eb[keep].mean()) if len(keep) and eb[keep].mean() > 0 else np.nan
            r["top10_origins"] = ";".join(str(x) for x in gp["origin"].to_numpy()[top])
            rows.append(r)
    S = pd.DataFrame(rows)
    S["period_label"] = S["period"].map(V.PERIOD_LABEL).fillna("all origins")
    S.to_csv(out / "forecast_summary_by_county_lead_wave.csv", index=False)

    # check: intervals of the dated protocols (hist_h1_3, all origins, block 4, seed 20261012)
    chk = []
    for (m, b, c), g in P[(P["set"] == "hist_h1_3")].groupby(["model", "benchmark", "county"]):
        d = g.sort_values("origin")["diff"].to_numpy(); lo, hi = L2.block_boot_ci(d)
        chk.append({"model": m, "benchmark": b, "county": c, "n": len(d), "mean_diff": float(d.mean()),
                    "ci_lo_seed20261012": lo, "ci_hi_seed20261012": hi})
    pd.DataFrame(chk).to_csv(out / "historical_interval_check.csv", index=False)

    log("\nAll origins, model minus ARIMA, block 4 interval:")
    sh = S[(S["period"] == "all") & (S["benchmark"] == "ARIMA") & S["set"].isin(["hist_h1_3", "future_h2_4"])]
    log(sh[["model", "county", "set", "n", "mae_model", "mae_bench", "skill", "wins", "ties", "losses", "mean_diff",
            "diff_lo_b4", "diff_hi_b4", "top10_share_model_error"]].round(3).to_string(index=False))
    log("\nHistorical check (L3B minus ARIMA, seed 20261012):")
    C = pd.DataFrame(chk); log(C[(C["model"] == "L3B") & (C["benchmark"] == "ARIMA")].round(2).to_string(index=False))
    V.write_manifest(out, __file__, vars(A), inputs + [Path(__file__).resolve().parent / "v5_common.py"])
    log(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
