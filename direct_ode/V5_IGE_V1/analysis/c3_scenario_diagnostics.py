#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
C3 (ANALYSIS_PLAN_V5_IGE_V1.md): descriptive diagnostics of the scenario outputs. Reads the official Phase 18B
projections (phase18b_projections_v2/projections_weekly.csv) and the Phase 18 hindsight scenarios
(phase18_scenarios/scenario_daily.csv). No simulation. Primary chain: L3B, one week reporting delay.

Phase 18B (origin specific projections issued retrospectively, 8 weeks; P0 status quo, P1 and P2 transmission 20 % lower
or higher after one week, P3 and P4 vaccination pace 1.5 and 0.5 times):
  envelope      per origin and week ahead h (Phase 17B grid: week 1 holds six fitted days) and per wholly future week
                (weeks beginning after the origin, numbered 1, 2, ...): width of the five path envelope (max - min of P0 .. P4) relative to P0,
                and whether the observed week lies inside it; median and IQR across origins by h
  central path  P0 absolute error and P0 / observed by h (median, IQR), by realized phase (growth or decline)
  separation    per origin, the first h at which a scenario differs from P0 by at least 1, 5 and 10 % (P1 to P4)
Phase 18 (hindsight reconstruction scenarios; vaccination period: V0 no doses, V1 San Francisco per capita pace,
V2 doses 28 days earlier; behaviour period: B0, B1):
  separation    first week (Sunday start) whose mean admissions differ from S0 by at least 1, 5 and 10 %, and the
                week of the largest relative difference
Usage (project root):  python V5_IGE_V1\\analysis\\c3_scenario_diagnostics.py --out V5_IGE_V1\\analysis\\outputs\\c3_scenarios
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_common as V

ROOT = V.root_path()
P5 = ["P0", "P1", "P2", "P3", "P4"]
THRESH = (1, 5, 10)


def q(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    return float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="V5_IGE_V1/analysis/outputs/c3_scenarios")
    ap.add_argument("--proj", default="phase18b_projections_v2/projections_weekly.csv")
    ap.add_argument("--daily", default="phase18_scenarios/scenario_daily.csv")
    ap.add_argument("--model", default="L3B")
    ap.add_argument("--delay", type=int, default=1)
    A = ap.parse_args()
    out = V.new_out(A.out); log = V.Log(out); pp, dp = ROOT / A.proj, ROOT / A.daily

    # ---------------- Phase 18B
    Pw = pd.read_csv(pp, parse_dates=["origin", "week_start"])
    Pw = Pw[(Pw["model"] == A.model) & (Pw["delay"] == A.delay) & Pw["scenario"].isin(P5)]
    W = Pw.pivot_table(index=["county", "origin", "h", "week_start"], columns="scenario", values="pred").reset_index()
    obs = Pw[Pw["scenario"] == "P0"].set_index(["county", "origin", "h"])[["obs", "realized_phase"]]
    W = W.join(obs, on=["county", "origin", "h"])
    W["env_lo"] = W[P5].min(axis=1); W["env_hi"] = W[P5].max(axis=1)
    W["env_rel_width"] = (W["env_hi"] - W["env_lo"]) / W["P0"]
    W["inside"] = (W["obs"] >= W["env_lo"]) & (W["obs"] <= W["env_hi"])
    W["P0_abs_err"] = (W["P0"] - W["obs"]).abs(); W["P0_over_obs"] = W["P0"] / W["obs"]
    for s in P5[1:]:
        W[f"pct_{s}"] = 100 * (W[s] - W["P0"]) / W["P0"]
    W = W.sort_values(["county", "origin", "h"])
    W["future_week"] = np.where(W["week_start"] > W["origin"], (W["week_start"] > W["origin"]).groupby(
        [W["county"], W["origin"]]).cumsum(), 0)            # 1, 2, ... for weeks beginning after the origin; 0 otherwise
    W.to_csv(out / "projection_envelope_by_origin_week.csv", index=False)
    fw = []
    for (c, f), g in W[(W["future_week"] >= 1) & W["obs"].notna()].groupby(["county", "future_week"]):
        fw.append({"county": c, "future_week": int(f), "n": int(len(g)), "inside": int(g["inside"].sum()),
                   "coverage": float(g["inside"].mean()), "env_rel_width_median": q(g["env_rel_width"])[0],
                   "P0_mae": float(g["P0_abs_err"].mean())})
    FW = pd.DataFrame(fw); FW.to_csv(out / "projection_envelope_by_future_week.csv", index=False)
    rows = []
    for (c, h), g in W.groupby(["county", "h"]):
        ok = g["obs"].notna()
        r = {"county": c, "h": int(h), "n_origins": int(len(g)), "coverage": float(g.loc[ok, "inside"].mean())}
        r["env_rel_width_median"], r["env_rel_width_q1"], r["env_rel_width_q3"] = q(g["env_rel_width"])
        r["P0_over_obs_median"], r["P0_over_obs_q1"], r["P0_over_obs_q3"] = q(g.loc[ok, "P0_over_obs"])
        r["P0_abs_err_median"] = q(g.loc[ok, "P0_abs_err"])[0]
        for ph in ("growth", "decline"):
            gp = g[ok & (g["realized_phase"] == ph)]
            r[f"P0_over_obs_median_{ph}"] = q(gp["P0_over_obs"])[0]; r[f"n_{ph}"] = int(len(gp))
        for s in P5[1:]:
            r[f"pct_{s}_median"] = q(g[f"pct_{s}"])[0]
        rows.append(r)
    E = pd.DataFrame(rows); E.to_csv(out / "projection_envelope_by_lead.csv", index=False)
    sep = []
    for (c, o), g in W.groupby(["county", "origin"]):
        g = g.sort_values("h")
        for s in P5[1:]:
            r = {"county": c, "origin": o.date(), "scenario": s}
            for t in THRESH:
                hit = g.loc[g[f"pct_{s}"].abs() >= t, "h"]
                r[f"first_h_{t}pct"] = int(hit.iloc[0]) if len(hit) else np.nan
            r["pct_at_h8"] = float(g.loc[g["h"] == g["h"].max(), f"pct_{s}"].iloc[0])
            sep.append(r)
    Sp = pd.DataFrame(sep); Sp.to_csv(out / "projection_separation_by_origin.csv", index=False)
    Ss = Sp.groupby(["county", "scenario"]).agg(
        n=("origin", "size"), **{f"median_first_h_{t}pct": (f"first_h_{t}pct", "median") for t in THRESH},
        **{f"n_never_{t}pct": (f"first_h_{t}pct", lambda x: int(x.isna().sum())) for t in THRESH},
        median_pct_at_h8=("pct_at_h8", "median")).reset_index()
    Ss.to_csv(out / "projection_separation_summary.csv", index=False)

    # ---------------- Phase 18 hindsight scenarios
    Dd = pd.read_csv(dp, parse_dates=["date"], usecols=["county", "period", "model", "delay", "scenario", "date", "adm"])
    Dd = Dd[(Dd["model"] == A.model) & (Dd["delay"] == A.delay)]
    rows = []
    for (c, per), g in Dd.groupby(["county", "period"]):
        start = g["date"].min()
        g = g.assign(week=((g["date"] - start).dt.days // 7))
        wk = g.groupby(["scenario", "week"])["adm"].mean().unstack("scenario")
        wstart = g.groupby("week")["date"].min()
        for s in [x for x in wk.columns if x != "S0"]:
            rel = 100 * (wk[s] - wk["S0"]) / wk["S0"]
            r = {"county": c, "period": per, "scenario": s, "n_weeks": int(len(rel)), "period_start": str(start.date())}
            for t in THRESH:
                hit = rel.index[rel.abs() >= t]
                r[f"first_week_{t}pct"] = str(wstart[hit[0]].date()) if len(hit) else ""
                r[f"weeks_from_start_{t}pct"] = int(hit[0]) if len(hit) else np.nan
            k = rel.abs().idxmax(); r["max_abs_pct"] = float(rel[k]); r["max_week"] = str(wstart[k].date())
            r["pct_total_admissions"] = float(100 * (g[g["scenario"] == s]["adm"].sum() / g[g["scenario"] == "S0"]["adm"].sum() - 1))
            rows.append(r)
    H = pd.DataFrame(rows); H.to_csv(out / "hindsight_separation.csv", index=False)

    log("Phase 18B, primary chain, by week ahead (median across origins):")
    log(E[["county", "h", "n_origins", "coverage", "env_rel_width_median", "P0_over_obs_median",
           "P0_over_obs_median_growth", "P0_over_obs_median_decline", "pct_P3_median", "pct_P4_median"]].round(3).to_string(index=False))
    log("\nWholly future weeks (week 1 = first week beginning after the origin):")
    log(FW.round(3).to_string(index=False))
    log("\nSeparation from P0 (median first week ahead reaching 1, 5, 10 %):")
    log(Ss.to_string(index=False))
    log("\nPhase 18 hindsight scenarios, separation from S0:")
    log(H[["county", "period", "scenario", "first_week_1pct", "first_week_5pct", "first_week_10pct", "max_abs_pct", "max_week",
           "pct_total_admissions"]].round(1).to_string(index=False))
    V.write_manifest(out, __file__, vars(A), [pp, dp, Path(__file__).resolve().parent / "v5_common.py"])
    log(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
