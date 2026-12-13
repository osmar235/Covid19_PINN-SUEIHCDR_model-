#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
C1 (ANALYSIS_PLAN_V5_IGE_V1.md): one continuous reconstruction over the full span of the saved fits, with no refit.
Uses scenarios_phase18.py unchanged (build_weeks, run_path): week w0 .. w0 + 6 takes the inputs and parameters of the fit
whose window starts on w0 (origin w0 + 56), and the state is carried forward without the weekly E and I corrections.
The span is every week for which such a fit exists: first w0 = first origin - 56, last w0 = last origin - 56, so the
path ends on (last origin - 56) + 6. The true end date is computed from the saved fits and written to span.json.

Outputs: daily path (reconstruction_daily.csv), observed and reconstructed weekly admissions (reconstruction_weekly.csv),
totals and peak timing by predefined period and by calendar month (reconstruction_by_period.csv,
reconstruction_by_month.csv), the blood donor dates inside the span (reconstruction_serology.csv), and a stitch check
(one week from each fitted state must reproduce the saved trajectory).
Usage (project root):  python V5_IGE_V1\\analysis\\c1_reconstruction_full.py --out V5_IGE_V1\\analysis\\outputs\\c1_reconstruction
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_common as V

ROOT = V.root_path()
import layer2_admissions as L2
import layer3b_sero as B
import scenarios_phase18 as S18


def totals(wom, key):
    rows = []
    for k, g in wom.groupby(key):
        rows.append({key: k, "n_weeks": int(len(g)), "obs_total": float(g["obs"].sum() * 7), "model_total": float(g["model"].sum() * 7),
                     "ratio": float(g["model"].sum() / g["obs"].sum()) if g["obs"].sum() > 0 else np.nan,
                     "obs_peak_week": str(g.loc[g["obs"].idxmax(), "week_start"].date()),
                     "model_peak_week": str(g.loc[g["model"].idxmax(), "week_start"].date()),
                     "peak_shift_days": int((g.loc[g["model"].idxmax(), "week_start"] - g.loc[g["obs"].idxmax(), "week_start"]).days),
                     "obs_peak": float(g["obs"].max()), "model_peak": float(g["model"].max())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="V5_IGE_V1/analysis/outputs/c1_reconstruction")
    ap.add_argument("--adm-dir", default="phase15_admissions")
    ap.add_argument("--vax", default="data_epi/statewide-covid-19-vaccines-administered-by-county-booster-metric-archived.csv")
    ap.add_argument("--fits", default="phase17b_layer3b")
    ap.add_argument("--name", default="L3B")
    ap.add_argument("--delay", type=int, default=1)
    ap.add_argument("--counties", default=",".join(V.COUNTIES))
    ap.add_argument("--max-weeks", type=int, default=0, help="smoke tests only")
    A = ap.parse_args()
    out = V.new_out(A.out); log = V.Log(out); inputs = set(); root = str(ROOT)
    counties = [c.strip() for c in A.counties.split(",")]
    vax = str(ROOT / A.vax)
    Pf, Tf = S18.load_fits(root, inputs, A.fits)
    om, cdc = B.load_variants(root, inputs)
    rounds = B.load_commercial_rounds(root, inputs); ca = B.load_ca_cases(root, inputs)
    sero = B.load_serology(root, inputs); sero = sero[sero["source"].isin(B.VALIDATION_SOURCES)]
    daily, weekly, per_rows, mon_rows, sero_rows, checks, span = [], [], [], [], [], [], {}
    for county in counties:
        t_ = time.time()
        D = L2.load_county(root, county, A.adm_dir, vax, inputs); vc = B.load_vax_cum(vax, county, inputs); N = D["N"]
        orig = Pf[(Pf["county"] == county) & (Pf["model"] == A.name) & (Pf["delay"] == A.delay)]["origin"].sort_values()
        a = orig.iloc[0] - pd.Timedelta(days=L2.WINDOW); b = orig.iloc[-1] - pd.Timedelta(days=L2.WINDOW)
        if A.max_weeks:
            b = min(b, a + pd.Timedelta(days=7 * (A.max_weeks - 1)))
        weeks = S18.build_weeks(D, county, A.name, A.delay, Pf, Tf, a, b, om, cdc, vc, rounds, ca)
        for w in weeks:
            X, fE, fI = B.simulate3(w["x_fit"][0], w["beta"], w["dose"], w["s"], w["sh"], w["a_b"], w["omega_b"],
                                    w["omv"], w["ve"], w["f"])
            checks.append({"county": county, "w0": str(w["w0"].date()),
                           "max_rel_state": float(np.abs(X - w["x_fit"]).max() / max(np.abs(w["x_fit"]).max(), 1e-12)),
                           "max_rel_adm": float(np.abs(fI * N * w["ihr"] - w["adm_fit"]).max() / max(np.abs(w["adm_fit"]).max(), 1e-12)),
                           "inputs_match": bool(all(abs(u - v) < 1e-12 for u, v in w["check"].values()))})
        path = S18.run_path(weeks, weeks[0]["x_fit"][0].copy(), N)
        end = path["date"].max()
        span[county] = {"first_w0": str(a.date()), "last_w0": str(b.date()), "path_start": str(path["date"].min().date()),
                        "path_end": str(end.date()), "n_weeks": len(weeks), "first_origin": str(orig.iloc[0].date()),
                        "last_origin": str(orig.iloc[-1].date())}
        p = path.copy(); p.insert(0, "county", county); daily.append(p)
        wom = S18.weekly_obs_model(path, D["wk"].dropna())
        wom["period"] = [L2.period_of(ws) for ws in wom["week_start"]]
        wom["month"] = wom["week_start"].dt.strftime("%Y-%m")
        w2 = wom.copy(); w2.insert(0, "county", county); weekly.append(w2)
        for r in totals(wom, "period"):
            per_rows.append({"county": county, **r})
        full = totals(wom.assign(span="full span"), "span")[0]; full["period"] = full.pop("span")
        per_rows.append({"county": county, **full})
        for r in totals(wom, "month"):
            mon_rows.append({"county": county, **r})
        s0 = path.set_index("date")
        sv = sero[(sero["county"] == county) & (sero["date"] >= path["date"].min()) & (sero["date"] <= end)]
        for d_, v_, src in zip(sv["date"], sv["sero"], sv["source"]):
            diff = float(s0.loc[d_, "ever"]) - v_
            sero_rows.append({"county": county, "source": src, "date": str(d_.date()), "donor_pp": 100 * v_,
                              "reconstruction_pp": 100 * float(s0.loc[d_, "ever"]), "signed_pp": 100 * diff,
                              "within_band": bool(B.SERO_LO <= diff <= B.SERO_HI)})
        log(f"{county}: {len(weeks)} weeks, {span[county]['path_start']} to {span[county]['path_end']}, "
            f"total ratio {per_rows[-1]['ratio']:.3f}, max population error {float((path['pop_sum'] - 1).abs().max()):.2e} "
            f"({time.time() - t_:.0f} s)")
    pd.concat(daily).to_csv(out / "reconstruction_daily.csv", index=False)
    pd.concat(weekly).to_csv(out / "reconstruction_weekly.csv", index=False)
    pd.DataFrame(per_rows).to_csv(out / "reconstruction_by_period.csv", index=False)
    pd.DataFrame(mon_rows).to_csv(out / "reconstruction_by_month.csv", index=False)
    SR = pd.DataFrame(sero_rows); SR.to_csv(out / "reconstruction_serology.csv", index=False)
    C = pd.DataFrame(checks); C.to_csv(out / "stitch_check.csv", index=False)
    meta = {"fits": A.fits, "model": A.name, "delay": A.delay, "span": span,
            "stitch_check": {"max_rel_state": float(C["max_rel_state"].max()), "max_rel_adm": float(C["max_rel_adm"].max()),
                             "inputs_match_all": bool(C["inputs_match"].all())}}
    (out / "span.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log("\nBy period:"); log(pd.DataFrame(per_rows)[["county", "period", "n_weeks", "ratio", "obs_peak_week", "model_peak_week",
                                                     "peak_shift_days", "obs_peak", "model_peak"]].round(3).to_string(index=False))
    if len(SR):
        log("\nDonor dates inside the span:"); log(SR.groupby("county").agg(n=("signed_pp", "size"),
                                                                           mean_abs_pp=("signed_pp", lambda x: float(np.abs(x).mean())),
                                                                           within=("within_band", "sum")).to_string())
    log("\nstitch check:", json.dumps(meta["stitch_check"]))
    V.write_manifest(out, __file__, vars(A), [Path(p) for p in inputs] + [Path(S18.__file__), Path(B.__file__), Path(L2.__file__),
                                                                         Path(__file__).resolve().parent / "v5_common.py"])
    log(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
