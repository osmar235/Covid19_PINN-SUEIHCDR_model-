#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
B5 (ANALYSIS_PLAN_V5_IGE_V1.md): the effect of serology informed ascertainment on agreement with the blood donor
seroprevalence estimates that were never used in fitting (21 dates per county: 17 monthly CA-1 or CA-3 estimates,
2020-08 to 2021-12, and 4 quarterly 2022 estimates). Reads phase17b_serology_c1/serology_check.csv (Correction C1).

Quantity: model ever infected fraction (R_pre + R_O1 + R_O2 + E + I at the donor date) minus donor seroprevalence,
expressed in percentage points (pp). Versions: L2, L3 (literature ascertainment prior, C1) and L3B (serology calibrated).
Per county and per era (all, 2020 to 2021, 2022): mean, median and IQR of the absolute difference, mean signed difference,
counts inside the asymmetric band of layer3b (-10 to +20 pp) and inside symmetric bands of 5, 10 and 20 pp, and the paired
reduction |L3| - |L3B| (also |L2| - |L3B|) with a moving block bootstrap over chronologically ordered dates
(blocks of 2 and 4, 2000 resamples, seed 20261212), plus the relative reduction 1 - mean|L3B| / mean|L3|.
Usage (project root):  python V5_IGE_V1\\analysis\\b5_serology_effect.py --out V5_IGE_V1\\analysis\\outputs\\b5_serology
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_common as V

ROOT = V.root_path()
import layer3b_sero as L3B

COLS = {"L2": "L2_ever_compartments", "L3": "L3_phase17_ever_compartments", "L3B": "L3B_ever_compartments"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="V5_IGE_V1/analysis/outputs/b5_serology")
    ap.add_argument("--check", default="phase17b_serology_c1/serology_check.csv")
    A = ap.parse_args()
    out = V.new_out(A.out); log = V.Log(out); src = ROOT / A.check
    S = pd.read_csv(src, parse_dates=["date"])
    S = S[S["source"].isin(L3B.VALIDATION_SOURCES)].copy()
    n = S.groupby("county").size()
    log("validation dates per county:", n.to_dict())
    if not (n == 21).all():
        raise RuntimeError("expected 21 donor dates per county")
    S["era"] = np.where(S["date"].dt.year <= 2021, "2020_2021", "2022")
    rows = []
    for _, r in S.sort_values(["county", "date"]).iterrows():
        d = {"county": r["county"], "source": r["source"], "date": r["date"].date(), "era": r["era"],
             "donor_pp": 100 * r["sero"]}
        for m, c in COLS.items():
            d[f"{m}_pp"] = 100 * r[c]; d[f"{m}_signed_pp"] = 100 * (r[c] - r["sero"]); d[f"{m}_abs_pp"] = abs(d[f"{m}_signed_pp"])
        d["reduction_L3_to_L3B_pp"] = d["L3_abs_pp"] - d["L3B_abs_pp"]
        d["reduction_L2_to_L3B_pp"] = d["L2_abs_pp"] - d["L3B_abs_pp"]
        rows.append(d)
    P = pd.DataFrame(rows); P.to_csv(out / "serology_paired_dates.csv", index=False)

    lo_b, hi_b = 100 * L3B.SERO_LO, 100 * L3B.SERO_HI
    rows = []
    for c, g in P.groupby("county"):
        for era, ge in [("all", g)] + list(g.groupby("era")):
            ge = ge.sort_values("date"); r = {"county": c, "era": era, "n_dates": int(len(ge))}
            for m in COLS:
                a = ge[f"{m}_abs_pp"].to_numpy(); s = ge[f"{m}_signed_pp"].to_numpy(); q1, q3 = V.iqr(a)
                r.update({f"{m}_mean_abs_pp": float(a.mean()), f"{m}_median_abs_pp": float(np.median(a)),
                          f"{m}_q1_abs_pp": q1, f"{m}_q3_abs_pp": q3, f"{m}_mean_signed_pp": float(s.mean()),
                          f"{m}_n_band_asym": int(((s >= lo_b - 1e-9) & (s <= hi_b + 1e-9)).sum()),
                          **{f"{m}_n_within_{w}pp": int((a <= w + 1e-9).sum()) for w in (5, 10, 20)}})
            for base in ("L3", "L2"):
                d = ge[f"reduction_{base}_to_L3B_pp"].to_numpy(); ab = ge[f"{base}_abs_pp"].to_numpy(); a3 = ge["L3B_abs_pp"].to_numpy()
                r[f"{base}_to_L3B_mean_reduction_pp"] = float(d.mean())
                r[f"{base}_to_L3B_median_reduction_pp"] = float(np.median(d))
                r[f"{base}_to_L3B_n_dates_improved"] = int((d > 0).sum())
                r[f"{base}_to_L3B_relative_reduction"] = float(1 - a3.mean() / ab.mean()) if ab.mean() > 0 else np.nan
                for blk in (2, 4):
                    r[f"{base}_to_L3B_red_lo_b{blk}"], r[f"{base}_to_L3B_red_hi_b{blk}"] = V.block_boot(d, blk)
                r[f"{base}_to_L3B_relred_lo_b4"], r[f"{base}_to_L3B_relred_hi_b4"] = V.block_boot_pairs(
                    a3, ab, 4, lambda x, y: 1 - x.mean() / y.mean())
            rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(out / "serology_effect_summary.csv", index=False)
    log("\nMean absolute difference with donor estimates (pp) and paired reduction L3 to L3B (block 4 interval):")
    log(R[["county", "era", "n_dates", "L2_mean_abs_pp", "L3_mean_abs_pp", "L3B_mean_abs_pp", "L3B_median_abs_pp",
           "L3B_mean_signed_pp", "L3_to_L3B_mean_reduction_pp", "L3_to_L3B_red_lo_b4", "L3_to_L3B_red_hi_b4",
           "L3_to_L3B_relative_reduction", "L3_n_band_asym", "L3B_n_band_asym"]].round(2).to_string(index=False))
    V.write_manifest(out, __file__, vars(A), [src, Path(__file__).resolve().parent / "v5_common.py"])
    log(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
