#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Phase A (ANALYSIS_PLAN_V5_IGE_V1.md): recompute, from the saved outputs of the dated phases, every number that the
submitted Epidemics manuscript (COVID19_Manuscript_Epidemics_v7.docx) and supplement (v6) report and that V5 / IGE V1
will carry forward, and compare each with the printed value at the printed precision. Also records the SHA-256 of
the model code and of the phase outputs read. No model is run.
Usage (project root):  python V5_IGE_V1\\analysis\\a_reference_check.py --out V5_IGE_V1\\analysis\\outputs\\a_reference
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_common as V

ROOT = V.root_path()
import layer2_admissions as L2

C3 = V.COUNTIES   # San Diego, Los Angeles, San Francisco
# printed values (Epidemics v7 main text and Table S4, supplement v6); tolerance = half a unit of the printed precision
PRINTED = {
    "S4_mean_error": {"L2": [16.68, 64.39, 3.48], "L3": [25.02, 96.96, 4.26], "L3B": [28.14, 134.73, 4.45],
                      "L3T": [20.37, 119.27, 3.82], "ARIMA_ADM": [16.04, 61.37, 2.99], "NAIVE_ADM": [14.88, 58.66, 2.89],
                      "CASELAG": [20.78, 73.35, 2.34]},
    "L3B_minus_ARIMA": {"mean": [12.10, 73.36, 1.47], "lo": [-2.98, -9.26, -0.25], "hi": [35.19, 187.50, 3.23]},
    "sero_mad": {"L3": [0.229, 0.449, 0.153], "L3B": [0.032, 0.079, 0.062]},
    "sero_band_asym": {"L3": [6, 0, 17], "L3B": [19, 20, 17]},
    "sero_band_sym": {"L3B_0.05": [19, 5, 16], "L3B_0.10": [19, 15, 17], "L3_0.05": [0, 0, 2], "L3_0.10": [2, 0, 3],
                      "L3_0.20": [6, 0, 17]},
    "recon_ratio": {"vaccination": [1.092, 1.130, 1.076], "behaviour": [1.244, 1.377, 2.037]},
    "scenario_pct_adm": {"V2": [-22.8, -12.4, -37.5], "V1": [-21.4, -9.0, None], "V0": [312.4, 208.7, 579.8]},
    "future_cov": {"inside": [8, 15, 13], "n": [168, 172, 172]},
    "future_mae": {"P0": [37.66, 189.10, 5.56], "naive": [22.68, 100.34, 3.36]},
}


def dec(x):
    s = f"{x}"
    return len(s.split(".")[1]) if "." in s else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="V5_IGE_V1/analysis/outputs/a_reference")
    A = ap.parse_args()
    out = V.new_out(A.out); log = V.Log(out); rows = []; inputs = []

    def chk(item, county, printed, value):
        if printed is None:
            return
        tol = 0.5 * 10 ** (-dec(printed)) + 1e-12
        ok = bool(abs(value - printed) <= tol)
        rows.append({"item": item, "county": county, "printed": printed, "recomputed": value, "tolerance": tol, "pass": ok})

    # Table S4 and the L3B minus ARIMA interval (saved primary_error_origin.csv; delay 1)
    pe = {}
    for name, folder in V.MODELS:
        p = ROOT / folder / "primary_error_origin.csv"
        if not p.exists():        # Phase 19 saved no primary_error_origin.csv: rebuild it with the same rule
            f = pd.read_csv(ROOT / folder / "forecasts_weekly.csv"); inputs.append(ROOT / folder / "forecasts_weekly.csv")
            f = f[f["h"].isin(L2.PRIMARY_H)].groupby(["county", "origin", "period", "model", "delay"]).agg(
                err=("abs_err", "mean"), n=("abs_err", "count")).reset_index()
            f = f[f["n"] == len(L2.PRIMARY_H)]
        else:
            f = pd.read_csv(p); inputs.append(p)
        pe[name] = f[f["delay"] == 1]
    for i, c in enumerate(C3):
        for m, vals in PRINTED["S4_mean_error"].items():
            src = pe[m] if m in pe else pe["L3B"]
            chk(f"S4 mean error {m}", c, vals[i], float(src[(src["county"] == c) & (src["model"] == m)]["err"].mean()))
        j = pe["L3B"][pe["L3B"]["county"] == c].pivot_table(index="origin", columns="model", values="err").dropna(subset=["L3B", "ARIMA_ADM"])
        d = (j["L3B"] - j["ARIMA_ADM"]).sort_index().to_numpy(); lo, hi = L2.block_boot_ci(d)
        chk("L3B - ARIMA mean", c, PRINTED["L3B_minus_ARIMA"]["mean"][i], float(d.mean()))
        chk("L3B - ARIMA 2.5%", c, PRINTED["L3B_minus_ARIMA"]["lo"][i], lo)
        chk("L3B - ARIMA 97.5%", c, PRINTED["L3B_minus_ARIMA"]["hi"][i], hi)

    # serology (Correction C1 check file)
    sp = ROOT / "phase17b_serology_c1/serology_check.csv"; inputs.append(sp)
    S = pd.read_csv(sp); S = S[S["used_for"] == "validation"]
    col = {"L3": "L3_phase17_ever_compartments", "L3B": "L3B_ever_compartments"}
    for i, c in enumerate(C3):
        g = S[S["county"] == c]
        for m in ("L3", "L3B"):
            dd = g[col[m]] - g["sero"]
            chk(f"serology mean |diff| {m}", c, PRINTED["sero_mad"][m][i], float(dd.abs().mean()))
            chk(f"serology band -0.10..+0.20 {m}", c, PRINTED["sero_band_asym"][m][i], int(((dd >= -0.10 - 1e-12) & (dd <= 0.20 + 1e-12)).sum()))
        for key, vals in PRINTED["sero_band_sym"].items():
            m, w = key.split("_"); dd = (g[col[m]] - g["sero"]).abs()
            chk(f"serology band +-{w} {m}", c, vals[i], int((dd <= float(w) + 1e-12).sum()))

    # Phase 18 reconstruction and scenarios (primary chain)
    rp = ROOT / "phase18_scenarios/reconstruction.csv"; spp = ROOT / "phase18_scenarios/scenario_summary.csv"; inputs += [rp, spp]
    R = pd.read_csv(rp); R = R[(R["model"] == "L3B") & (R["delay"] == 1)]
    Sc = pd.read_csv(spp); Sc = Sc[(Sc["model"] == "L3B") & (Sc["delay"] == 1)]
    for i, c in enumerate(C3):
        for per, vals in PRINTED["recon_ratio"].items():
            chk(f"reconstruction ratio {per}", c, vals[i], float(R[(R["county"] == c) & (R["period"] == per)]["ratio"].iloc[0]))
        for sc, vals in PRINTED["scenario_pct_adm"].items():
            x = Sc[(Sc["county"] == c) & (Sc["scenario"] == sc)]
            if len(x):
                chk(f"scenario {sc} % admissions", c, vals[i], float(x["pct_admissions"].iloc[0]))

    # Phase 18B: first four wholly future weeks (week_start > origin), five scenario envelope and status quo error
    pp = ROOT / "phase18b_projections_v2/projections_weekly.csv"; inputs.append(pp)
    P = pd.read_csv(pp, parse_dates=["origin", "week_start"])
    P = P[(P["model"] == "L3B") & (P["delay"] == 1) & P["scenario"].isin(["P0", "P1", "P2", "P3", "P4"])]
    W = P.pivot_table(index=["county", "origin", "h", "week_start"], columns="scenario", values="pred").reset_index()
    W = W.join(P[P["scenario"] == "P0"].set_index(["county", "origin", "h"])[["obs", "naive_pred"]], on=["county", "origin", "h"])
    W = W[W["week_start"] > W["origin"]].sort_values(["county", "origin", "h"])
    W = W.groupby(["county", "origin"]).head(4)
    W["inside"] = (W["obs"] >= W[["P0", "P1", "P2", "P3", "P4"]].min(axis=1)) & (W["obs"] <= W[["P0", "P1", "P2", "P3", "P4"]].max(axis=1))
    for i, c in enumerate(C3):
        g = W[(W["county"] == c) & W["obs"].notna()]
        chk("future weeks 1-4 inside envelope", c, PRINTED["future_cov"]["inside"][i], int(g["inside"].sum()))
        chk("future weeks 1-4 scored", c, PRINTED["future_cov"]["n"][i], int(len(g)))
        chk("future weeks 1-4 MAE status quo", c, PRINTED["future_mae"]["P0"][i], float((g["P0"] - g["obs"]).abs().mean()))
        chk("future weeks 1-4 MAE persistence", c, PRINTED["future_mae"]["naive"][i], float((g["naive_pred"] - g["obs"]).abs().mean()))

    T = pd.DataFrame(rows); T.to_csv(out / "reference_check.csv", index=False)
    code = {f: V.sha(ROOT / f) for f in ("layer2_admissions.py", "layer3_escape.py", "layer3b_sero.py", "layer3t_tests.py",
                                         "scenarios_phase18.py", "layer1c_recalibration.py") if (ROOT / f).exists()}
    (out / "code_hashes.json").write_text(json.dumps(code, indent=2), encoding="utf-8")
    log(T.to_string(index=False))
    log(f"\n{int(T['pass'].sum())} of {len(T)} printed values reproduced; failures: {int((~T['pass']).sum())}")
    V.write_manifest(out, __file__, vars(A), inputs + [Path(__file__).resolve().parent / "v5_common.py"])
    log(f"Saved to {out}/")


if __name__ == "__main__":
    main()
