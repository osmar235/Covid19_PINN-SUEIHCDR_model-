#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Graphical abstract of V5 / IGE V1.1 from saved outputs (same drawing helpers as make_figures_v5.py).
Run from the project root with .venv_figures:
    python V5_IGE_V1.1\\analysis\\graphical_abstract_v51.py --out V5_IGE_V1.1\\submission
"""
import argparse, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "V5_IGE_V1" / "analysis"))
import make_figures_v5 as M
from reportlab.graphics.shapes import Drawing, Rect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="V5_IGE_V1.1/submission")
    ap.add_argument("--results", default="V5_IGE_V1/analysis/outputs")
    A = ap.parse_args()
    root = Path.cwd(); R = root / A.results
    M.OUT = Path(A.out); M.OUT.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(R / "b5_serology/serology_effect_summary.csv"); S = S[S.era == "all"].set_index("county")
    Sm = pd.read_csv(root / "phase18_scenarios/scenario_summary.csv")
    Sm = Sm[(Sm.period == "vaccination") & (Sm.model == "L3B") & (Sm.delay == 1) & (Sm.scenario == "V2")].set_index("county")
    Rc = pd.read_csv(root / "phase18_scenarios/reconstruction.csv")
    Rc = Rc[(Rc.period == "vaccination") & (Rc.model == "L3B") & (Rc.delay == 1)].set_index("county")
    d = Drawing(560, 230)
    M.text(d, 280, 212, "Extending the SUEIHCDR model to multiwave COVID-19 dynamics", 12, True, anchor="middle")
    M.box(d, 12, 30, 150, 165, [""], fill="#EEF4FA")
    M.text(d, 87, 178, "Extended model", 10, True, anchor="middle")
    for k, s in enumerate(["Vaccine and behavior protection", "Variant immune escape", "Serology-informed", "case ascertainment",
                           "114 weekly fits, 2020 to 2022", "San Diego, Los Angeles,", "San Francisco"]):
        M.text(d, 87, 158 - 16 * k, s, 8.6, anchor="middle")
    M.text(d, 87, 48, "Escape: -84% admission fit error", 8, anchor="middle", color=M.BLUE)
    M.text(d, 87, 38, "(Los Angeles, BA.2 to BA.5)", 8, anchor="middle", color=M.BLUE)
    M.arrow(d, 166, 118, 186, 118)
    ax = M.Ax(d, 222, 60, 150, 110, "Gap with donor serosurveys (pp)", (0.4, 3.6), (0, 50), [1, 2, 3], [0, 25, 50],
              xformat=lambda v: ["SD", "LA", "SF"][int(v) - 1], tsize=8.8)
    for i, c in enumerate(M.C):
        ax.bar(i + 1 - .17, .3, S.loc[c, "L3_mean_abs_pp"], M.ORANGE); ax.bar(i + 1 + .17, .3, S.loc[c, "L3B_mean_abs_pp"], M.BLUE)
        M.text(d, ax.px(i + 1 + .17), ax.py(S.loc[c, "L3B_mean_abs_pp"]) + 3, f"{S.loc[c, 'L3B_mean_abs_pp']:.1f}", 7.4, anchor="middle")
    M.legend(d, 30, [("Without serology", M.ORANGE, "box"), ("With serology", M.BLUE, "box")], x=196, size=7.6)
    M.arrow(d, 380, 118, 398, 118)
    M.box(d, 402, 114, 148, 81, [""], fill="#F2F5F7")
    M.text(d, 476, 180, "Continuous reconstruction", 9.2, True, anchor="middle")
    M.text(d, 476, 164, "Dec 2020 to Dec 2021, no corrections", 8, anchor="middle")
    M.text(d, 476, 146, " / ".join(f"{Rc.loc[c, 'ratio']:.2f}" for c in M.C) + " x observed", 9, anchor="middle", color=M.BLUE)
    M.text(d, 476, 131, "admissions (SD / LA / SF); 2022 waves", 8, anchor="middle")
    M.text(d, 476, 120, "overestimated in the 26-month run", 8, anchor="middle")
    M.box(d, 402, 34, 148, 73, [""], fill="#EAF5EF")
    M.text(d, 476, 92, "Vaccinating 4 weeks earlier", 9.2, True, anchor="middle")
    M.text(d, 476, 74, " / ".join(f"{Sm.loc[c, 'pct_admissions']:.0f}%" for c in M.C), 9, anchor="middle", color=M.GREEN)
    M.text(d, 476, 59, "modeled admissions (SD / LA / SF)", 8, anchor="middle")
    M.text(d, 476, 44, "conditional model comparison", 7.6, anchor="middle", color=M.GRAY)
    M.text(d, 280, 12, "Forecasts: smaller error than ARIMA at 172 of 337 weekly origins, but larger mean error.", 8.6, anchor="middle", color=M.GRAY)
    M.save(d, "graphical_abstract_V5_IGE_V1.1")


if __name__ == "__main__":
    main()
