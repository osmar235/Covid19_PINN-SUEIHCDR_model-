#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Main figures of V5 / IGE V1, drawn only from saved outputs (V5_IGE_V1\\analysis\\outputs and the dated phase folders).
Same drawing helpers and style as the release figures (analysis/make_figures.py of covid19_ode_repro v1.1.0):
ReportLab vector drawing, Arial, Okabe Ito colours; each figure saved as editable SVG, PDF and 300 dpi PNG.
Run from the project root with the figures environment (.venv_figures):
    python V5_IGE_V1\\analysis\\make_figures_v5.py --out V5_IGE_V1\\figures
Deterministic: no random numbers; the same inputs give the same drawings.
"""
import argparse, hashlib, json, math, os, sys, datetime as dt, platform
from pathlib import Path
import numpy as np
import pandas as pd
from reportlab.graphics.shapes import Drawing, String, Line, Rect, PolyLine, Polygon, Circle, Group
from reportlab.graphics import renderSVG, renderPDF
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import pypdfium2 as pdfium


def font_path(var, candidates):
    p = os.environ.get(var)
    if p and Path(p).is_file():
        return p
    for c in candidates:
        if Path(c).is_file():
            return c
    raise FileNotFoundError("Set " + var + " to an installed TrueType font path")


pdfmetrics.registerFont(TTFont("FigureArial", font_path("FIGURE_FONT_REGULAR", [
    r"C:\Windows\Fonts\arial.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"])))
pdfmetrics.registerFont(TTFont("FigureArialBold", font_path("FIGURE_FONT_BOLD", [
    r"C:\Windows\Fonts\arialbd.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"])))

C = ["San Diego", "Los Angeles", "San Francisco"]
CITY = {"San Diego": "SanDiego", "Los Angeles": "LosAngeles", "San Francisco": "SanFrancisco"}
BLUE = "#0072B2"; ORANGE = "#D55E00"; GREEN = "#009E73"; PURPLE = "#8657A3"; SKY = "#56B4E9"; YELLOW = "#E69F00"
BLACK = "#252525"; GRAY = "#707070"
VCOL = {"L2": GRAY, "L3": ORANGE, "L3B": BLUE, "L3T": GREEN}
PER = [("P2_Winter20", "Winter\n2020-21", "2020-10-01", "2021-03-31"), ("P3_Delta", "Alpha,\nDelta", "2021-04-01", "2021-11-30"),
       ("P4_Omicron", "Omicron\nBA.1", "2021-12-01", "2022-04-30"), ("P5_BA2_BA5", "BA.2 to\nBA.5", "2022-05-01", "2022-12-31")]
OUT = None


def col(x):
    return HexColor(x)


def text(d, x, y, s, size=9, bold=False, color=BLACK, anchor="start"):
    d.add(String(x, y, str(s), fontName="FigureArialBold" if bold else "FigureArial", fontSize=size,
                 fillColor=col(color), textAnchor=anchor))


def line(d, x1, y1, x2, y2, color=BLACK, width=.9, dash=None):
    d.add(Line(x1, y1, x2, y2, strokeColor=col(color), strokeWidth=width, strokeDashArray=dash or []))


def dot(d, x, y, color, r=2.2):
    d.add(Circle(x, y, r, fillColor=col(color), strokeColor=None))


def box(d, x, y, w, h, lines, fill="#F2F5F7", stroke="#A8B4BD", size=9):
    d.add(Rect(x, y, w, h, rx=5, ry=5, fillColor=col(fill), strokeColor=col(stroke), strokeWidth=.7))
    for i, s in enumerate(lines):
        text(d, x + w / 2, y + h / 2 + (len(lines) - 1) * 6 - 12 * i - 3, s, size, bold=i == 0, anchor="middle")


def arrow(d, x1, y1, x2, y2, label="", color=GRAY, dash=None, lx=0, ly=5):
    line(d, x1, y1, x2, y2, color, 1, dash)
    a = math.atan2(y2 - y1, x2 - x1); sz = 4.5
    pts = [x2, y2, x2 - sz * math.cos(a - .5), y2 - sz * math.sin(a - .5), x2 - sz * math.cos(a + .5), y2 - sz * math.sin(a + .5)]
    d.add(Polygon(pts, fillColor=col(color), strokeColor=None))
    if label:
        text(d, (x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, 8, anchor="middle", color=color)


def legend(d, y, items, x=47, size=8.6):
    for label, color, style in items:
        if style == "dot":
            dot(d, x + 7, y, color, 2)
        elif style == "box":
            d.add(Rect(x + 2, y - 4, 11, 8, fillColor=col(color), strokeColor=None))
        else:
            line(d, x, y, x + 15, y, color, 1.6, [4, 2] if style == "dash" else None)
        text(d, x + 20, y - 3, label, size); x += 20 + len(label) * 4.25 + 15


class Ax:
    def __init__(self, d, x, y, w, h, title, xlim, ylim, xticks, yticks, xlabel="", ylabel="", xformat=None, yformat=None, tsize=9.4):
        self.d = d; self.x = x; self.y = y; self.w = w; self.h = h; self.xlim = xlim; self.ylim = ylim
        if title:
            text(d, x, y + h + 11, title, tsize, True)
        for v in yticks:
            z = self.py(v); line(d, x, z, x + w, z, "#DFE4E8", .45)
            text(d, x - 5, z - 2.8, yformat(v) if yformat else f"{v:g}", 7.8, anchor="end", color=GRAY)
        for v in xticks:
            z = self.px(v); line(d, z, y, z, y - 3, GRAY, .5)
            lab = xformat(v) if xformat else f"{v:g}"
            for k, part in enumerate(str(lab).split("\n")):
                text(d, z, y - 13 - 9 * k, part, 7.8, anchor="middle", color=GRAY)
        line(d, x, y, x + w, y, GRAY, .6); line(d, x, y, x, y + h, GRAY, .6)
        if xlabel:
            text(d, x + w / 2, y - 27, xlabel, 8.3, anchor="middle")
        if ylabel:
            g = Group(); g.translate(x - 31, y + h / 2); g.rotate(90)
            g.add(String(0, 0, ylabel, fontName="FigureArial", fontSize=8.3, textAnchor="middle", fillColor=col(BLACK))); d.add(g)

    def px(self, v):
        return self.x + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def py(self, v):
        v = min(max(v, self.ylim[0]), self.ylim[1])
        return self.y + (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def plot(self, xx, yy, color=BLUE, width=1.2, dash=None, points=False, only=False, r=1.7, gap=8):
        pairs = [(float(a), float(b)) for a, b in zip(xx, yy) if np.isfinite(a) and np.isfinite(b)]
        segs, cur = [], []
        for a, b in pairs:          # break the line where the series has a gap of more than 8 days
            if cur and gap is not None and a - cur[-1][0] > gap:
                segs.append(cur); cur = []
            cur.append((a, b))
        if cur:
            segs.append(cur)
        if not only:
            for s in segs:
                coords = [v for a, b in s for v in (self.px(a), self.py(b))]
                if len(coords) > 3:
                    self.d.add(PolyLine(coords, strokeColor=col(color), strokeWidth=width, strokeDashArray=dash or [], fillColor=None))
        if points or only:
            for a, b in pairs:
                dot(self.d, self.px(a), self.py(b), color, r)

    def hline(self, y, color=GRAY, dash=None, width=.8):
        line(self.d, self.x, self.py(y), self.x + self.w, self.py(y), color, width, dash)

    def vline(self, x, color=GRAY, dash=None):
        line(self.d, self.px(x), self.y, self.px(x), self.y + self.h, color, .6, dash)

    def band(self, lo, hi, fill="#EDF5F0"):
        self.d.add(Rect(self.x, self.py(lo), self.w, self.py(hi) - self.py(lo), fillColor=col(fill), strokeColor=None))

    def vband(self, x0, x1, fill="#F3F5F7"):
        self.d.add(Rect(self.px(x0), self.y, self.px(x1) - self.px(x0), self.h, fillColor=col(fill), strokeColor=None))

    def whisker(self, x, lo, hi, color=BLUE, width=1.2):
        xx = self.px(x); y1 = self.py(lo); y2 = self.py(hi)
        line(self.d, xx, y1, xx, y2, color, width); line(self.d, xx - 2.5, y1, xx + 2.5, y1, color, width)
        line(self.d, xx - 2.5, y2, xx + 2.5, y2, color, width)

    def bar(self, x, w, v, color, base=0.0):
        x0 = self.px(x - w / 2); x1 = self.px(x + w / 2); y0 = self.py(base); y1 = self.py(v)
        self.d.add(Rect(x0, min(y0, y1), x1 - x0, abs(y1 - y0), fillColor=col(color), strokeColor=None))


def dateaxis(start, ticks):
    a = pd.Timestamp(start)
    return a, [(pd.Timestamp(t) - a).days for t in ticks], lambda v: (a + pd.Timedelta(days=v)).strftime("%b %y")


def nice_max(v):
    u = 10 ** math.floor(math.log10(v))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * u >= v:
            return m * u


def yticks_for(ym):
    """Ticks from 0 to ym with a round step (1, 2, 2.5 or 5 times a power of ten), 3 to 6 intervals."""
    for n in (4, 5, 3, 6):
        st = ym / n; u = 10 ** math.floor(math.log10(st)); m = st / u
        if any(abs(m - k) < 1e-9 for k in (1, 2, 2.5, 5)):
            return list(np.linspace(0, ym, n + 1))
    return list(np.linspace(0, ym, 5))


def save(d, name):
    svg = OUT / (name + ".svg"); pdf = OUT / (name + ".pdf")
    renderSVG.drawToFile(d, str(svg))
    s = svg.read_text(encoding="utf-8").replace("font-family: FigureArialBold;", "font-family: Arial; font-weight: bold;") \
        .replace("font-family: FigureArial;", "font-family: Arial;")
    svg.write_text(s, encoding="utf-8")
    renderPDF.drawToFile(d, str(pdf))
    doc = pdfium.PdfDocument(str(pdf)); doc[0].render(scale=300 / 72).to_pil().save(OUT / (name + ".png")); doc.close()
    print("saved", name)


def period_shading(ax, a):
    for k, (_, _, s, e) in enumerate(PER):
        if k % 2 == 0:
            ax.vband(max((pd.Timestamp(s) - a).days, ax.xlim[0]), min((pd.Timestamp(e) - a).days, ax.xlim[1]))


# ------------------------------------------------------------------ figures
def fig1():
    d = Drawing(500, 470)
    text(d, 15, 452, "A  Extended SUEIHCDR transmission and observation model", 11, True)
    box(d, 25, 300, 76, 43, ["Susceptible", "S"]); box(d, 159, 300, 65, 43, ["Exposed", "E"])
    box(d, 283, 300, 65, 43, ["Infectious", "I"]); box(d, 403, 291, 82, 61, ["Recovered", "Rpre  R1  R2"])
    box(d, 18, 384, 90, 39, ["Vaccine protected", "Uv"], fill="#E8F2F8")
    box(d, 18, 213, 90, 39, ["Behaviour protected", "Ub"], fill="#E8F4EF")
    arrow(d, 101, 322, 159, 322, "infection"); arrow(d, 224, 322, 283, 322, "progression"); arrow(d, 348, 322, 403, 322, "outflow")
    arrow(d, 45, 343, 45, 384); text(d, 13, 362, "doses", 7.7); arrow(d, 83, 384, 83, 343); text(d, 91, 362, "waning", 7.7)
    arrow(d, 45, 300, 45, 252); text(d, 5, 275, "risk signal", 7.7); arrow(d, 83, 252, 83, 300); text(d, 91, 275, "relaxation", 7.7)
    arrow(d, 108, 399, 180, 343, "escape", BLUE, lx=16, ly=4)
    line(d, 444, 352, 444, 399, BLUE, .9); line(d, 444, 399, 204, 399, BLUE, .9)
    arrow(d, 204, 399, 204, 343, "", BLUE); text(d, 318, 405, "variant dependent reinfection", 8.3, color=BLUE, anchor="middle")
    box(d, 152, 216, 104, 37, ["Reported cases", "ascertainment"], fill="#FBF4E9")
    box(d, 294, 216, 100, 37, ["Admissions", "infection severity"], fill="#FBF4E9")
    arrow(d, 253, 318, 211, 253, "", ORANGE, [3, 2]); arrow(d, 375, 318, 345, 253, "", ORANGE, [3, 2])
    box(d, 404, 216, 88, 37, ["Donor serology", "never fitted"], fill="#F4EEF8")
    line(d, 448, 291, 448, 253, PURPLE, 1, [3, 2]); text(d, 452, 268, "ever infected", 7.4, color=PURPLE)
    text(d, 250, 196, "Solid arrows show state flows; dashed arrows show observations.", 8.2, anchor="middle", color=GRAY)
    text(d, 15, 170, "B  Nested versions, each fitted at 114 weekly origins per county", 11, True)
    steps = [("L2", "vaccination and", "behaviour pools"), ("L3", "+ variant", "immune escape"),
             ("L3B", "+ serology informed", "ascertainment (primary)"), ("L3T", "+ testing linked", "ascertainment")]
    for i, (n, a, b) in enumerate(steps):
        x = 15 + i * 122
        box(d, x, 98, 104, 50, [n, a, b], fill="#EEF4FA" if n == "L3B" else "#F2F5F7", size=8.6)
        if i < 3:
            arrow(d, x + 104, 123, x + 122, 123)
    text(d, 15, 72, "Evaluated for: fit to cases and admissions  |  agreement with donor serology  |  short term admissions", 8.5)
    text(d, 15, 58, "forecasts against ARIMA and persistence  |  continuous reconstruction  |  conditional vaccination scenarios", 8.5)
    text(d, 250, 28, "56 day estimation windows, October 2020 to December 2022; San Diego, Los Angeles and San Francisco counties.",
         8.1, anchor="middle", color=GRAY)
    save(d, "fig1_model_versions")


def fig2(R, root):
    E = pd.read_csv(R / "b1_fit/fit_end_of_window_series.csv", parse_dates=["origin", "target"])
    S = pd.read_csv(R / "b1_fit/fit_summary_end_of_window.csv")
    a, ticks, fmt = dateaxis("2020-09-01", ["2020-10-01", "2021-04-01", "2021-10-01", "2022-04-01", "2022-10-01"])
    end = (pd.Timestamp("2022-12-10") - a).days
    d = Drawing(500, 560)
    legend(d, 545, [("Observed", BLACK, "dot"), ("L2", GRAY, "dash"), ("L3B", BLUE, "line")], x=40)
    for i, c in enumerate(C):
        y = 395 - i * 168
        q = E[(E.county == c) & (E.outcome == "admissions")]
        o = q[q.model == "L3B"].sort_values("target")
        ym = nice_max(1.08 * max(o.obs.max(), q[q.model.isin(["L2", "L3B"])].fitted.max()))
        ax = Ax(d, 44, y, 250, 112, f"{chr(65 + 2 * i)}  {c}  |  end of window admissions", (0, end), (0, ym),
                ticks, yticks_for(ym), ylabel="Admissions per day", xformat=fmt, tsize=8.8)
        period_shading(ax, a)
        ax.plot((o.target - a).dt.days + 3, o.obs, BLACK, only=True, r=1.3)
        l2 = q[q.model == "L2"].sort_values("target"); ax.plot((l2.target - a).dt.days + 3, l2.fitted, GRAY, dash=[3, 2], width=1)
        ax.plot((o.target - a).dt.days + 3, o.fitted, BLUE, width=1.2)
        # right: normalized MAE by period and version
        s = S[(S.county == c) & (S.outcome == "admissions")]
        bx = Ax(d, 332, y, 160, 112, f"{chr(66 + 2 * i)}  Normalized MAE", (0.4, 4.6), (0, 0.8), [1, 2, 3, 4],
                [0, .2, .4, .6, .8], xformat=lambda v: PER[int(v) - 1][1], tsize=8.8)
        for k, (p, _, _, _) in enumerate(PER):
            for j, m in enumerate(["L2", "L3", "L3B", "L3T"]):
                v = s[(s.model == m) & (s.period == p)]["nmae"]
                if len(v):
                    bx.bar(k + 1 + (j - 1.5) * .19, .17, min(float(v.iloc[0]), .8), VCOL[m])
                    if float(v.iloc[0]) > .8:
                        text(d, bx.px(k + 1 + (j - 1.5) * .19), bx.py(.8) - 8, f"{float(v.iloc[0]):.2f}", 6.6, anchor="middle")
    legend(d, 545, [("L2", GRAY, "box"), ("L3", ORANGE, "box"), ("L3B", BLUE, "box"), ("L3T", GREEN, "box")], x=300, size=8)
    text(d, 15, 12, "Fitted values on the last week of each 56 day window (one value per origin); shading alternates the predefined periods.",
         7.9, color=GRAY)
    save(d, "fig2_fit")


def fig3(R):
    P = pd.read_csv(R / "b5_serology/serology_paired_dates.csv", parse_dates=["date"])
    S = pd.read_csv(R / "b5_serology/serology_effect_summary.csv")
    a, ticks, fmt = dateaxis("2020-07-01", ["2020-07-01", "2021-07-01", "2022-07-01", "2022-12-01"])
    end = (pd.Timestamp("2022-12-01") - a).days
    d = Drawing(500, 655)
    legend(d, 640, [("Donor survey", BLACK, "dot"), ("L3 before calibration", ORANGE, "dash"), ("L3B calibrated", BLUE, "line")], x=40)
    for i, c in enumerate(C):
        q = P[P.county == c].sort_values("date"); xx = (q.date - a).dt.days; y = 497 - i * 150
        ax = Ax(d, 43, y, 191, 103, f"{chr(65 + 2 * i)}  {c}", (0, end), (0, 100), ticks, [0, 25, 50, 75, 100],
                ylabel="Ever infected (%)", xformat=fmt)
        ax.plot(xx, q.L3_pp, ORANGE, dash=[4, 2], gap=None); ax.plot(xx, q.L3B_pp, BLUE, gap=None); ax.plot(xx, q.donor_pp, BLACK, only=True)
        ax = Ax(d, 294, y, 186, 103, f"{chr(66 + 2 * i)}  Model minus donor survey", (0, end), (-45, 65), ticks,
                [-40, -20, 0, 20, 40, 60], ylabel="Difference (pp)", xformat=fmt)
        ax.band(-10, 20); ax.hline(-10, GREEN, [3, 2]); ax.hline(20, GREEN, [3, 2]); ax.hline(0, GRAY, [2, 2])
        ax.vline((pd.Timestamp("2022-01-01") - a).days, GRAY, [1, 2])
        ax.plot(xx, q.L3_signed_pp, ORANGE, dash=[4, 2], gap=None); ax.plot(xx, q.L3B_signed_pp, BLUE, points=True, gap=None)
    ax = Ax(d, 43, 70, 437, 90, "G  Mean absolute difference from the donor surveys", (0.3, 9.7), (0, 50), [1, 2, 3, 4, 5, 6, 7, 8, 9],
            [0, 10, 20, 30, 40, 50], ylabel="pp", xformat=lambda v: ["All", "2020-21", "2022"][(int(v) - 1) % 3])
    for i, c in enumerate(C):
        text(d, ax.px(2 + 3 * i), ax.y - 28, c, 8.2, True, anchor="middle")
        for k, era in enumerate(["all", "2020_2021", "2022"]):
            r = S[(S.county == c) & (S.era == era)].iloc[0]; xk = 1 + 3 * i + k
            ax.bar(xk - .17, .3, r.L3_mean_abs_pp, ORANGE); ax.bar(xk + .17, .3, r.L3B_mean_abs_pp, BLUE)
            text(d, ax.px(xk + .17), ax.py(r.L3B_mean_abs_pp) + 3, f"{r.L3B_mean_abs_pp:.1f}", 6.8, anchor="middle")
        if i < 2:
            ax.vline(3.5 + 3 * i, GRAY, [2, 2])
    text(d, 250, 8, "Shading marks the tolerance of -10 to +20 pp declared before the run; it is not an uncertainty interval.",
         7.9, anchor="middle", color=GRAY)
    save(d, "fig3_serology")


def fig4(R):
    S = pd.read_csv(R / "b3_forecast/forecast_summary_by_county_lead_wave.csv")
    d = Drawing(500, 520)
    legend(d, 505, [(m, VCOL[m], "dot") for m in ["L2", "L3", "L3B", "L3T"]], x=150)
    for j, (bench, lab) in enumerate([("ARIMA", "ARIMA"), ("persistence", "persistence")]):
        ax = Ax(d, 52 + j * 230, 330, 200, 140, f"{chr(65 + j)}  Skill against {lab}, weeks after the origin", (0.4, 3.6), (-4, 1),
                [1, 2, 3], [-4, -3, -2, -1, 0, 1], ylabel="Skill (1 - MAE ratio)" if j == 0 else "", xformat=lambda v: C[int(v) - 1], tsize=8.8)
        ax.band(0, 1, "#EDF5F0"); ax.hline(0, GRAY, [3, 2])
        for i, c in enumerate(C):
            for k, m in enumerate(["L2", "L3", "L3B", "L3T"]):
                r = S[(S.model == m) & (S.benchmark == bench) & (S.county == c) & (S.set == "future_h2_4") & (S.period == "all")].iloc[0]
                x = i + 1 + (k - 1.5) * .17
                ax.whisker(x, max(r.skill_lo_b4, -4), min(r.skill_hi_b4, 1), VCOL[m], 1); dot(d, ax.px(x), ax.py(r.skill), VCOL[m], 2.4)
    ax = Ax(d, 52, 120, 200, 140, "C  Skill against ARIMA by period", (0.4, 4.6), (-5.5, 1), [1, 2, 3, 4], [-5, -4, -3, -2, -1, 0, 1],
            ylabel="Skill (1 - MAE ratio)", xformat=lambda v: PER[int(v) - 1][1], tsize=8.8)
    ax.band(0, 1, "#EDF5F0"); ax.hline(0, GRAY, [3, 2])
    marks = {"San Diego": "circle", "Los Angeles": "square", "San Francisco": "triangle"}
    for k, (p, _, _, _) in enumerate(PER):
        for j, m in enumerate(["L2", "L3B"]):
            for i, c in enumerate(C):
                r = S[(S.model == m) & (S.benchmark == "ARIMA") & (S.county == c) & (S.set == "future_h2_4") & (S.period == p)].iloc[0]
                x = ax.px(k + 1 + (j - .5) * .36 + (i - 1) * .09); y = ax.py(r.skill)
                if c == "San Diego":
                    dot(d, x, y, VCOL[m], 2.2)
                elif c == "Los Angeles":
                    d.add(Rect(x - 2, y - 2, 4, 4, fillColor=col(VCOL[m]), strokeColor=None))
                else:
                    d.add(Polygon([x, y + 2.6, x - 2.4, y - 1.8, x + 2.4, y - 1.8], fillColor=col(VCOL[m]), strokeColor=None))
    text(d, 52, 78, "L2 (gray) left, L3B (blue) right; circle San Diego, square Los Angeles, triangle San Francisco", 7.6, color=GRAY)
    ax = Ax(d, 300, 120, 182, 140, "D  Error in the worst 10% of origins", (0.4, 3.6), (0, 100), [1, 2, 3],
            [0, 25, 50, 75, 100], ylabel="Percent of summed error", xformat=lambda v: C[int(v) - 1], tsize=8.8)
    ax.hline(10, GRAY, [3, 2])
    for i, c in enumerate(C):
        for k, m in enumerate(["L2", "L3B"]):
            r = S[(S.model == m) & (S.benchmark == "ARIMA") & (S.county == c) & (S.set == "future_h2_4") & (S.period == "all")].iloc[0]
            ax.bar(i + 1 + (k - .5) * .32, .28, 100 * r.top10_share_model_error, VCOL[m])
            text(d, ax.px(i + 1 + (k - .5) * .32), ax.py(100 * r.top10_share_model_error) + 3, f"{100 * r.top10_share_model_error:.0f}", 7,
                 anchor="middle")
    text(d, 250, 40, "Weeks after the origin: the three forecast weeks that begin after the origin date. Whiskers are 95% moving block",
         7.9, anchor="middle", color=GRAY)
    text(d, 250, 29, "bootstrap intervals (blocks of 4 origins), clipped at -4. Skill above zero means a smaller mean absolute error than",
         7.9, anchor="middle", color=GRAY)
    text(d, 250, 18, "the benchmark; an interval that includes zero is inconclusive. Dashed line in D: the share if all errors were equal.",
         7.9, anchor="middle", color=GRAY)
    save(d, "fig4_forecast")


def fig5(R):
    W = pd.read_csv(R / "c1_reconstruction/reconstruction_weekly.csv", parse_dates=["week_start"])
    Pd = pd.read_csv(R / "c1_reconstruction/reconstruction_by_period.csv")
    a, ticks, fmt = dateaxis("2020-08-01", ["2020-10-01", "2021-04-01", "2021-10-01", "2022-04-01", "2022-10-01"])
    end = (pd.Timestamp("2022-10-20") - a).days
    d = Drawing(500, 520)
    legend(d, 505, [("Observed", BLACK, "dot"), ("Continuous reconstruction", BLUE, "line")], x=120)
    for i, c in enumerate(C):
        q = W[W.county == c].sort_values("week_start"); y = 365 - i * 155
        ym = nice_max(1.06 * max(q.obs.max(), q.model.max()))
        ax = Ax(d, 50, y, 432, 108, f"{chr(65 + i)}  {c}", (0, end), (0, ym), ticks, yticks_for(ym),
                ylabel="Admissions per day", xformat=fmt)
        period_shading(ax, a)
        ax.plot((q.week_start - a).dt.days + 3, q.model, BLUE, width=1.3)
        ax.plot((q.week_start - a).dt.days + 3, q.obs, BLACK, only=True, r=1.4)
        for p, lab, s, e in PER:
            r = Pd[(Pd.county == c) & (Pd.period == p)].iloc[0]
            xm = ((max(pd.Timestamp(s), a) - a).days + (min(pd.Timestamp(e), pd.Timestamp("2022-10-14")) - a).days) / 2
            text(d, ax.px(xm), y + 99, f"{r.ratio:.2f}", 7.8, anchor="middle", color=BLUE)
        full = Pd[(Pd.county == c) & (Pd.period == "full span")].iloc[0]
        text(d, ax.px(5), y + 99, f"total {full.ratio:.2f}", 7.8, color=BLUE)
    text(d, 250, 17, "One simulation per county from 8 August 2020 to 14 October 2022 with the saved weekly parameters and no state",
         7.9, anchor="middle", color=GRAY)
    text(d, 250, 6, "corrections. Numbers: reconstructed over observed admissions in each predefined period (shaded alternately).",
         7.9, anchor="middle", color=GRAY)
    save(d, "fig5_reconstruction")


def fig6(R, root):
    D = pd.read_csv(root / "phase18_scenarios/scenario_daily.csv", parse_dates=["date"],
                    usecols=["county", "period", "model", "delay", "scenario", "date", "adm"])
    v = D[(D.period == "vaccination") & (D.model == "L3B") & (D.delay == 1)]
    Sm = pd.read_csv(root / "phase18_scenarios/scenario_summary.csv"); Sm = Sm[Sm.period == "vaccination"]
    H = pd.read_csv(R / "c3_scenarios/hindsight_separation.csv"); H = H[H.period == "vaccination"]
    d = Drawing(500, 500)
    legend(d, 485, [("Reconstruction", BLUE, "line"), ("Doses 28 days earlier", GREEN, "line"), ("San Francisco pace", PURPLE, "dash")], x=36)
    aa, ticks, fmt = dateaxis("2020-12-12", ["2020-12-12", "2021-06-01", "2021-12-01"])
    for i, c in enumerate(C):
        q = v[v.county == c]; ym = nice_max(1.05 * q[q.scenario.isin(["S0", "V1", "V2"])].adm.max())
        ax = Ax(d, 48, 375 - i * 111, 426, 75, f"{chr(65 + i)}  {c}", (0, 356), (0, ym), ticks, yticks_for(ym),
                ylabel="Admissions/day", xformat=fmt)
        for s, z, dash in [("S0", BLUE, None), ("V2", GREEN, None), ("V1", PURPLE, [4, 2])]:
            qq = q[q.scenario == s]
            if len(qq):
                ax.plot((qq.date - aa).dt.days, qq.adm, z, dash=dash)
        h = H[(H.county == c) & (H.scenario == "V2")]
        if len(h) and h.iloc[0].first_week_5pct:
            ax.vline((pd.Timestamp(h.iloc[0].first_week_5pct) - aa).days, GREEN, [1, 2])
    for j, (title, scen, ylim, yt) in enumerate([("D  No subsequent doses", ["V0"], (0, 700), [0, 200, 400, 600]),
                                                ("E  Earlier or faster vaccination", ["V2", "V1"], (-45, 0), [-40, -20, 0])]):
        ax = Ax(d, 48 + j * 248, 35, 178 + (10 if j == 0 else 0), 79, title, (0, 4), ylim, [1, 2, 3], yt, ylabel="Admissions change (%)",
                xformat=lambda x: ["SD", "LA", "SF"][int(x) - 1])
        for i, c in enumerate(C):
            for s, z, sh in zip(scen, [ORANGE if s == "V0" else GREEN for s in scen] if j == 0 else [GREEN, PURPLE], [0] if j == 0 else [-.11, .11]):
                r = Sm[(Sm.county == c) & (Sm.scenario == s)]
                if r.empty:
                    continue
                prim = r[(r.model == "L3B") & (r.delay == 1)].pct_admissions.iloc[0]
                ax.whisker(i + 1 + sh, r.pct_admissions.min(), r.pct_admissions.max(), z); dot(d, ax.px(i + 1 + sh), ax.py(prim), z, 2.6)
                if j == 0:
                    text(d, ax.px(i + 1) + 7, ax.py(prim) - 3, f"+{prim:.0f}%", 8, color=ORANGE)
    text(d, 250, 4, "Vertical dotted lines: first week the earlier doses scenario differs by 5%. Whiskers span three model chains.",
         7.9, anchor="middle", color=GRAY)
    save(d, "fig6_vaccination")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="V5_IGE_V1/figures")
    ap.add_argument("--results", default="V5_IGE_V1/analysis/outputs")
    A = ap.parse_args()
    root = Path.cwd()
    if not (root / "layer2_admissions.py").exists():
        sys.exit("Run from the project root.")
    OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True); R = root / A.results
    fig1(); fig2(R, root); fig3(R); fig4(R); fig5(R); fig6(R, root)
    files = sorted(OUT.glob("fig*_*.*"))
    man = {"script": Path(__file__).name, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "python": platform.python_version(),
           "fonts": [pdfmetrics.getFont("FigureArial").face.filename, pdfmetrics.getFont("FigureArialBold").face.filename],
           "outputs_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.suffix in (".svg", ".pdf")}}
    (OUT / "figures_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
