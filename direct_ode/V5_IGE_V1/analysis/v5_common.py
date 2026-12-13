# -*- coding: utf-8 -*-
"""Shared helpers for the V5 / IGE V1 post hoc analyses (ANALYSIS_PLAN_V5_IGE_V1.md).

Every script reads saved outputs of the dated phases from the project root and writes into a NEW folder.
No model is refitted. Scripts are run from the project root:
    python V5_IGE_V1\\analysis\\<script>.py --out V5_IGE_V1\\analysis\\outputs\\<name>
"""
import datetime as dt, hashlib, json, math, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd

COUNTIES = ["San Diego", "Los Angeles", "San Francisco"]
MODELS = [("L2", "phase16_layer2_c1"), ("L3", "phase17_layer3_c1"), ("L3B", "phase17b_layer3b"), ("L3T", "phase19_layer3t")]
DESCRIPTOR = {"L2": "no variant escape", "L3": "variant escape, literature ascertainment prior",
              "L3B": "serology calibrated ascertainment (primary)", "L3T": "testing linked ascertainment"}
BENCH = {"ARIMA_ADM": "ARIMA", "NAIVE_ADM": "persistence", "CASELAG": "case lag"}
PERIOD_LABEL = {"P2_Winter20": "Winter 2020 to 2021", "P3_Delta": "Alpha and Delta, 2021",
                "P4_Omicron": "Omicron BA.1", "P5_BA2_BA5": "BA.2 to BA.5, 2022"}
BOOT_REPS = 2000
BOOT_SEED = 20261212           # new analyses; the historical seed 20261012 is used only to reproduce saved intervals
TOL = 1e-9                     # tie tolerance for paired errors (admissions per day)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def root_path():
    """Project root: the folder that holds layer2_admissions.py (the current directory when run as documented)."""
    here = Path.cwd()
    if not (here / "layer2_admissions.py").exists():
        sys.exit("Run from the project root (the folder with layer2_admissions.py).")
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    return here


def new_out(path):
    out = Path(path)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; choose a new --out")
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_manifest(out, script, args, inputs):
    import scipy
    man = {"script": Path(script).name, "script_sha256": sha(script), "command": " ".join([sys.executable] + sys.argv),
           "args": args, "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "python": platform.python_version(),
           "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
           "inputs_sha256": {str(p): sha(p) for p in sorted(set(inputs))},
           "outputs_sha256": {f.name: sha(f) for f in sorted(Path(out).iterdir())
                              if f.is_file() and f.name not in ("run_manifest.json", "run_log.txt")}}
    (Path(out) / "run_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")


class Log:
    def __init__(self, out):
        self.f = open(Path(out) / "run_log.txt", "w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a); print(s, flush=True); self.f.write(s + "\n"); self.f.flush()


def block_boot(x, block, reps=BOOT_REPS, seed=BOOT_SEED, stat=np.mean):
    """Moving block bootstrap in chronological order (same scheme as layer2_admissions.block_boot_ci).
    Returns the 2.5 and 97.5 percentiles of the statistic, or NaN when the series is too short."""
    x = np.asarray(x, float); n = len(x)
    if n < block + 1:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed); nb = int(math.ceil(n / block)); vals = np.empty(reps)
    for b in range(reps):
        st = rng.integers(0, n - block + 1, size=nb)
        idx = (st[:, None] + np.arange(block)[None, :]).reshape(-1)[:n]
        vals[b] = stat(x[idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def block_boot_pairs(a, b, block, fn, reps=BOOT_REPS, seed=BOOT_SEED):
    """Moving block bootstrap of a statistic of two aligned series, fn(a_sample, b_sample)."""
    a = np.asarray(a, float); b = np.asarray(b, float); n = len(a)
    if n < block + 1:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed); nb = int(math.ceil(n / block)); vals = np.empty(reps)
    for r in range(reps):
        st = rng.integers(0, n - block + 1, size=nb)
        idx = (st[:, None] + np.arange(block)[None, :]).reshape(-1)[:n]
        vals[r] = fn(a[idx], b[idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def iqr(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x):
        return float("nan"), float("nan")
    return float(np.percentile(x, 25)), float(np.percentile(x, 75))


def period_of(d):
    import layer2_admissions as L2
    return L2.period_of(pd.Timestamp(d))
