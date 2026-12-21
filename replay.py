"""Regenerate the S1 Data values of Qiu et al. 2026 (PLOS One, e0353692) with NumPy's legacy
RandomState and compare every cell with the published CSV files in s1_data/.

Three seeds, one per figure:
  Fig 3  seed 42   Mesh-Only map (draws 0-1199), then LSE-MGN map (draws 1200-2399)
  Fig 5  seed 123  Kt = lognormal (draws 0-499), attention noise (500-999), CV (1000-1199)
  Fig 6  seed 21   four NRMSE curves, 30 draws each (0-119)

Writes compare.csv (published, generated = exact generator output before rounding, diff) and
exits non-zero unless every value equals the generated one at its printed precision.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "s1_data"

GEN = {}   # (file, column) -> generated values in file row order

# ---- Fig 3: error heat maps, seed 42 -------------------------------------------------------
rs = np.random.RandomState(42)
aspect = np.linspace(1.0, 5.0, 40)
poro = np.linspace(0.10, 0.35, 30)
X, Q = np.meshgrid(aspect, poro)                       # rows: porosity, columns: aspect ratio
mesh = 0.03 + 0.01 * (X - 1) ** 1.5 + 0.08 * (Q - 0.10) + rs.normal(0, 0.008, X.shape)
lse = 0.025 + 0.002 * (X - 1) + 0.02 * (Q - 0.10) + rs.normal(0, 0.005, X.shape)
GEN[("fig3_error_heatmap_mesh_only.csv", "relative_error_surv")] = mesh.ravel()
GEN[("fig3_error_heatmap_lse_mgn.csv", "relative_error_surv")] = lse.ravel()

# ---- Fig 5b and 5c: attention, seed 123 ----------------------------------------------------
rs = np.random.RandomState(123)
Kt = np.clip(rs.lognormal(0.5, 0.4, 500), 0.5, None)
alpha = np.clip(0.15 + 0.12 * np.log(Kt) + rs.normal(0, 0.08, 500), 0.01, None)
cv = rs.normal(0.18, 0.05, 200)
GEN[("fig5b_attention_vs_Kt.csv", "stress_concentration_Kt")] = Kt
GEN[("fig5b_attention_vs_Kt.csv", "mean_attention_alpha")] = alpha
GEN[("fig5c_attention_cv_histogram.csv", "attention_CV")] = cv

# ---- Fig 6: out-of-distribution NRMSE curves, seed 21 ---------------------------------------
rs = np.random.RandomState(21)
p = np.linspace(0.10, 0.40, 30)
curves = [("NRMSE_LSE_MGN", 0.03, 0.002, 0.015, 1.2, 0.003),
          ("NRMSE_3D_ResNet50", 0.18, 0.010, 0.250, 1.5, 0.010),
          ("NRMSE_PointNetPP", 0.15, 0.005, 0.120, 1.3, 0.008),
          ("NRMSE_E3NN", 0.11, 0.003, 0.060, 1.2, 0.005)]
for name, base, slope, rise, power, sd in curves:
    y = base + slope * (p - 0.10) / 0.30 + rise * (np.maximum(p - 0.20, 0) / 0.20) ** power
    GEN[("fig6_ood_generalization.csv", name)] = y + rs.normal(0, sd, 30)

# ---- compare -------------------------------------------------------------------------------
out, tally = [], {}
for (fname, col), gen in GEN.items():
    rows = list(csv.DictReader(open(DATA / fname, encoding="utf-8")))
    assert len(rows) == len(gen), (fname, len(rows), len(gen))
    ok = 0
    for i, r in enumerate(rows):
        text = r[col]
        decimals = len(text.split(".")[1]) if "." in text else 0
        pub, g = float(text), float(gen[i])
        good = abs(pub - g) <= 0.5 * 10 ** -decimals + 1e-12
        ok += good
        d = pub - g
        out.append({"file": fname, "row": i + 1, "column": col, "published": text,
                    "generated": repr(g), "diff": "0" if d == 0 else f"{d:.2e}"})
    tally[(fname, col)] = (ok, len(rows))

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

# ---- the whole files, byte for byte: round as printed, write with Python's csv module ---------
def rebuilt(fname):
    cols = [c for (f, c) in GEN if f == fname]
    header = open(DATA / fname, encoding="utf-8").readline().rstrip("\r\n").split(",")
    n = len(GEN[(fname, cols[0])])
    dec = {"relative_error_surv": 6, "stress_concentration_Kt": 4, "mean_attention_alpha": 4, "attention_CV": 4}
    lines = [",".join(header)]
    for i in range(n):
        cells = []
        for h in header:
            if h == "aspect_ratio":
                cells.append(repr(round(float(X.ravel()[i]), 4)))
            elif h == "porosity" and fname.startswith("fig3"):
                cells.append(repr(round(float(Q.ravel()[i]), 4)))
            elif h == "porosity":
                cells.append(repr(round(float(p[i]), 4)))
            elif h == "microstructure_id":
                cells.append(str(i + 1))
            else:
                cells.append(repr(round(float(GEN[(fname, h)][i]), dec.get(h, 6))))
        lines.append(",".join(cells))
    return ("\r\n".join(lines) + "\r\n").encode()


files = sorted({f for (f, c) in GEN})
same = [f for f in files if rebuilt(f) == (DATA / f).read_bytes()]

# ---- blocks: seed, normal-draw positions (0-based) and cells reproduced, for blocks.csv ----------
BLOCKS = [(42, "fig3_error_heatmap_mesh_only.csv", "relative_error_surv", 0, 1199),
          (42, "fig3_error_heatmap_lse_mgn.csv", "relative_error_surv", 1200, 2399),
          (123, "fig5b_attention_vs_Kt.csv", "stress_concentration_Kt", 0, 499),
          (123, "fig5b_attention_vs_Kt.csv", "mean_attention_alpha", 500, 999),
          (123, "fig5c_attention_cv_histogram.csv", "attention_CV", 1000, 1199),
          (21, "fig6_ood_generalization.csv", "NRMSE_LSE_MGN", 0, 29),
          (21, "fig6_ood_generalization.csv", "NRMSE_3D_ResNet50", 30, 59),
          (21, "fig6_ood_generalization.csv", "NRMSE_PointNetPP", 60, 89),
          (21, "fig6_ood_generalization.csv", "NRMSE_E3NN", 90, 119)]
with open(HERE / "blocks.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["seed", "generator", "file", "column", "first_draw", "last_draw", "cells_reproduced"])
    for seed, fname, col, a, b in BLOCKS:
        w.writerow([seed, "numpy RandomState normal", fname, col, a, b, tally[(fname, col)][0]])

n_ok = n_all = 0
for (fname, col), (ok, n) in tally.items():
    print(f"{fname:36s} {col:24s} {ok:5d} of {n:5d}")
    n_ok += ok
    n_all += n
print(f"\nWhole files rebuilt byte for byte (rounded values written with Python's csv module): "
      f"{len(same)} of {len(files)}")
print(f"\n{n_ok} of {n_all} published values reproduced at their printed precision.")
sys.exit(0 if n_ok == n_all and len(same) == len(files) else 1)
