"""Consistency checks on the S1 Data files that need no random-number generator.

Reads s1_data/ and figure_comparison.csv (written by make_overlays.py). NumPy only.
"""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    rows = list(csv.DictReader(open(HERE / "s1_data" / name, encoding="utf-8")))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def ranks(x):
    """Average ranks (ties share the mean rank), as in Spearman's rho."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


n = 0


def obs(text):
    global n
    n += 1
    print(f"{n}. {text}")


# ---- Fig 5c ---------------------------------------------------------------------------------
cv = read("fig5c_attention_cv_histogram.csv")["attention_CV"]
obs(f"Fig 5c file: {len(cv)} rows (the paper: '200 test microstructures'); attention_CV mean "
    f"{cv.mean():.4f}, SD {cv.std(ddof=1):.4f} (n-1) / {cv.std():.4f} (n); range {cv.min():.4f}-{cv.max():.4f}. "
    f"The paper reports 0.18 ± 0.05.")

# ---- Fig 5b ---------------------------------------------------------------------------------
d5 = read("fig5b_attention_vs_Kt.csv")
kt, al = d5["stress_concentration_Kt"], d5["mean_attention_alpha"]
obs(f"Fig 5b file: {len(kt)} rows, while the text and S5 Appendix compute the correlations 'across 200 "
    f"test microstructures'.")
obs(f"Fig 5b: Spearman rho(Kt, alpha) = {spearman(kt, al):.3f} over all {len(kt)} rows; "
    f"{spearman(kt[:200], al[:200]):.3f} over the first 200 rows. The paper reports rho_s = 0.61 ± 0.08.")
obs(f"Fig 5b: Kt has {int((kt == 0.5).sum())} value at exactly 0.5 (the minimum; next smallest "
    f"{np.sort(kt)[1]:.4f}); mean_attention_alpha has {int((al == 0.01).sum())} values at exactly 0.01 "
    f"(the minimum; next smallest {np.sort(al)[int((al == 0.01).sum())]:.4f}). Both are floors.")

# ---- grids of Figs 3 and 6 ------------------------------------------------------------------
for name in ("fig3_error_heatmap_mesh_only.csv", "fig3_error_heatmap_lse_mgn.csv"):
    d = read(name)
    X, Q = np.meshgrid(np.linspace(1, 5, 40), np.linspace(0.10, 0.35, 30))
    same = (np.round(X.ravel(), 4) == d["aspect_ratio"]).all() and (np.round(Q.ravel(), 4) == d["porosity"]).all()
    obs(f"{name}: aspect_ratio and porosity columns equal linspace(1, 5, 40) x linspace(0.10, 0.35, 30) "
        f"rounded to 4 decimals, porosity outer: {same}. relative_error_surv range "
        f"{d['relative_error_surv'].min():.6f}-{d['relative_error_surv'].max():.6f}.")
d6 = read("fig6_ood_generalization.csv")
obs(f"fig6_ood_generalization.csv: porosity equals linspace(0.10, 0.40, 30) rounded to 4 decimals: "
    f"{(np.round(np.linspace(0.1, 0.4, 30), 4) == d6['porosity']).all()}; 4 NRMSE columns, of which the "
    f"published Fig 6 legend names 3 (no E3NN curve).")

# ---- Fig 4 (not generator output) -------------------------------------------------------------
g = read("fig4_convergence_gtal.csv")
t = g["iteration"]
f = 0.95 - 0.4 * np.exp(-0.12 * t)
obs(f"Fig 4 GTAL utility_mean equals 0.95 - 0.4*exp(-0.12*iteration) rounded to 6 decimals in "
    f"{int((np.round(f, 6) == g['utility_mean']).sum())} of {len(t)} rows (largest difference {np.abs(f - g['utility_mean']).max():.1e}).")
for name in ("fig4_convergence_gtal.csv", "fig4_convergence_ga.csv", "fig4_convergence_random.csv"):
    d = read(name)
    worst = []
    for col in ("utility_mean", "utility_std"):
        A = np.vander(np.log(d["iteration"]), 12)
        r = d[col] - A @ np.linalg.lstsq(A, d[col], rcond=None)[0]
        worst.append(np.abs(r).max())
    obs(f"{name}: a smooth curve (degree-11 polynomial in log iteration) fits utility_mean within "
        f"{worst[0]:.1e} and utility_std within {worst[1]:.1e}; no random scatter at the printed 6 decimals.")

# ---- figure comparison ------------------------------------------------------------------------
fc = HERE / "figure_comparison.csv"
if fc.exists():
    for r in csv.DictReader(open(fc, encoding="utf-8")):
        if r["compared"].startswith("no curve"):
            obs(f"Fig {r['figure']} {r['series']}: {r['file_values']} file values, all reproduced; no curve for this series in the figure.")
            continue
        obs(f"Fig {r['figure']} {r['series']}: {r['compared']}; {r['agree']} agree within ±{r['tolerance']} "
            f"(largest difference {r['max_abs_diff']}). Published range {r['published_min']}-{r['published_max']}, "
            f"file range {r['file_min']}-{r['file_max']}.")

# ---- blocks by seed (from blocks.csv, written by replay.py) ------------------------------------
bf = HERE / "blocks.csv"
if bf.exists():
    blocks = list(csv.DictReader(open(bf, encoding="utf-8")))
    print("\nBlocks by seed (markdown, for the README):\n")
    print("| seed | generator | blocks | cells | draws used (0-based) | where |")
    print("|---|---|---|---|---|---|")
    tot_b = tot_c = 0
    for seed in dict.fromkeys(b["seed"] for b in blocks):
        bs = [b for b in blocks if b["seed"] == seed]
        lo, hi = min(int(b["first_draw"]) for b in bs), max(int(b["last_draw"]) for b in bs)
        cells = sum(int(b["cells_reproduced"]) for b in bs)
        where = "; ".join(f"`{b['file']}` `{b['column']}` ({b['first_draw']}-{b['last_draw']})" for b in bs)
        print(f"| {seed} | NumPy `RandomState` normal | {len(bs)} | {cells:,} | {lo}-{hi} | {where} |")
        tot_b += len(bs)
        tot_c += cells
    print(f"| **total** | | {tot_b} | {tot_c:,} | | |")
