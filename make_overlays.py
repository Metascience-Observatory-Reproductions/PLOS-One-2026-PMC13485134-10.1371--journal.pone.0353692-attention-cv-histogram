"""Compare the S1 Data files with the published Figs 3 and 6 (raster images in the article PDF).

Reads sources/10.1371--journal.pone.0353692.pdf (not committed; the article PDF from the PMC Open
Access bucket, see README), s1_data/ and compare.csv. Writes
  overlays/figure_3_overlay.png  published Fig 3, and Fig 3 replotted from the two S1 Data files
  overlays/figure_6_overlay.png  published Fig 6, and the same image with the S1 Data values on top
  figure_comparison.csv          the per-panel numbers printed by checks.py

Axis calibration comes only from the figures' own gridlines, tick marks and colour-bar ticks
(pixel positions in the embedded images, written below as named constants).
"""

import csv
from pathlib import Path

import fitz  # PyMuPDF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1371--journal.pone.0353692.pdf"
OUT = HERE / "overlays"
OUT.mkdir(exist_ok=True)


def embedded_image(page_index):
    doc = fitz.open(PDF)
    xref = doc[page_index].get_images(full=True)[0][0]
    pix = fitz.Pixmap(doc, xref)
    if pix.n > 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


def read_csv(name):
    rows = list(csv.DictReader(open(HERE / "s1_data" / name, encoding="utf-8")))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


reproduced = {}
for r in csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")):
    d = 0.0 if r["diff"] == "0" else float(r["diff"])
    dec = len(r["published"].split(".")[1]) if "." in r["published"] else 0
    reproduced[(r["file"], r["column"], int(r["row"]))] = abs(d) <= 0.5 * 10 ** -dec + 1e-12

comparison = []

# ============================================================================================
# Fig 3 (PDF page 14, image 2200 x 869 px): two heat maps and one colour bar
# ============================================================================================
img3 = embedded_image(13)
# Panel frames (dark frame lines): x = 1.0 and 5.0 are the left and right frame lines, which
# carry the first and last labelled ticks; y = 0.12 (top frame) and 0.02 (bottom frame).
PANEL_A_X = (111, 1008)
PANEL_B_X = (1067, 1964)
PANEL_Y = (57, 788)
# Colour bar: inner tick marks at 0.5 (row 140.5) and 0.1 (row 651.5); bar interior columns
# 2076-2104, rows 96-749.
CB_TICK_ROW = {0.5: 140.5, 0.1: 651.5}
CB_COLS, CB_ROWS = (2078, 2102), (97, 748)


def cb_value(row):
    (v1, r1), (v2, r2) = CB_TICK_ROW.items()
    return v1 + (row - r1) * (v2 - v1) / (r2 - r1)


VMAX, VMIN = cb_value(95), cb_value(750)                   # values at the bar's two ends
bar_rows = np.arange(CB_ROWS[0], CB_ROWS[1] + 1)
bar_rgb = img3[bar_rows, CB_COLS[0]:CB_COLS[1]].mean(1)
bar_val = cb_value(bar_rows)


def decode(rgb):
    """Value of each pixel from the nearest colour-bar colour; NaN for contour lines."""
    flat = rgb.reshape(-1, 3).astype(float)
    d = ((flat[:, None, :] - bar_rgb[None, :, :]) ** 2).sum(2)
    k = d.argmin(1)
    v = bar_val[k]
    v[np.sqrt(d[np.arange(len(k)), k]) > 25] = np.nan     # contour lines and labels
    return v.reshape(rgb.shape[:2])


aspect = np.round(np.linspace(1, 5, 40), 4)
files3 = [("fig3_error_heatmap_mesh_only.csv", "(a) Mesh-Only", PANEL_A_X),
          ("fig3_error_heatmap_lse_mgn.csv", "(b) LSE-MGN", PANEL_B_X)]
fig, axes = plt.subplots(2, 1, figsize=(14, 11.5), gridspec_kw={"height_ratios": [1, 1.05]})
axes[0].imshow(img3)
axes[0].set_axis_off()
axes[0].set_title("Fig 3 as published (article PDF)", fontsize=12)
sub = axes[1].get_subplotspec().subgridspec(1, 3, width_ratios=[1, 1, 0.05], wspace=0.15)
axes[1].remove()
titles = []
for k, (fname, label, (x0, x1)) in enumerate(files3):
    d = read_csv(fname)
    grid = d["relative_error_surv"].reshape(30, 40)
    ax = fig.add_subplot(sub[0, k])
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="RdYlBu_r", vmin=VMIN, vmax=VMAX,
                   extent=[1, 5, d["porosity"].min(), d["porosity"].max()])
    ax.set_xlabel("aspect_ratio (S1 Data)")
    if k == 0:
        ax.set_ylabel("porosity (S1 Data)")
    n_rep = sum(reproduced[(fname, "relative_error_surv", i + 1)] for i in range(1200))
    ax.set_title(f"{label}: {fname}\nvalues {grid.min():.3f}-{grid.max():.3f}; "
                 f"{n_rep} of 1200 cells reproduced", fontsize=10, color="tab:red")
    # published colour, decoded with the colour bar, averaged down each aspect-ratio column
    pub = decode(img3[PANEL_Y[0] + 3:PANEL_Y[1] - 2, x0 + 3:x1 - 2])
    cols = x0 + (aspect - 1) / 4 * (x1 - x0)
    pub_col = np.array([np.nanmean(pub[:, int(round(c)) - x0 - 3 - 2:int(round(c)) - x0 - 3 + 3])
                        for c in np.clip(cols, x0 + 6, x1 - 6)])
    file_col = grid.mean(0)
    agree = int((np.abs(pub_col - file_col) <= 0.02).sum())
    comparison.append({"figure": "3" + "ab"[k], "series": label, "file": fname,
                       "file_values": 1200, "reproduced_cells": n_rep,
                       "compared": "40 aspect-ratio column means (published colour decoded with the colour bar)",
                       "agree": agree, "tolerance": 0.02,
                       "published_min": round(float(np.nanmin(pub)), 3), "published_max": round(float(np.nanmax(pub)), 3),
                       "file_min": round(float(grid.min()), 6), "file_max": round(float(grid.max()), 6),
                       "max_abs_diff": round(float(np.abs(pub_col - file_col).max()), 3)})
cax = fig.add_subplot(sub[0, 2])
fig.colorbar(im, cax=cax, label="relative_error_surv (colour limits read from the published colour bar)")
fig.suptitle(f"Fig 3: published (top) and replotted from S1 Data (bottom), same colour map and limits "
             f"{VMIN:.3f}-{VMAX:.3f}.\nColumn means agree within 0.02 for "
             f"{comparison[0]['agree']} of 40 (a) and {comparison[1]['agree']} of 40 (b) aspect ratios",
             fontsize=12)
fig.savefig(OUT / "figure_3_overlay.png", dpi=90, bbox_inches="tight")
plt.close(fig)

# ============================================================================================
# Fig 6 (PDF page 19, image 1650 x 1031 px): line plot
# ============================================================================================
img6 = embedded_image(18)
# Calibration from the figure's gridlines: x = 20 % at column 610.5 and 40 % at column 1633
# (vertical gridlines under the labelled ticks); y = 0.1 at row 753.5 and 0.4 at row 197.5
# (horizontal gridlines under the labelled ticks).
X_TICKS = {20.0: 610.5, 40.0: 1633.0}
Y_TICKS = {0.1: 753.5, 0.4: 197.5}


def lin(ticks):
    (a1, p1), (a2, p2) = ticks.items()
    return lambda v: p1 + (np.asarray(v) - a1) * (p2 - p1) / (a2 - a1), \
        lambda px: a1 + (np.asarray(px) - p1) * (a2 - a1) / (p2 - p1)


x_px, x_val = lin(X_TICKS)
y_px, y_val = lin(Y_TICKS)

rgb = img6.astype(int)
R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
masks = {"NRMSE_LSE_MGN": (R < 50) & (G > 35) & (G < 100) & (B > 95) & (B < 170),
         "NRMSE_3D_ResNet50": (R > 180) & (G > 50) & (G < 130) & (B < 90),
         "NRMSE_PointNetPP": (R < 80) & (G > 120) & (G < 190) & (B > 100) & (B < 170)}
LEGEND = (slice(0, 150), slice(0, 440))                    # legend box, upper left
for m in masks.values():
    m[LEGEND] = False

d6 = read_csv("fig6_ood_generalization.csv")
por = d6["porosity"] * 100
labels = {"NRMSE_LSE_MGN": "LSE-MGN", "NRMSE_3D_ResNet50": "3D-ResNet-50",
          "NRMSE_PointNetPP": "PointNet++", "NRMSE_E3NN": "E3NN (no curve in the figure)"}
markers = {"NRMSE_LSE_MGN": "o", "NRMSE_3D_ResNet50": "s", "NRMSE_PointNetPP": "^", "NRMSE_E3NN": "D"}

H, W = img6.shape[:2]
fig, (a0, a1) = plt.subplots(1, 2, figsize=(20, 6.6))
for ax in (a0, a1):
    ax.imshow(img6)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_axis_off()
a0.set_title("Fig 6 as published (article PDF)", fontsize=12)
summary = []
for col in ["NRMSE_LSE_MGN", "NRMSE_3D_ResNet50", "NRMSE_PointNetPP", "NRMSE_E3NN"]:
    v = d6[col]
    rep = np.array([reproduced[("fig6_ood_generalization.csv", col, i + 1)] for i in range(30)])
    xs, ys = x_px(por), y_px(v)
    a1.plot(xs, ys, "-", color="red", lw=0.8, alpha=0.7)
    a1.scatter(xs[rep], ys[rep], marker=markers[col], s=34, facecolor="none", edgecolor="red", lw=1.4,
               label=f"S1 Data {labels[col]}, reproduced")
    if (~rep).any():
        a1.scatter(xs[~rep], ys[~rep], marker=markers[col], s=34, color="blue", label=f"S1 Data {labels[col]}, other")
    if col not in masks:
        comparison.append({"figure": "6", "series": labels[col], "file": "fig6_ood_generalization.csv",
                           "file_values": 30, "reproduced_cells": int(rep.sum()),
                           "compared": "no curve of this series in the figure", "agree": 0, "tolerance": 0.01,
                           "published_min": "", "published_max": "", "file_min": round(float(v.min()), 6),
                           "file_max": round(float(v.max()), 6), "max_abs_diff": ""})
        continue
    m = masks[col]
    traced = np.full(30, np.nan)
    for i, xc in enumerate(xs):
        c0, c1 = int(round(xc)) - 6, int(round(xc)) + 7
        rows = np.nonzero(m[:, max(c0, 0):min(c1, W)].any(1))[0]
        if len(rows):
            traced[i] = y_val(np.median(rows))
    ok = ~np.isnan(traced)
    diff = v - traced
    agree = int((np.abs(diff[ok]) <= 0.01).sum())
    comparison.append({"figure": "6", "series": labels[col], "file": "fig6_ood_generalization.csv",
                       "file_values": 30, "reproduced_cells": int(rep.sum()),
                       "compared": f"published curve height at the 30 file porosities ({int(ok.sum())} traced)",
                       "agree": agree, "tolerance": 0.01,
                       "published_min": round(float(np.nanmin(traced)), 3), "published_max": round(float(np.nanmax(traced)), 3),
                       "file_min": round(float(v.min()), 6), "file_max": round(float(v.max()), 6),
                       "max_abs_diff": round(float(np.nanmax(np.abs(diff))), 3)})
    summary.append(f"{labels[col]} {agree}/{int(ok.sum())}")
a1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=9, framealpha=0.9)
a1.set_title("Same figure with the S1 Data values drawn on top (red: reproduced by the generator)", fontsize=12)
fig.suptitle("Fig 6: S1 Data value within ±0.01 NRMSE of the published curve: " + ", ".join(summary)
             + "; the E3NN column has no curve in the figure", fontsize=12)
fig.savefig(OUT / "figure_6_overlay.png", dpi=80, bbox_inches="tight")
plt.close(fig)

with open(HERE / "figure_comparison.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(comparison[0]))
    w.writeheader()
    w.writerows(comparison)
for c in comparison:
    print(c)
