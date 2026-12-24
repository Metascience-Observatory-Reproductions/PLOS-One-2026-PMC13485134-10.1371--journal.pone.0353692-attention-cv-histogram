# Reproducing data in "Graph-theoretic active learning for the closed-loop discovery of stochastic heterogeneous composites" with a random number generator

**Summary**

- All 3,720 numerical result values in five of the paper's S1 Data files are reproduced exactly by a program built on
  NumPy's legacy `RandomState` normal generator with seeds 42, 123 and 21. Running the program in the Finding
  section rebuilds the five CSV files byte for byte. The files are the source data for Fig 3
  (two error maps), Fig 5b, Fig 5c and Fig 6.
- The screen's original lead was Fig 5c: the 200 "attention stability" values are
  `normal(0.18, 0.05)` draws 1000-1199 from seed 123. The paper reports this quantity as
  "0.18 ± 0.05". The 500 points of Fig 5b (stress concentration and attention weight) are draws
  0-999 of the same stream.
- The paper presents these values as computed results of its trained network and its baselines,
  and S1 Data as "all data used to construct Figures 3–6". It says the 5,000 training
  microstructures are synthetic. It does not say that any of these result values were drawn at random.
- The published Fig 3 and Fig 6 do not plot the file values. The published Fig 3 Mesh-Only map runs to 0.53
  against a file maximum of 0.14. The published Fig 5 has no panels (b) or (c).

**Paper.** Lei Qiu, Shuxin Zhang, Yongbin Yang, Mengdie Wang. "Graph-theoretic active learning for
the closed-loop discovery of stochastic heterogeneous composites." *PLOS One* 2026; 21(8):
e0353692. [doi:10.1371/journal.pone.0353692](https://doi.org/10.1371/journal.pone.0353692) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC13485134).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## How to reproduce

1. **Find the published values.** Open the article
   ([doi:10.1371/journal.pone.0353692](https://doi.org/10.1371/journal.pone.0353692)), go to
   *Supporting information* and download **S1 Data** (`pone.0353692.s008.zip`; also in the PMC
   Open Access copy, `https://pmc-oa-opendata.s3.amazonaws.com/PMC13485134.1/pone.0353692.s008.zip`).
   In its folder `S1_Data/`, the reproduced cells are:
   - `fig3_error_heatmap_mesh_only.csv` and `fig3_error_heatmap_lse_mgn.csv`: column
     `relative_error_surv`, rows 2-1201 of each file;
   - `fig5b_attention_vs_Kt.csv`: columns `stress_concentration_Kt` and `mean_attention_alpha`,
     rows 2-501;
   - `fig5c_attention_cv_histogram.csv`: column `attention_CV`, rows 2-201;
   - `fig6_ood_generalization.csv`: columns `NRMSE_LSE_MGN`, `NRMSE_3D_ResNet50`,
     `NRMSE_PointNetPP`, `NRMSE_E3NN`, rows 2-31.

   The folder `s1_data/` in this repository holds unchanged copies of these five files (and the three
   `fig4_*` files, used only by `checks.py`), so you can compare them with the originals.
2. **Get the code.**
   ```
   git clone https://github.com/Metascience-Observatory-Reproductions/PLOS-One-2026-PMC13485134-10.1371--journal.pone.0353692-attention-cv-histogram.git
   cd PLOS-One-2026-PMC13485134-10.1371--journal.pone.0353692-attention-cv-histogram
   ```
3. **Install.** Python 3, then
   ```
   pip install -r requirements.txt
   ```
   The replay uses only NumPy's legacy `RandomState`, whose stream has not changed between NumPy
   versions. PyMuPDF and matplotlib are needed only for `make_overlays.py`.
4. **Run the replay.**
   ```
   python replay.py
   ```
   It prints:
   ```
   fig3_error_heatmap_mesh_only.csv     relative_error_surv       1200 of  1200
   fig3_error_heatmap_lse_mgn.csv       relative_error_surv       1200 of  1200
   fig5b_attention_vs_Kt.csv            stress_concentration_Kt    500 of   500
   fig5b_attention_vs_Kt.csv            mean_attention_alpha       500 of   500
   fig5c_attention_cv_histogram.csv     attention_CV               200 of   200
   fig6_ood_generalization.csv          NRMSE_LSE_MGN               30 of    30
   fig6_ood_generalization.csv          NRMSE_3D_ResNet50           30 of    30
   fig6_ood_generalization.csv          NRMSE_PointNetPP            30 of    30
   fig6_ood_generalization.csv          NRMSE_E3NN                  30 of    30

   Whole files rebuilt byte for byte (rounded values written with Python's csv module): 5 of 5

   3720 of 3720 published values reproduced at their printed precision.
   ```
   Success is the last line `3720 of 3720 ...` and exit status 0. The script writes
   `compare.csv` with the published value, the exact generated value and their difference for every
   cell.
5. **Check it by hand, without this repository's code.** In a plain Python session:
   ```python
   import numpy as np
   rs = np.random.RandomState(123)
   Kt = rs.lognormal(0.5, 0.4, 500)                 # Fig 5b Kt, draws 0-499
   noise = rs.normal(0, 0.08, 500)                  # Fig 5b attention noise, draws 500-999
   print(np.round(Kt[:3], 4))
   print(np.round(rs.normal(0.18, 0.05, 5), 4))     # Fig 5c, draws 1000-1004
   ```
   It prints `[1.068  2.457  1.8463]` and `[0.1426 0.2084 0.2159 0.13   0.2037]`. These equal:

   | printed | published cell |
   |---|---|
   | 1.068, 2.457, 1.8463 | `fig5b_attention_vs_Kt.csv`, `stress_concentration_Kt`, rows 2-4 |
   | 0.1426, 0.2084, 0.2159, 0.13, 0.2037 | `fig5c_attention_cv_histogram.csv`, `attention_CV`, microstructure_id 1-5 |

## Dataset

S1 Data is described as "Machine-readable CSV files containing all numerical values underlying
means, standard deviations, R 2 , NRMSE, and timing data reported in Tables 1 and 2, and all data
used to construct Figures 3–6" (Supporting information). The Data Availability statement reads
"All relevant data are within the manuscript and its Supporting Information files".

What the paper says each reproduced file is:

- **Fig 5c** (`attention_CV`): "(c) Histogram of attention stability (coefficient of variation of
  the top-10 edge attention weights) across 200 test microstructures" (Fig 5 caption). Results,
  *Interpretability and attention dynamics*: "The coefficient of variation of attention weights for
  the top-10 edges is 0.18 ± 0.05 across test microstructures, indicating stable but
  geometry-dependent attention patterns."
- **Fig 5b** (`stress_concentration_Kt`, `mean_attention_alpha`): "(b) Scatter plot of mean
  attention weight α ¯ i j versus the DEM-derived stress concentration factor K t , i j ( ρ s = 0.61 ± 0.08 )"
  (Fig 5 caption). The same section says the correlations were computed "across 200 test microstructures".
- **Fig 3** (`relative_error_surv`, two files): "The relative error in survival rate prediction is
  plotted against the microcapsule aspect ratio" for the "Mesh-Only" ablation and the LSE-MGN
  (Fig 3 caption).
- **Fig 6** (four NRMSE columns): "the Normalized RMSE for permeability prediction as the test set
  porosity increases beyond the training range (10% to 20%, shaded gray)" (Fig 6 caption).

The paper discloses one synthetic element: "we generated a comprehensive synthetic dataset
comprising 5,000 stochastic microstructures" (*Dataset generation and simulation protocols*), with
labels from LBM and DEM simulations. The reproduced values are not microstructures. They are
errors, attention weights and stress factors that the paper reports as outputs of the trained
models and the DEM solver. Searches of the article for "simulat", "random", "synthetic", "seed",
"illustrat" and "example" found no sentence saying that these result values were drawn at random or are
illustrative.

## Finding

The complete program. It writes the five S1 Data files exactly as published:

```python
import csv
import numpy as np


def write(name, header, rows):
    with open(name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# Fig 3: relative error maps on a 40 x 30 grid of aspect ratio x porosity, seed 42
rs = np.random.RandomState(42)
aspect = np.linspace(1.0, 5.0, 40)
porosity = np.linspace(0.10, 0.35, 30)
X, Q = np.meshgrid(aspect, porosity)
mesh_only = 0.03 + 0.01 * (X - 1) ** 1.5 + 0.08 * (Q - 0.10) + rs.normal(0, 0.008, X.shape)
lse_mgn = 0.025 + 0.002 * (X - 1) + 0.02 * (Q - 0.10) + rs.normal(0, 0.005, X.shape)
for name, err in [("fig3_error_heatmap_mesh_only.csv", mesh_only),
                  ("fig3_error_heatmap_lse_mgn.csv", lse_mgn)]:
    rows = []
    for i in range(30):          # porosity
        for j in range(40):      # aspect ratio
            rows.append([round(X[i, j], 4), round(Q[i, j], 4), round(err[i, j], 6)])
    write(name, ["aspect_ratio", "porosity", "relative_error_surv"], rows)

# Fig 5b and 5c: attention, seed 123
rs = np.random.RandomState(123)
Kt = rs.lognormal(0.5, 0.4, 500)                       # stress concentration factor
Kt = np.clip(Kt, 0.5, None)
alpha = 0.15 + 0.12 * np.log(Kt) + rs.normal(0, 0.08, 500)   # mean attention weight
alpha = np.clip(alpha, 0.01, None)
write("fig5b_attention_vs_Kt.csv", ["stress_concentration_Kt", "mean_attention_alpha"],
      [[round(Kt[i], 4), round(alpha[i], 4)] for i in range(500)])
cv = rs.normal(0.18, 0.05, 200)                        # attention coefficient of variation
write("fig5c_attention_cv_histogram.csv", ["microstructure_id", "attention_CV"],
      [[i + 1, round(cv[i], 4)] for i in range(200)])

# Fig 6: NRMSE against test-set porosity, seed 21
rs = np.random.RandomState(21)
p = np.linspace(0.10, 0.40, 30)
columns = {}
#            name                 base  slope  rise  power  noise SD
for name, base, slope, rise, power, sd in [
        ("NRMSE_LSE_MGN",     0.03, 0.002, 0.015, 1.2, 0.003),
        ("NRMSE_3D_ResNet50", 0.18, 0.010, 0.250, 1.5, 0.010),
        ("NRMSE_PointNetPP",  0.15, 0.005, 0.120, 1.3, 0.008),
        ("NRMSE_E3NN",        0.11, 0.003, 0.060, 1.2, 0.005)]:
    curve = base + slope * (p - 0.10) / 0.30 + rise * (np.maximum(p - 0.20, 0) / 0.20) ** power
    columns[name] = curve + rs.normal(0, sd, 30)
write("fig6_ood_generalization.csv", ["porosity"] + list(columns),
      [[round(p[i], 4)] + [round(columns[c][i], 6) for c in columns] for i in range(30)])
```

- **Fig 3 (2,400 cells).** Each map is a smooth surface plus normal noise. Mesh-Only rises from
  0.03 as `0.01 (aspect − 1)^1.5` (0.08 at aspect 5), with noise SD 0.008. LSE-MGN is a plane
  from 0.025, with noise SD 0.005. Seed 42, draws 0-1199 and 1200-2399, porosity outer and aspect inner.
- **Fig 5b (1,000 cells).** `Kt = lognormal(0.5, 0.4)`, floored at 0.5 (1 cell). The attention
  weight is `0.15 + 0.12 log(Kt) + normal(0, 0.08)`, floored at 0.01 (8 cells), and uses the
  unrounded Kt. Seed 123, draws 0-999.
- **Fig 5c (200 cells).** `normal(0.18, 0.05)`, the same stream continuing at draws 1000-1199.
  Its mean and SD are the "0.18 ± 0.05" the paper reports.
- **Fig 6 (120 cells).** Each model's NRMSE is a flat-then-rising curve through round values at
  10% and 40% porosity: LSE-MGN 0.03 → 0.047, 3D-ResNet-50 0.18 → 0.44, PointNet++ 0.15 → 0.275,
  E3NN 0.11 → 0.173. Normal noise (SD 0.003, 0.010, 0.008, 0.005) is added. Seed 21, 30 draws per column, in column order.
- The paper does not say that any of these values were simulated or drawn at random.

To run and check it, see *How to reproduce*.

## Published vs generated values

First two and last row of each block, from `compare.csv` (all 3,720 rows are there):

| File | Column | Row | Published | Generated, rounded as printed | Generated, exact |
|---|---|---|---|---|---|
| `fig3_error_heatmap_mesh_only.csv` | `relative_error_surv` | 1 | 0.033974 | 0.033974 | 0.0339737132 |
| `fig3_error_heatmap_mesh_only.csv` | `relative_error_surv` | 2 | 0.029222 | 0.029222 | 0.0292223536 |
| `fig3_error_heatmap_mesh_only.csv` | `relative_error_surv` | 1200 | 0.140913 | 0.140913 | 0.1409131234 |
| `fig3_error_heatmap_lse_mgn.csv` | `relative_error_surv` | 1 | 0.025626 | 0.025626 | 0.0256261225 |
| `fig3_error_heatmap_lse_mgn.csv` | `relative_error_surv` | 2 | 0.023058 | 0.023058 | 0.0230581005 |
| `fig3_error_heatmap_lse_mgn.csv` | `relative_error_surv` | 1200 | 0.038347 | 0.038347 | 0.0383467217 |
| `fig5b_attention_vs_Kt.csv` | `stress_concentration_Kt` | 1 | 1.068 | 1.068 | 1.0679573002 |
| `fig5b_attention_vs_Kt.csv` | `stress_concentration_Kt` | 2 | 2.457 | 2.457 | 2.4569928381 |
| `fig5b_attention_vs_Kt.csv` | `stress_concentration_Kt` | 500 | 1.5577 | 1.5577 | 1.5576522335 |
| `fig5b_attention_vs_Kt.csv` | `mean_attention_alpha` | 1 | 0.2181 | 0.2181 | 0.2180524245 |
| `fig5b_attention_vs_Kt.csv` | `mean_attention_alpha` | 2 | 0.2634 | 0.2634 | 0.2634438414 |
| `fig5b_attention_vs_Kt.csv` | `mean_attention_alpha` | 500 | 0.1143 | 0.1143 | 0.1142671293 |
| `fig5c_attention_cv_histogram.csv` | `attention_CV` | 1 | 0.1426 | 0.1426 | 0.1425586267 |
| `fig5c_attention_cv_histogram.csv` | `attention_CV` | 2 | 0.2084 | 0.2084 | 0.2083797363 |
| `fig5c_attention_cv_histogram.csv` | `attention_CV` | 200 | 0.1087 | 0.1087 | 0.1087394520 |
| `fig6_ood_generalization.csv` | `NRMSE_LSE_MGN` | 1 | 0.029844 | 0.029844 | 0.0298441073 |
| `fig6_ood_generalization.csv` | `NRMSE_LSE_MGN` | 30 | 0.049092 | 0.049092 | 0.0490915298 |
| `fig6_ood_generalization.csv` | `NRMSE_3D_ResNet50` | 1 | 0.195679 | 0.195679 | 0.1956788218 |
| `fig6_ood_generalization.csv` | `NRMSE_3D_ResNet50` | 30 | 0.456796 | 0.456796 | 0.4567955097 |
| `fig6_ood_generalization.csv` | `NRMSE_PointNetPP` | 1 | 0.153321 | 0.153321 | 0.1533212950 |
| `fig6_ood_generalization.csv` | `NRMSE_PointNetPP` | 30 | 0.266569 | 0.266569 | 0.2665694616 |
| `fig6_ood_generalization.csv` | `NRMSE_E3NN` | 1 | 0.109353 | 0.109353 | 0.1093525562 |
| `fig6_ood_generalization.csv` | `NRMSE_E3NN` | 30 | 0.167969 | 0.167969 | 0.1679694537 |

## Figures 3 and 6 compared with S1 Data

From `figure_comparison.csv` (written by `make_overlays.py`). The published figures are raster
images. Fig 3 colours were converted to values with the figure's own colour bar. Fig 6 curve heights were read at each file
porosity, calibrated on the figure's gridlines.

| Panel | Series | File values (reproduced) | Compared | Agree | Tolerance | Published range | File range |
|---|---|---|---|---|---|---|---|
| Fig 3a | Mesh-Only | 1,200 (1,200) | 40 aspect-ratio column means | 0 | ±0.02 | 0.028-0.534 | 0.021-0.141 |
| Fig 3b | LSE-MGN | 1,200 (1,200) | 40 aspect-ratio column means | 17 | ±0.02 | 0.024-0.105 | 0.015-0.051 |
| Fig 6 | LSE-MGN | 30 (30) | curve height at 30 porosities | 15 of 30 | ±0.01 | 0.027-0.081 | 0.025-0.049 |
| Fig 6 | 3D-ResNet-50 | 30 (30) | curve height (20 inside the axes) | 0 of 20 | ±0.01 | 0.137-0.49 | 0.164-0.457 |
| Fig 6 | PointNet++ | 30 (30) | curve height (19 inside the axes) | 1 of 19 | ±0.01 | 0.109-0.467 | 0.147-0.270 |
| Fig 6 | E3NN | 30 (30) | no curve in the figure | - | - | - | 0.101-0.168 |

- **Fig 3a does not plot the file.** The published Mesh-Only map runs from 0.03 to 0.53, with
  contours labelled 0.10 to 0.50. The file's map runs from 0.021 to 0.141. The y axes also
  differ: "Volume Fraction (φc)" from 0.02 to 0.12 in the figure, and `porosity` from 0.10 to 0.35 in the file.
- **Fig 3b** is in the same low range as the file (0.024-0.105 against 0.015-0.051). Column means
  agree within 0.02 at 17 of 40 aspect ratios. The largest difference is 0.04, and the published
  map reaches 0.105 where the file stops at 0.051.
- **Fig 6 does not plot the file.** The published 3D-ResNet-50 and PointNet++ curves leave the top of the axes
  (0.5) at about 30% porosity, while the file's values reach 0.457 and 0.270 at 40%. The
  published LSE-MGN curve ends at 0.081, against 0.049 in the file. The file's E3NN column has
  no curve in the figure.
- **Fig 5b and 5c** cannot be compared. The published Fig 5 is a single network drawing; the
  panels (b) and (c) named in its caption and in S1 Data do not appear in the article PDF.

## Figure overlays

Fig 3: the published figure above, and the two S1 Data maps replotted below in the same colour map and
colour limits (all cells are reproduced). Fig 6: the published figure on the left, and on the right the same image
with every S1 Data value drawn as a red marker (red: reproduced by the generator).

![Fig. 3: published, and with the S1 Data values drawn on top](overlays/figure_3_overlay.png)

Fig. 3 of Qiu et al. 2026 (CC BY 4.0), with the S1 Data values drawn on top.

![Fig. 6: published, and with the S1 Data values drawn on top](overlays/figure_6_overlay.png)

Fig. 6 of Qiu et al. 2026 (CC BY 4.0), with the S1 Data values drawn on top.

## Blocks by seed

One generator (NumPy legacy `RandomState`, normal draws) with three seeds, one per figure; from
`python checks.py`:

| seed | generator | blocks | cells | draws used (0-based) | where |
|---|---|---|---|---|---|
| 42 | NumPy `RandomState` normal | 2 | 2,400 | 0-2399 | `fig3_error_heatmap_mesh_only.csv` `relative_error_surv` (0-1199); `fig3_error_heatmap_lse_mgn.csv` `relative_error_surv` (1200-2399) |
| 123 | NumPy `RandomState` normal | 3 | 1,200 | 0-1199 | `fig5b_attention_vs_Kt.csv` `stress_concentration_Kt` (0-499); `fig5b_attention_vs_Kt.csv` `mean_attention_alpha` (500-999); `fig5c_attention_cv_histogram.csv` `attention_CV` (1000-1199) |
| 21 | NumPy `RandomState` normal | 4 | 120 | 0-119 | `fig6_ood_generalization.csv` `NRMSE_LSE_MGN` (0-29); `fig6_ood_generalization.csv` `NRMSE_3D_ResNet50` (30-59); `fig6_ood_generalization.csv` `NRMSE_PointNetPP` (60-89); `fig6_ood_generalization.csv` `NRMSE_E3NN` (90-119) |
| **total** | | 9 | 3,720 | | |

Each seed starts at draw 0 and its blocks follow one another with no gap, so each figure's file
was generated in one pass after reseeding.

## Supporting observations (`python checks.py`)

1. **Fig 5c matches the reported summary.** 200 values, mean 0.1807 and SD 0.0488, against the
   reported "0.18 ± 0.05". These are the mean and SD of the `normal(0.18, 0.05)` call.
2. **Fig 5b has 500 rows, and its correlation is below the reported one.** The text computes the
   correlations "across 200 test microstructures". Spearman ρ(Kt, α) is 0.512 over the 500 rows
   and 0.524 over the first 200, against the reported ρs = 0.61 ± 0.08.
3. **Floors in Fig 5b.** One Kt is exactly 0.5 (the next smallest is 0.5382) and eight attention
   weights are exactly 0.01 (the next is 0.0110). These are the `clip` floors in the program.
4. **The grids are `linspace` grids.** Fig 3 aspect ratio and porosity equal
   `linspace(1, 5, 40)` × `linspace(0.10, 0.35, 30)` and Fig 6 porosity equals
   `linspace(0.10, 0.40, 30)`, all rounded to 4 decimals.
5. **Fig 4 is a set of smooth formulas, not generator output.** The GTAL `utility_mean` equals
   `0.95 − 0.4·exp(−0.12·iteration)` at 6 decimals in 100 of 100 rows. Smooth fits leave residuals of at most
   2.3e-05 in every Fig 4 column, so the columns show no random scatter. The caption describes the
   curves as "the standard deviation over 5 independent optimization runs".
6. **Figure comparisons** (observations 12-17 of `checks.py`): see the table above.

## Not explained

- **Fig 4** (`fig4_convergence_*.csv`, 600 values) is not reproduced by a generator. The GTAL mean
  curve is a closed-form exponential (observation 5). The GA and Random formulas were not recovered.
- **The values plotted in the published Figs 3 and 6** differ from S1 Data (see the comparison above).
  Where those plotted values come from is not known. Fig 5's panels (b) and (c) are not in the article.
- **The small tables of S1 Data** (`table1_*.csv` to `table_s7_*.csv`) hold the mean ± SD values
  printed in Tables 1-2 and the appendices. They are too short to test against a generator and
  were not examined further.

## Open checks

- No earlier version (preprint or thesis) was found or searched beyond the article itself.
- Whether the five-seed means and SDs in Table 1 can come from any set of per-seed results was
  not tested.
- The colour decoding of Fig 3 and the curve tracing of Fig 6 are read off raster images.
  Agreement counts near the tolerance could shift by one or two.

## Status

- Found with `rngdetect` version 0.6.1 (PMC Open Access supplementary-spreadsheet screen, 2026-12-21).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the
  values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | , column 'attention_CV' | `np.random.seed(123)`, then `np.random.normal(0.18, 0.05, 1200)` | — | 1000–1199 | 200 of 200 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `s1_data/` | unchanged copies of eight S1 Data CSV files (five reproduced, three Fig 4 files used by `checks.py`) |
| `replay.py` | regenerates every value with NumPy and compares it; rebuilds the five files byte for byte; writes `compare.csv` and `blocks.csv` |
| `compare.csv` | file, row, column, published, generated (exact), diff for all 3,720 values |
| `blocks.csv` | seed, draw positions and cells of each block |
| `checks.py` | summaries, floors, grids, Fig 4 smoothness, figure comparison, blocks by seed |
| `make_overlays.py` | reads the article PDF from `sources/` and writes `overlays/` and `figure_comparison.csv` |
| `figure_comparison.csv` | per-panel comparison of S1 Data with the published Figs 3 and 6 |
| `overlays/` | `figure_3_overlay.png`, `figure_6_overlay.png` |
| `requirements.txt` | `numpy`; `pymupdf` and `matplotlib` for `make_overlays.py` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python make_overlays.py    # needs sources/10.1371--journal.pone.0353692.pdf, the article PDF
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "The author(s) received no specific funding for this work."
