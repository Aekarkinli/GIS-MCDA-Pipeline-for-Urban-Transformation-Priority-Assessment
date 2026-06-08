# GIS-MCDA Pipeline for Urban Transformation Priority Assessment

Reproducible Python implementation of the GIS-based multi-criteria decision
analysis (GIS-MCDA) workflow described in the companion manuscript (under
review).  The code covers variable screening, AHP-based weight calibration with
metaheuristic ensembles, screened TOPSIS ranking, and a two-part uncertainty
and robustness analysis.

---

## Overview

Urban transformation projects must prioritise among many candidate units on the
basis of heterogeneous spatial, physical, economic, and environmental evidence.
This pipeline operationalises the five-stage workflow:

```
GIS data assembly  →  Variable screening  →  Weight calibration
      →  Screened TOPSIS  →  Uncertainty and robustness
```

**Stage 1 – GIS data assembly**
: A multi-source decision matrix is assembled from municipal records,
  OpenStreetMap-derived proximity surfaces, meteorological raster layers,
  geological overlays, and socio-demographic statistics.

**Stage 2 – Variable screening**
: Constant sub-criteria (zero variance across alternatives) are removed.
  Redundancy diagnostics (correlation structure, PCA participation ratio for
  effective dimensionality) characterise the retained set.

**Stage 3 – Weight calibration**
: Group-level importance weights are derived from an expert consensus
  pairwise comparison matrix using three estimators:

  - **LLSM** — logarithmic least squares (row geometric mean; Crawford and
    Williams, 1985).
  - **LAD-LP** — least-absolute-deviation linear program, which attains the
    global minimum L1 objective by construction.
  - **Classical AHP eigenvector** (Saaty, 1980), used as the base ranking.

  Two metaheuristic calibrators (ABC and MDE) generate a 60-vector weight
  ensemble by minimising the L1 residual from different starting points.
  The ensemble is used as a near-optimal weight space for rank-stability tests.

**Stage 4 – Screened TOPSIS**
: Vector-normalised TOPSIS with benefit/cost ideal points.  Each group weight
  is distributed equally across its retained sub-criteria (equal within-group
  allocation).  Benchmark variants include entropy, CRITIC, equal-subcriterion,
  equal-main, and count-adjusted weighting.

**Stage 5 – Uncertainty and robustness**
: Two complementary analyses establish the stability of the priority ranking:

  - **Monte Carlo perturbation** — lognormal noise is applied to each
    independent pairwise judgment; 3000 matrices are generated at six noise
    levels and the Spearman rank correlation and top-set retention are
    summarised.
  - **Structural stress tests** — group-composite, correlation-clustered,
    single-variable cap, and scoring-rule variants probe specific modelling
    assumptions.
  - **BWM reconstruction** — Best-Worst Method weights (Rezaei, 2015, 2016)
    are reconstructed from the best and worst reference comparisons of the
    consensus matrix and compared with the AHP-TOPSIS ranking.

---

## Repository structure

```
.
├── analysis_core.py        Stages 1–5: screening, calibration, TOPSIS, robustness
├── uncertainty_analysis.py Monte Carlo perturbation + BWM reconstruction
├── run_all.py              Master script — runs both modules in sequence
├── requirements.txt        Python dependencies
└── data/
    ├── README.md           Data format specification and availability notes
    ├── decision_matrix.mat Decision matrix input (see data/README.md)
    ├── ahp_weights.npz     AHP matrix and calibration ensemble (see data/README.md)
    └── processed/          Auto-generated outputs (CSV, LaTeX)
```

Output figures are written to `figures/` and LaTeX table fragments to `tables/`.

---

## Requirements

Python ≥ 3.10 is recommended.  Install dependencies with:

```bash
pip install -r requirements.txt
```

| Package | Tested version | Purpose |
|---------|---------------|---------|
| numpy   | ≥ 1.24        | Array computation |
| scipy   | ≥ 1.11        | LP solver (HiGHS), statistics |
| matplotlib | ≥ 3.8     | Figures |
| openpyxl | ≥ 3.1       | Optional: sub-criterion label import |

No additional GIS libraries are required; the spatial data are supplied as
a pre-processed decision matrix.

---

## Quick start

1. Place `decision_matrix.mat` and `ahp_weights.npz` in the `data/` folder
   (see `data/README.md` for the expected format).

2. Run the full pipeline:

   ```bash
   python run_all.py
   ```

   Or run the two stages separately:

   ```bash
   python analysis_core.py       # Stages 1–5
   python uncertainty_analysis.py  # Monte Carlo + BWM
   ```

3. Results are written to:
   - `data/processed/*.csv` — numerical outputs and diagnostics
   - `tables/*.tex` — LaTeX-ready table fragments
   - `figures/` — PNG and PDF figures

---

## Adapting to a different dataset

The criterion-group registry (`GROUPS` in `analysis_core.py`) maps `.mat`
variable names to English labels.  To apply the pipeline to a new dataset:

1. Replace `decision_matrix.mat` with your own decision matrix, using the
   same variable-naming convention (or update `GROUPS` to match your names).

2. Replace `ahp_weights.npz` with your own AHP matrix and weight vectors.

3. Update `NPZ_TO_MANUSCRIPT` in `analysis_core.py` if your criterion labels
   differ.

4. Adjust `SIGMA_LEVELS` and `N_SAMPLES` in `uncertainty_analysis.py` to
   suit the scale of your study.

The mathematical functions (`topsis`, `llsm_weights`, `lad_lp_weights`,
`consistency_metrics`, `entropy_weights`, `critic_weights`,
`linear_bwm_weights`, etc.) are fully general and require no modification.

---

## Key algorithmic references

- Saaty, T.L. (1980). *The Analytic Hierarchy Process*. McGraw-Hill.
- Crawford, G. and Williams, C. (1985). A note on the analysis of subjective
  judgment matrices. *Journal of Mathematical Psychology*, 29(4), 387–405.
- Diakoulaki, D., Mavrotas, G. and Papayannakis, L. (1995). Determining
  objective weights in multiple criteria problems: the CRITIC method.
  *Computers & Operations Research*, 22(7), 763–770.
- Hwang, C.L. and Yoon, K. (1981). *Multiple Attribute Decision Making:
  Methods and Applications*. Springer.
- Rezaei, J. (2015). Best-worst multi-criteria decision-making method.
  *Omega*, 53, 49–57.
- Rezaei, J. (2016). Best-worst multi-criteria decision-making method:
  Some properties and a linear model. *Omega*, 64, 126–130.

---

## Data availability

The raw decision matrix for the published case study contains building- and
parcel-level attributes linked to individual property records and cannot be
redistributed publicly.  The de-identified processed outputs and the AHP
pairwise matrix are available from the corresponding author upon reasonable
request.

---

## License

The code in this repository is released under the **MIT License**.
See `LICENSE` for details.
