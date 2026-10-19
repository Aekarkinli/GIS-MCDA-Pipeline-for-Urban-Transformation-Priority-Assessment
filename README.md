# GIS-MCDA Pipeline for Urban Transformation Priority Assessment

[![Article DOI](https://img.shields.io/badge/DOI-10.3390%2Fland15081445-blue)](https://doi.org/10.3390/land15081445)
[![Journal](https://img.shields.io/badge/Land-2026%2C%2015%2C%201445-0a7d3b)](https://doi.org/10.3390/land15081445)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB)](requirements.txt)

> **This repository contains the official analysis code for the article:**
>
> Öztan, Ö.; Bozdağ, A.; Karkınlı, A.E.; Hüsrevoğlu, M.; Eren, F.; Yomralıoğlu, T.;
> Kuçak, R.A.; Ünal, Z. **Variable Screening and Rank-Stability Diagnostics for
> GIS-Based Pre-Transformation Valuation Support in an Istanbul Urban Renewal Area.**
> *Land* **2026**, *15*(8), 1445. https://doi.org/10.3390/land15081445
>
> 📄 Read the open-access article: **https://doi.org/10.3390/land15081445**
> (MDPI, published 11 August 2026, CC BY 4.0)

If you use this code, the workflow, or any of its outputs, **please cite the article
above** (see [How to cite](#how-to-cite)). GitHub's *"Cite this repository"* button
(right-hand sidebar) gives the same reference in APA and BibTeX, generated from
[`CITATION.cff`](CITATION.cff).

---

## About the study

Prioritising properties for early review in dense urban renewal areas is a spatial
multi-criteria decision problem in which physical condition, accessibility,
environmental quality, and hazard exposure must be weighed before formal appraisal.
The article develops a reproducible GIS-based multi-criteria decision analysis
(GIS-MCDA) workflow for pre-transformation valuation support in Fatih Neighbourhood,
Esenler District, Istanbul, covering **54 independent property units**.

- A **311-indicator geodatabase** is screened for local discrimination, leaving
  **284 active sub-criteria** under **10 retained main criteria**.
- Expert pairwise judgments are converted into weights by **six procedures**
  (AHP eigenvector, LLSM, LAD-LP, BWM, ABC, MDE) compared under a common
  log-ratio objective.
- The resulting **TOPSIS** rankings are tested for redundancy, benchmark divergence,
  judgment uncertainty (Monte Carlo), and structural robustness.
- The leading priority tier is stable under calibrated weight variation and realistic
  judgment noise, whereas the wider rank order is sensitive to grouping, weighting,
  normalisation, and scoring choices.

This repository reproduces **every numerical table and every analytical figure**
of the published article (see [Correspondence with the article](#correspondence-with-the-published-article)).

---

## Workflow

![Workflow (Figure 3 of the article)](figures/fig3_methodological_framework.png)

1. **GIS data assembly** — 54 property units × 311 indicators from municipal,
   OpenStreetMap and institutional layers.
2. **Variable screening** — removal of constant sub-criteria (311 → 284);
   redundancy and effective-dimensionality diagnostics.
3. **Weight calibration** — group AHP eigenvector, LLSM, LAD-LP and BWM, plus an
   ABC and MDE near-optimal weight ensemble (60 vectors).
4. **Screened TOPSIS** — benefit/cost ideals with equal within-group allocation;
   entropy, CRITIC, equal-weight and count-adjusted benchmarks.
5. **Uncertainty and robustness** — empirical weight propagation, Monte Carlo
   lognormal perturbation of the judgments (3000 matrices × 6 noise levels),
   leave-one-main-criterion-out, reduced-matrix, single-variable cap,
   normalisation and scoring-rule tests, and the structural priority core.

---

## Repository structure

```
.
├── CITATION.cff                 Citation metadata (article + software)
├── LICENSE                      MIT License (code)
├── requirements.txt             Python dependencies
├── scripts/
│   ├── run_all.py               Runs the full pipeline (both stages)
│   ├── analysis_core.py         Screening, AHP/LLSM/LAD-LP/ABC/MDE calibration,
│   │                            consistency diagnostics, screened TOPSIS, benchmarks,
│   │                            empirical rank propagation, leave-one-group-out,
│   │                            reduced-matrix, cap and scoring robustness
│   └── uncertainty_analysis.py  Monte Carlo judgment perturbation + Best-Worst Method
├── data/
│   ├── README.md                Required input files and their format
│   ├── raw/                     Place the (restricted) input files here
│   └── processed/               Result tables written by the pipeline (CSV)
├── tables/                      LaTeX table fragments used in the article
├── figures/                     Article figures (PDF + PNG)
└── supplementary/
    ├── data_dictionary.md/.csv  Criterion-group data dictionary
    ├── data_code_availability.md
    └── computational_environment.txt
```

---

## Requirements

Python ≥ 3.10 with:

| Package    | Minimum | Tested  | Purpose                                  |
|------------|---------|---------|------------------------------------------|
| numpy      | 1.24    | 2.4.6   | Array computation                        |
| scipy      | 1.11    | 1.16.3  | LP solver (HiGHS), statistics, `.mat` I/O |
| matplotlib | 3.8     | 3.10.9  | Figures                                  |
| openpyxl   | 3.1     | 3.1.5   | Optional: sub-criterion label import     |

```bash
pip install -r requirements.txt
```

No GIS library is required; the spatial evidence enters as a pre-processed decision
matrix.

---

## Quick start

1. Put the input files in `data/raw/` (format in [`data/README.md`](data/README.md)):
   - `Donusum_Oncesi_Veri.mat` — decision matrix (54 × 311) and criterion directions
   - `ahp_PID1_Robust_raw_arrays.npz` — consensus AHP matrix and ABC/MDE ensembles
   - `RW1_*.xlsx` — *optional*, sub-criterion labels
2. Run the full pipeline from the repository root:

   ```bash
   python scripts/run_all.py
   ```

   or the two stages separately:

   ```bash
   python scripts/analysis_core.py
   python scripts/uncertainty_analysis.py
   ```

3. Outputs are written to `data/processed/` (CSV), `tables/` (LaTeX) and
   `figures/` (PDF/PNG). The run takes about 20 s on a standard desktop computer and
   is fully deterministic (fixed random seeds), so the regenerated files match those
   committed here and the values printed in the article.

---

## Correspondence with the published article

| Article item | Repository output |
|---|---|
| Figure 1 (study area), Figure 2 (GIS evidence layers) | `figures/fig1_study_area.png`, `figures/fig2_gis_thematic_maps.png` (cartographic, final published versions) |
| Figure 3 (workflow) | `figures/fig3_methodological_framework.pdf` (final published version) |
| Figure 4 – Redundancy and effective weight | `figures/fig4_redundancy_effective_weight.*` |
| Figure 5 – Calibrated main-criterion weights | `figures/fig5_weight_comparison.*` |
| Figure 6 – Log-ratio calibration diagnostics | `figures/fig6_residual_diagnostics.*` |
| Figure 7 – TOPSIS closeness scores | `figures/fig7_topsis_score_distribution.*` |
| Figure 8 – Rank trajectories (AHP/ABC/MDE) | `figures/fig8_rank_shift_top25.*` |
| Figure 9 – Empirical rank ranges | `figures/fig9_empirical_rank_uncertainty.*` |
| Figure 10 – Judgment-uncertainty propagation | `figures/fig10_judgment_uncertainty.*` |
| Figure 11 – Group profiles of priority units | `figures/fig11_priority_profile_heatmap.*` |
| Figure 12 – Evidence-space ordination (PCA) | `figures/fig12_gis_evidence_embedding.*` |
| Figure 13 – Benchmark weight signatures | `figures/fig13_benchmark_group_weight_signatures.*` |
| Figure 14 – Leave-one-main-criterion-out | `figures/fig14_leave_one_group_out.*` |
| Figure 15 – Reduced-matrix robustness | `figures/fig15_reduced_model_robustness.*` |
| Figure A1 – ABC/MDE convergence | `figures/fig16_convergence.*` |
| Table 2 – Variable screening | `tables/table_active_criteria.tex` |
| Table 4 – Effective sub-criterion weights | `tables/table_effective_subweights.tex` |
| Table 5 – Redundancy diagnostics | `tables/table_redundancy_summary.tex` |
| Table 6 – AHP and calibrated weights | `tables/table_weight_summary.tex` |
| Table 7 – Calibration baselines | `tables/table_calibration_baselines.tex` |
| Table 8 – Best-Worst Method | `tables/table_bwm_comparison.tex` |
| Table 9 – Monte Carlo robustness | `tables/table_monte_carlo_stability.tex` |
| Table 10 – Priority-unit profiles | `tables/table_priority_unit_profiles.tex` |
| Table 11 – Rank agreement with benchmarks | `tables/table_topsis_benchmarks.tex` |
| Table 12 – Leave-one-main-criterion-out | `tables/table_leave_one_group_out.tex` |
| Table 13 – Reduced-matrix robustness | `tables/table_reduced_model_robustness.tex` |
| Table 14 – Priority-core classification | `tables/table_stable_priority_core.tex` |
| Table A1 – Score thresholds | `tables/table_topsis_score_thresholds.tex` |
| Table A2 – Monte Carlo rank intervals | `tables/table_monte_carlo_units.tex` |
| Table A3 – Evolutionary calibration settings | `tables/table_calibration_parameters.tex` |
| Table A4 – Optimisation diagnostics | `tables/table_optimization_performance.tex` |
| Table A5 – Log-ratio residual diagnostics | `tables/table_residual_diagnostics.tex` |
| Table A6 – Local triadic inconsistencies | `tables/table_inconsistency_triads.tex` |
| Table A7 – Largest pairwise residuals | `tables/table_pair_residual_extremes.tex` |
| Table A8 – Benchmark weight concentration | `tables/table_benchmark_group_weights.tex` |
| Table A9 – Normalisation / scoring sensitivity | `tables/table_aggregation_method_sensitivity.tex` |
| Table A10 – Single-variable cap sensitivity | `tables/table_single_variable_cap_sensitivity.tex` |

Tables 1 and 3 (data sources, method roles) are descriptive and are reproduced in
`supplementary/data_dictionary.md` and in the article. The matching CSV for every
table is in `data/processed/`.

---

## Adapting the pipeline to another study area

- `GROUPS` in `scripts/analysis_core.py` maps the `.mat` variable names of the main
  criteria to English labels; `NPZ_TO_MANUSCRIPT` maps the criterion names stored in
  the `.npz` file to the same labels. Edit both to match your own data.
- Replace the two input files in `data/raw/` with your own decision matrix,
  criterion-direction vector, consensus pairwise matrix and (optionally) calibration
  ensembles.
- Monte Carlo settings (`SIGMA_LEVELS`, `N_SAMPLES`, `REFERENCE_SIGMA`, seed) are defined in
  `scripts/uncertainty_analysis.py`.
- The numerical routines (TOPSIS, LLSM, LAD-LP, linear BWM, entropy, CRITIC,
  consistency metrics, residual diagnostics) are general and need no modification.

---

## Data availability

The analysis code is openly available under the MIT License. The input decision
matrix contains building- and parcel-level attributes linked to individual property
records obtained from official municipal and institutional sources, and cannot be
redistributed publicly. As stated in the article's Data Availability Statement, the
data that support the findings are available from the corresponding author
(Ahmet Emin Karkınlı, akarkinli@ohu.edu.tr) upon reasonable request. The aggregate
results, tables and figures needed to check the article are included in this
repository.

---

## How to cite

**Article (please cite this):**

> Öztan, Ö.; Bozdağ, A.; Karkınlı, A.E.; Hüsrevoğlu, M.; Eren, F.; Yomralıoğlu, T.;
> Kuçak, R.A.; Ünal, Z. Variable Screening and Rank-Stability Diagnostics for
> GIS-Based Pre-Transformation Valuation Support in an Istanbul Urban Renewal Area.
> *Land* **2026**, *15*, 1445. https://doi.org/10.3390/land15081445

**BibTeX:**

```bibtex
@article{Oztan2026Land,
  author  = {{\"O}ztan, {\"O}zge and Bozda{\u{g}}, Asl{\i} and Kark{\i}nl{\i}, Ahmet Emin
             and H{\"u}srevo{\u{g}}lu, Mustafa and Eren, Fatih and Yomral{\i}o{\u{g}}lu, Tahsin
             and Ku{\c{c}}ak, Ramazan Alper and {\"U}nal, Zeynep},
  title   = {Variable Screening and Rank-Stability Diagnostics for {GIS}-Based
             Pre-Transformation Valuation Support in an {Istanbul} Urban Renewal Area},
  journal = {Land},
  year    = {2026},
  volume  = {15},
  number  = {8},
  pages   = {1445},
  doi     = {10.3390/land15081445},
  url     = {https://doi.org/10.3390/land15081445},
  issn    = {2073-445X},
  publisher = {MDPI}
}
```

**APA 7:**

> Öztan, Ö., Bozdağ, A., Karkınlı, A. E., Hüsrevoğlu, M., Eren, F., Yomralıoğlu, T.,
> Kuçak, R. A., & Ünal, Z. (2026). Variable screening and rank-stability diagnostics
> for GIS-based pre-transformation valuation support in an Istanbul urban renewal
> area. *Land, 15*(8), 1445. https://doi.org/10.3390/land15081445

---

## Authors

| Author | Affiliation | ORCID |
|---|---|---|
| Özge Öztan | Niğde Ömer Halisdemir University | [0000-0002-4749-3805](https://orcid.org/0000-0002-4749-3805) |
| Aslı Bozdağ | Niğde Ömer Halisdemir University | [0000-0003-2178-6527](https://orcid.org/0000-0003-2178-6527) |
| Ahmet Emin Karkınlı (corresponding) | Niğde Ömer Halisdemir University | [0000-0001-7216-6251](https://orcid.org/0000-0001-7216-6251) |
| Mustafa Hüsrevoğlu | Niğde Ömer Halisdemir University | [0000-0003-1324-9617](https://orcid.org/0000-0003-1324-9617) |
| Fatih Eren | Istanbul Technical University | [0000-0001-7420-3538](https://orcid.org/0000-0001-7420-3538) |
| Tahsin Yomralıoğlu | Istanbul Technical University | [0000-0002-8532-747X](https://orcid.org/0000-0002-8532-747X) |
| Ramazan Alper Kuçak | Istanbul Technical University | [0000-0002-1128-1552](https://orcid.org/0000-0002-1128-1552) |
| Zeynep Ünal | Niğde Ömer Halisdemir University | [0000-0002-9954-1151](https://orcid.org/0000-0002-9954-1151) |

## Funding and acknowledgements

This research was carried out within the scope of **TÜBİTAK 1001 project
no. 323K226**. The authors thank Esenler Municipality for its support, cooperation
and feedback during the pilot implementation of the project.

## License

The code is released under the [MIT License](LICENSE). The article and its figures
are published open access under the
[Creative Commons Attribution (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
licence by MDPI; reuse of the figures requires citation of the article.
