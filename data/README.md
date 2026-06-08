# Data folder

This folder is the working directory for all raw inputs and computed outputs.

## Expected input files

Place the following two files here before running the analysis:

### `decision_matrix.mat`

A MATLAB-format (`.mat`) file containing the GIS-derived decision matrix.
The file must include:

- One named variable per criterion group, with keys matching the `GROUPS`
  registry in `analysis_core.py` (e.g. `Ulasim_Haberlesme_ve_Entegrasyon`,
  `Kent_Fonksiyonlarina_Erisim`, …).  Each variable is a
  `(n_alternatives, n_subcriteria)` numeric matrix.

- A `criterion_direction` variable: a `(1, total_subcriteria)` row vector
  with `+1` for benefit criteria (higher is better) and `-1` for cost
  criteria (lower is better).  The length must equal the sum of all
  sub-criterion columns across all groups.

### `ahp_weights.npz`

A NumPy `.npz` archive produced by the AHP solver and metaheuristic
calibrators.  Expected keys:

| Key | Shape | Description |
|-----|-------|-------------|
| `matrix` | `(n_criteria, n_criteria)` | Consensus pairwise comparison matrix |
| `criteria` | `(n_criteria,)` | Criterion label strings (matching `NPZ_TO_MANUSCRIPT` in `analysis_core.py`) |
| `w_cl` | `(n_criteria,)` | Classical AHP eigenvector weights |
| `abc_all_weights` | `(n_runs, n_criteria)` | ABC weight ensemble |
| `mde_all_weights` | `(n_runs, n_criteria)` | MDE weight ensemble |
| `run_data` | structured array | Must contain `ABC_Fitness` and `MDE_Fitness` sub-fields |

## Data availability

The raw decision matrix for the published case study contains building- and
parcel-level attributes linked to individual property records.  These data
are restricted by municipal data-sharing constraints and **cannot be
redistributed publicly**.

The de-identified processed outputs (TOPSIS scores, weight vectors, and
summary statistics) are available from the corresponding author upon
reasonable request.

For the AHP pairwise matrix and aggregate-level results, see the tables in
the companion manuscript and its supplementary materials.

## Output sub-folder

`processed/` is created automatically when the pipeline runs and contains:

- `raw_file_manifest.csv` — SHA-256 checksums of all input files
- `active_criterion_screening.csv` — variable screening results
- `redundancy_summary.csv` — PCA / correlation diagnostics
- `active_topsis_scores.csv` — TOPSIS scores and ranks for all weighting schemes
- `topsis_benchmark_summary.csv` — benchmark method comparison
- `reduced_model_robustness.csv` — group-composite and cluster robustness tests
- `single_variable_cap_sensitivity.csv` — single-indicator cap sensitivity
- `monte_carlo_rank_stability.csv` — Monte Carlo summary (all sigma levels)
- `monte_carlo_unit_stability.csv` — per-unit rank intervals at reference sigma
- `bwm_comparison.csv` — BWM vs AHP comparison metrics
- `bwm_weights.csv` — LLSM and BWM weight vectors side by side
