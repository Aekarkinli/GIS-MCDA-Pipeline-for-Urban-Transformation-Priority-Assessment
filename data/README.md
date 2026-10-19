# Input data

The pipeline reads its inputs from `data/raw/`. These files are **not distributed**
with the repository: the decision matrix contains building- and parcel-level
attributes linked to individual property records from official municipal and
institutional sources. They are available from the corresponding author
(akarkinli@ohu.edu.tr) upon reasonable request, as stated in the Data Availability
Statement of the article (Land 2026, 15, 1445, https://doi.org/10.3390/land15081445).

## Required files

### `data/raw/Donusum_Oncesi_Veri.mat` (MATLAB v5)

| Variable | Shape | Content |
|---|---|---|
| `Ulasim_Haberlesme_ve_Entegrasyon` | 54 × 38 | Transportation, Communication and Integration |
| `Afet_Yonetimi` | 54 × 1 | Disaster Management |
| `Kent_Fonksiyonlarina_Erisim` | 54 × 203 | Accessibility to Urban Functions |
| `Fiziksel_Ozellikler` | 54 × 17 | Physical Characteristics |
| `Cevresel_Analiz` | 54 × 14 | Environmental Characteristics |
| `Surdurulebilir_Yasam` | 54 × 1 | Sustainable Living |
| `Ekonomik_Analiz` | 54 × 8 | Economic Characteristics |
| `Sosyo_Demografik_Ozellikler` | 54 × 3 | Socio-Demographic Characteristics |
| `Korunacak_Alan_Fonksiyonlari` | 54 × 4 | Protected Area Functions |
| `Jeolojik_Altyapi` | 54 × 2 | Geological Infrastructure |
| `Jeomorfoloji` | 54 × 3 | Geomorphological Characteristics |
| `Atik_Yonetimi_ve_Geri_Donusum` | 54 × 1 | Waste Management and Recycling |
| `Enerji_Yonetimi` | 54 × 4 | Energy Management |
| `Iklimsel_Kosullar` | 54 × 12 | Climatic Conditions |
| `kriter_yonu` | 1 × 311 | Criterion direction per sub-criterion (1 = benefit, 0 = cost), in the column order above |

Rows are the 54 independent property units; the 14 group blocks concatenated in the
order above give the 311 sub-criteria.

### `data/raw/ahp_PID1_Robust_raw_arrays.npz` (NumPy)

| Key | Shape | Content |
|---|---|---|
| `matrix` | 14 × 14 | Consensus AHP pairwise comparison matrix |
| `criteria` | 14 | Main-criterion names (Turkish; mapped by `NPZ_TO_MANUSCRIPT`) |
| `w_cl` | 14 | Classical AHP eigenvector weights |
| `abc_all_weights` | 30 × 14 | ABC weight vectors (30 independent runs) |
| `mde_all_weights` | 30 × 14 | MDE weight vectors (30 independent runs) |
| `best_abc_run_conv`, `best_mde_run_conv` | 250 | Best-run convergence curves |
| `run_data` | 30 | Structured array: `Run_ID`, `ABC_Fitness`, `MDE_Fitness`, `ABC_Time`, `MDE_Time`, `ABC_Corr`, `MDE_Corr` |

### `data/raw/RW1_*.xlsx` (optional)

Spreadsheet with sub-criterion topic names (row 5) and codes (row 7). Used only for
labels; the pipeline falls back to generic labels when it is absent.

## Outputs

`data/processed/` holds the CSV results written by the pipeline. Three files that
reproduce unit-level raw inputs (`active_decision_matrix.csv`,
`consensus_ahp_matrix.csv`, `raw_file_manifest.csv`) are generated locally but are
excluded from version control.
