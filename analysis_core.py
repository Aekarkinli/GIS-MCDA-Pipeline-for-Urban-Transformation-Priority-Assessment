"""GIS-MCDA analysis core: variable screening, weight calibration, TOPSIS ranking.

This module implements the full GIS-based multi-criteria decision analysis
(GIS-MCDA) pipeline described in the companion manuscript:

  Stage 1  GIS data assembly          — load decision matrix and AHP judgments
  Stage 2  Variable screening         — remove constant sub-criteria
  Stage 3  Weight calibration         — AHP eigenvector, LLSM, LAD-LP, ABC/MDE ensemble
  Stage 4  Screened TOPSIS            — benefit-cost ideal-point ranking
  Stage 5  Uncertainty and robustness — benchmark, reduced-model, and structural tests

Inputs (``data/`` folder)
--------------------------
decision_matrix.mat
    A MATLAB-format file containing one named variable per criterion group (key
    names listed in GROUPS below) plus a ``criterion_direction`` vector of +1
    (benefit) and -1 (cost) values with one entry per sub-criterion column.

ahp_weights.npz
    A NumPy archive produced by the AHP solver and metaheuristic calibrators
    (ABC, MDE).  Expected keys:

    ``matrix``     — (n_criteria, n_criteria) consensus pairwise comparison matrix
    ``criteria``   — array of criterion labels matching the group labels in GROUPS
    ``w_cl``       — (n_criteria,) AHP eigenvector weights (classical AHP)
    ``abc_all_weights``  — (n_runs, n_criteria) ABC weight ensemble
    ``mde_all_weights``  — (n_runs, n_criteria) MDE weight ensemble
    ``run_data``         — structured array with ``ABC_Fitness`` and ``MDE_Fitness``

Outputs
-------
All outputs are written under ``data/processed/``, ``tables/``, and ``figures/``.

Usage
-----
    python analysis_core.py

or import and call ``main()`` from another script.
"""

from __future__ import annotations

import csv
import hashlib
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import scipy
import scipy.io as sio
from scipy.optimize import linprog
from scipy.stats import kendalltau, mannwhitneyu, spearmanr


# ---------------------------------------------------------------------------
# Project layout
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
LOGS = ROOT / "logs"

for _d in [PROCESSED, TABLES, FIGURES, LOGS]:
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Criterion-group registry
# Keys are the variable names in the .mat file; values are the English labels
# used in tables and figures.
# ---------------------------------------------------------------------------

GROUPS = [
    ("Ulasim_Haberlesme_ve_Entegrasyon", "Transportation, Communication and Integration"),
    ("Afet_Yonetimi", "Disaster Management"),
    ("Kent_Fonksiyonlarina_Erisim", "Accessibility to Urban Functions"),
    ("Fiziksel_Ozellikler", "Physical Characteristics"),
    ("Cevresel_Analiz", "Environmental Characteristics"),
    ("Surdurulebilir_Yasam", "Sustainable Living"),
    ("Ekonomik_Analiz", "Economic Characteristics"),
    ("Sosyo_Demografik_Ozellikler", "Socio-Demographic Characteristics"),
    ("Korunacak_Alan_Fonksiyonlari", "Protected Area Functions"),
    ("Jeolojik_Altyapi", "Geological Infrastructure"),
    ("Jeomorfoloji", "Geomorphological Characteristics"),
    ("Atik_Yonetimi_ve_Geri_Donusum", "Waste Management and Recycling"),
    ("Enerji_Yonetimi", "Energy Management"),
    ("Iklimsel_Kosullar", "Climatic Conditions"),
]

# Mapping from the label strings stored in the .npz file to the canonical
# English labels used throughout this module.
NPZ_TO_MANUSCRIPT = {
    "Fiziksel Özellikler": "Physical Characteristics",
    "Kent Fonksiyonlarına Erişim": "Accessibility to Urban Functions",
    "Ulaşım, Haberleşme ve Entegrasyon": "Transportation, Communication and Integration",
    "Ekonomik Özellikler": "Economic Characteristics",
    "Çevresel Özellikler": "Environmental Characteristics",
    "İklimsel Koşullar": "Climatic Conditions",
    "Jeolojik Altyapı": "Geological Infrastructure",
    "Jeomorfolojik Özellikler": "Geomorphological Characteristics",
    "Sosyo-Demografik Özellikler": "Socio-Demographic Characteristics",
    "Korunacak Alan Fonksiyonları": "Protected Area Functions",
    "Enerji Yönetimi": "Energy Management",
    "Atık Yönetimi ve Geri Dönüşüm": "Waste Management and Recycling",
    "Afet Yönetimi": "Disaster Management",
    "Sürdürülebilir Yaşam": "Sustainable Living",
}

# Saaty random consistency index table (Saaty, 1980).
RI = {
    1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
    11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59,
}


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def latex_escape(value) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }

    def escape_plain(part: str) -> str:
        for old, new in replacements.items():
            part = part.replace(old, new)
        return part

    pieces = re.split(r"(\$[^$]*\$)", text)
    return "".join(
        part if part.startswith("$") and part.endswith("$") else escape_plain(part)
        for part in pieces
    )


def write_latex_table(
    path: Path,
    rows: list[dict],
    columns: list[tuple[str, str]],
    caption: str,
    label: str,
    align: str | None = None,
) -> None:
    if align is None:
        align = "l" + "r" * (len(columns) - 1)
    lines = [
        r"\begin{table}[H]",
        r"\caption{" + latex_escape(caption) + r"}",
        r"\label{" + label + r"}",
        r"\centering",
        r"\footnotesize",
        r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
        r"\begin{tabular}{" + align + r"}",
        r"\toprule",
        " & ".join(latex_escape(header) for _, header in columns) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(latex_escape(row[key]) for key, _ in columns) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores)
    ranks = np.empty_like(order, dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def ranks_from_weights(weights: np.ndarray) -> np.ndarray:
    order = np.argsort(-weights)
    ranks = np.empty_like(order, dtype=int)
    ranks[order] = np.arange(1, len(weights) + 1)
    return ranks


# ---------------------------------------------------------------------------
# Stage 2: Variable screening
# ---------------------------------------------------------------------------

def build_active_matrix(mat_data: dict):
    """Extract and stack the active (non-constant) sub-criteria columns.

    Parameters
    ----------
    mat_data:
        Dictionary loaded from the decision matrix .mat file.

    Returns
    -------
    X_active:        (n_alternatives, n_active) decision matrix with constant
                     columns removed.
    directions:      (n_active,) array of +1 (benefit) or -1 (cost).
    active_group_index: (n_active,) group index for each retained column.
    active_sub_index:   (n_active,) original 1-based column position.
    group_rows:      List of dicts with per-group screening statistics.
    """
    # Accept either the generic English key or the original Turkish key so the
    # module works both with renamed files and with the as-exported .mat data.
    for _dir_key in ("criterion_direction", "kriter_yonu"):
        if _dir_key in mat_data:
            criterion_direction = mat_data[_dir_key].ravel().astype(int)
            break
    else:
        raise KeyError(
            "Decision matrix .mat must contain a 'criterion_direction' (or "
            "'kriter_yonu') variable with +1/−1 direction values."
        )
    active_blocks = []
    active_dirs = []
    active_group_index = []
    active_sub_index = []
    group_rows = []
    cursor = 0

    for gidx, (key, label) in enumerate(GROUPS):
        block = np.asarray(mat_data[key], dtype=float)
        n_cols = block.shape[1]
        directions = criterion_direction[cursor: cursor + n_cols]
        varying = np.nanmax(block, axis=0) != np.nanmin(block, axis=0)
        active_n = int(varying.sum())
        constant_n = int(n_cols - active_n)
        if active_n:
            active_blocks.append(block[:, varying])
            active_dirs.extend(directions[varying].tolist())
            active_group_index.extend([gidx] * active_n)
            active_sub_index.extend((cursor + np.where(varying)[0] + 1).tolist())
        group_rows.append(
            {
                "Criterion": label,
                "Original sub-criteria": n_cols,
                "Constant sub-criteria": constant_n,
                "Active sub-criteria": active_n,
                "Status": "retained" if active_n else "excluded",
            }
        )
        cursor += n_cols

    X_active = np.hstack(active_blocks)
    return (
        X_active,
        np.asarray(active_dirs, dtype=int),
        np.asarray(active_group_index, dtype=int),
        np.asarray(active_sub_index, dtype=int),
        group_rows,
    )


# ---------------------------------------------------------------------------
# Stage 3: Weight calibration helpers
# ---------------------------------------------------------------------------

def normalize_group_weights_for_active(main_weights, active_counts):
    """Renormalize group weights after excluding empty groups, then distribute
    each group weight equally across its retained sub-criteria."""
    weights = np.asarray(main_weights, dtype=float).copy()
    active_counts = np.asarray(active_counts, dtype=int)
    weights[active_counts == 0] = 0.0
    weights /= weights.sum()
    sub_weights = []
    for weight, count in zip(weights, active_counts):
        if count:
            sub_weights.extend([weight / count] * count)
    return weights, np.asarray(sub_weights, dtype=float)


def llsm_weights(matrix: np.ndarray) -> np.ndarray:
    """Logarithmic Least Squares (geometric-mean) AHP weight estimator.

    Crawford and Williams (1985): the row geometric mean of the pairwise
    comparison matrix is the maximum-likelihood estimator under the
    multiplicative lognormal error model.
    """
    log_rows = np.log(matrix + 1e-100).mean(axis=1)
    weights = np.exp(log_rows - log_rows.max())
    return weights / weights.sum()


def lad_lp_weights(matrix: np.ndarray) -> np.ndarray:
    """Least-Absolute-Deviation (LAD) AHP weight estimator via linear programming.

    Minimises the sum of absolute log-ratio residuals, attaining the global
    minimum L1 objective by construction.  Falls back to LLSM if the LP solver
    fails.
    """
    pairs = []
    obs = []
    n = matrix.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((i, j))
            obs.append(float(np.log(matrix[i, j])))
    m = len(pairs)
    c = np.r_[np.zeros(n), np.ones(m)]
    a_ub, b_ub = [], []
    for k, ((i, j), value) in enumerate(zip(pairs, obs)):
        row = np.zeros(n + m)
        row[i] = 1.0; row[j] = -1.0; row[n + k] = -1.0
        a_ub.append(row); b_ub.append(value)
        row = np.zeros(n + m)
        row[i] = -1.0; row[j] = 1.0; row[n + k] = -1.0
        a_ub.append(row); b_ub.append(-value)
    a_eq = np.zeros((1, n + m))
    a_eq[0, :n] = 1.0
    bounds = [(None, None)] * n + [(0.0, None)] * m
    result = linprog(
        c,
        A_ub=np.asarray(a_ub), b_ub=np.asarray(b_ub),
        A_eq=a_eq, b_eq=np.array([0.0]),
        bounds=bounds, method="highs",
    )
    if not result.success:
        return llsm_weights(matrix)
    y = result.x[:n]
    weights = np.exp(y - y.max())
    return weights / weights.sum()


def consistency_metrics(matrix: np.ndarray, weights: np.ndarray):
    """Return lambda_max, CI, CR, Koczkodaj index, worst triad, and GCI."""
    n = matrix.shape[0]
    eigenvalues = np.linalg.eigvals(matrix)
    lambda_max = float(np.max(np.real(eigenvalues)))
    ci = (lambda_max - n) / (n - 1)
    cr = ci / RI[n]
    koczkodaj = 0.0
    worst = (0, 0, 0)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                ratio = matrix[i, k] / (matrix[i, j] * matrix[j, k])
                inc = min(abs(1.0 - ratio), abs(1.0 - 1.0 / ratio))
                if inc > koczkodaj:
                    koczkodaj = float(inc)
                    worst = (i + 1, j + 1, k + 1)
    log_w = np.log(weights + 1e-100)
    squared = [
        (np.log(matrix[i, j]) - (log_w[i] - log_w[j])) ** 2
        for i in range(n) for j in range(i + 1, n)
    ]
    gci = float(2.0 * sum(squared) / ((n - 1) * (n - 2)))
    return lambda_max, ci, cr, koczkodaj, worst, gci


def objective_l1(matrix: np.ndarray, weights: np.ndarray) -> float:
    w = np.abs(np.asarray(weights, dtype=float))
    w = w / w.sum()
    log_w = np.log(w + 1e-100)
    residuals = [
        abs(np.log(matrix[i, j]) - (log_w[i] - log_w[j]))
        for i in range(matrix.shape[0])
        for j in range(i + 1, matrix.shape[1])
        if matrix[i, j] > 1e-9
    ]
    return float(np.mean(residuals))


def objective_l2(matrix: np.ndarray, weights: np.ndarray) -> float:
    w = np.abs(np.asarray(weights, dtype=float))
    w = w / w.sum()
    log_w = np.log(w + 1e-100)
    residuals = [
        (np.log(matrix[i, j]) - (log_w[i] - log_w[j])) ** 2
        for i in range(matrix.shape[0])
        for j in range(i + 1, matrix.shape[1])
        if matrix[i, j] > 1e-9
    ]
    return float(np.mean(residuals))


def residual_stats(matrix: np.ndarray, weights: np.ndarray):
    w = np.asarray(weights, dtype=float)
    log_w = np.log(w + 1e-100)
    residuals, fitted, observed = [], [], []
    for i in range(matrix.shape[0]):
        for j in range(i + 1, matrix.shape[1]):
            if matrix[i, j] > 1e-9:
                obs = np.log(matrix[i, j])
                fit = log_w[i] - log_w[j]
                residuals.append(obs - fit)
                fitted.append(fit)
                observed.append(obs)
    residuals = np.asarray(residuals)
    return {
        "mean_abs": float(np.mean(np.abs(residuals))),
        "median_abs": float(np.median(np.abs(residuals))),
        "q75_abs": float(np.quantile(np.abs(residuals), 0.75)),
        "max_abs": float(np.max(np.abs(residuals))),
        "rmse": float(np.sqrt(np.mean(residuals ** 2))),
        "residuals": residuals,
        "fitted": np.asarray(fitted),
        "observed": np.asarray(observed),
    }


def local_inconsistency_triads(
    matrix: np.ndarray, labels: list[str], limit: int = 10
) -> list[dict]:
    rows = []
    for i in range(matrix.shape[0]):
        for j in range(i + 1, matrix.shape[1]):
            for k in range(j + 1, matrix.shape[1]):
                ratio = matrix[i, k] / (matrix[i, j] * matrix[j, k])
                inc = min(abs(1.0 - ratio), abs(1.0 - 1.0 / ratio))
                rows.append(
                    {
                        "Triad": f"{labels[i]} | {labels[j]} | {labels[k]}",
                        "Criterion i": labels[i],
                        "Criterion j": labels[j],
                        "Criterion k": labels[k],
                        "Koczkodaj index": f"{inc:.4f}",
                        "Triad ratio": f"{ratio:.4f}",
                    }
                )
    rows.sort(key=lambda r: float(r["Koczkodaj index"]), reverse=True)
    return rows[:limit]


def pair_residual_extremes(
    matrix: np.ndarray, labels: list[str], weights: np.ndarray, limit: int = 10
) -> list[dict]:
    log_w = np.log(weights + 1e-100)
    rows = []
    for i in range(matrix.shape[0]):
        for j in range(i + 1, matrix.shape[1]):
            observed = float(np.log(matrix[i, j]))
            fitted = float(log_w[i] - log_w[j])
            residual = observed - fitted
            rows.append(
                {
                    "Pair": f"{labels[i]} / {labels[j]}",
                    "Observed log ratio": f"{observed:.4f}",
                    "Fitted log ratio": f"{fitted:.4f}",
                    "Residual": f"{residual:.4f}",
                    "Abs residual": f"{abs(residual):.4f}",
                }
            )
    rows.sort(key=lambda r: float(r["Abs residual"]), reverse=True)
    return rows[:limit]


# ---------------------------------------------------------------------------
# Stage 4: Screened TOPSIS
# ---------------------------------------------------------------------------

def topsis(X: np.ndarray, weights: np.ndarray, directions: np.ndarray):
    """Vector-normalised TOPSIS with benefit/cost ideal points.

    Parameters
    ----------
    X:          (n_alternatives, n_criteria) raw decision matrix.
    weights:    (n_criteria,) non-negative weights summing to 1.
    directions: (n_criteria,) array of +1 (benefit) or -1 (cost).

    Returns
    -------
    scores: (n_alternatives,) closeness to ideal (higher = better).
    ranks:  (n_alternatives,) ranks starting from 1 (rank 1 = best).
    """
    norm = np.sqrt((X ** 2).sum(axis=0))
    R = np.divide(X, norm, out=np.zeros_like(X, dtype=float), where=norm != 0)
    V = R * weights
    positive = np.where(directions == 1, V.max(axis=0), V.min(axis=0))
    negative = np.where(directions == 1, V.min(axis=0), V.max(axis=0))
    d_pos = np.sqrt(((V - positive) ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - negative) ** 2).sum(axis=1))
    scores = d_neg / (d_pos + d_neg)
    return scores, ranks_from_scores(scores)


def topsis_minmax(Z: np.ndarray, weights: np.ndarray):
    """TOPSIS on an already min-max normalised matrix (all criteria treated as benefit)."""
    V = Z * weights
    positive = weights
    negative = np.zeros_like(weights)
    d_pos = np.sqrt(((V - positive) ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - negative) ** 2).sum(axis=1))
    scores = d_neg / (d_pos + d_neg)
    return scores, ranks_from_scores(scores)


def saw(Z: np.ndarray, weights: np.ndarray):
    """Simple Additive Weighting on a normalised matrix."""
    scores = Z @ weights
    return scores, ranks_from_scores(scores)


def benefit_cost_minmax(X: np.ndarray, directions: np.ndarray):
    """Min-max normalise each column, then flip cost columns so that
    higher values always mean more favourable."""
    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    denominator = maxs - mins
    Z = np.divide(X - mins, denominator, out=np.zeros_like(X, dtype=float), where=denominator != 0)
    return np.where(directions == 1, Z, 1.0 - Z)


# ---------------------------------------------------------------------------
# Stage 5: Robustness — benchmark weighting
# ---------------------------------------------------------------------------

def entropy_weights(Z: np.ndarray):
    """Shannon entropy weights on a normalised decision matrix."""
    column_sums = Z.sum(axis=0)
    P = np.divide(Z, column_sums, out=np.zeros_like(Z, dtype=float), where=column_sums != 0)
    entropy = -(P * np.log(P + 1e-12)).sum(axis=0) / math.log(Z.shape[0])
    diversity = 1.0 - entropy
    if np.isclose(diversity.sum(), 0.0):
        return np.ones(Z.shape[1]) / Z.shape[1]
    return diversity / diversity.sum()


def critic_weights(Z: np.ndarray):
    """CRITIC weights (Diakoulaki et al., 1995)."""
    std = Z.std(axis=0, ddof=1)
    corr = np.corrcoef(Z, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    information = std * (1.0 - corr).sum(axis=1)
    if np.isclose(information.sum(), 0.0):
        return np.ones(Z.shape[1]) / Z.shape[1]
    return information / information.sum()


def count_adjusted_subweights(main_weights, active_counts, active_group_index):
    """Sub-criterion weights proportional to the number of retained indicators
    in each group rather than equal within-group allocation."""
    group_weights, _ = normalize_group_weights_for_active(main_weights, active_counts)
    weights = np.array([group_weights[int(gidx)] for gidx in active_group_index], dtype=float)
    return weights / weights.sum()


# ---------------------------------------------------------------------------
# Stage 5: Robustness — structural stress tests
# ---------------------------------------------------------------------------

def capped_single_variable_subweights(
    base_sub_weights, active_counts, active_group_index, cap_multiplier: float
):
    """Redistribute weight from single-indicator groups to multi-indicator ones.

    Groups represented by a single retained sub-criterion receive at most
    ``cap_multiplier / n_active`` weight; any excess is redistributed
    proportionally to the remaining columns.
    """
    weights = np.asarray(base_sub_weights, dtype=float).copy()
    single_groups = np.where(np.asarray(active_counts) == 1)[0]
    single_mask = np.isin(active_group_index, single_groups)
    if not single_mask.any():
        return weights / weights.sum()

    cap = float(cap_multiplier) / len(weights)
    original_single_sum = weights[single_mask].sum()
    weights[single_mask] = np.minimum(weights[single_mask], cap)
    excess = original_single_sum - weights[single_mask].sum()
    recipient_mask = ~single_mask
    if excess > 0 and recipient_mask.any() and weights[recipient_mask].sum() > 0:
        weights[recipient_mask] += (
            excess * weights[recipient_mask] / weights[recipient_mask].sum()
        )
    return weights / weights.sum()


def correlation_cluster_composite(
    Z: np.ndarray,
    active_group_index: np.ndarray,
    group_weights: np.ndarray,
    threshold: float = 0.95,
):
    """Replace correlated sub-criteria within each group by their cluster means.

    Sub-criteria whose absolute pairwise correlation >= threshold are merged
    into a single representative column (the column mean) and given equal
    weight within the cluster.  This avoids giving extra influence to large
    blocks of near-identical variables.
    """
    columns, weights, cluster_counts, cluster_sizes = [], [], {}, {}

    for gidx in sorted(set(active_group_index.tolist())):
        cols = np.where(active_group_index == gidx)[0]
        if len(cols) == 1:
            components = [[0]]
        else:
            sub_corr = np.abs(np.corrcoef(Z[:, cols], rowvar=False))
            sub_corr = np.nan_to_num(sub_corr, nan=0.0)
            visited = np.zeros(len(cols), dtype=bool)
            components = []
            for start in range(len(cols)):
                if visited[start]:
                    continue
                stack, comp = [start], []
                visited[start] = True
                while stack:
                    node = stack.pop()
                    comp.append(node)
                    neighbours = np.where((sub_corr[node] >= threshold) & (~visited))[0]
                    for nb in neighbours:
                        visited[nb] = True
                        stack.append(int(nb))
                components.append(sorted(comp))

        cluster_counts[gidx] = len(components)
        cluster_sizes[gidx] = [len(c) for c in components]
        for comp in components:
            original_cols = cols[comp]
            columns.append(Z[:, original_cols].mean(axis=1))
            weights.append(group_weights[gidx] / len(components))

    matrix = np.column_stack(columns)
    weights = np.asarray(weights, dtype=float)
    return (
        matrix,
        weights / weights.sum(),
        np.ones(matrix.shape[1], dtype=int),
        cluster_counts,
        cluster_sizes,
    )


# ---------------------------------------------------------------------------
# PCA / dimensionality
# ---------------------------------------------------------------------------

def standardize_columns(X: np.ndarray) -> np.ndarray:
    centered = X - X.mean(axis=0)
    scale = X.std(axis=0, ddof=1)
    return np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 0)


def pca_scores(X: np.ndarray, n_components: int = 2):
    Z = standardize_columns(X)
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    scores = u[:, :n_components] * s[:n_components]
    eigenvalues = (s ** 2) / (Z.shape[0] - 1)
    explained = eigenvalues / eigenvalues.sum()
    return scores, explained, eigenvalues


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------

def add_panel_label(ax, label: str) -> None:
    ax.text(-0.08, 1.04, label, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top", ha="left")


def short_label(label: str) -> str:
    replacements = {
        "Transportation, Communication and Integration": "Transportation",
        "Accessibility to Urban Functions": "Accessibility",
        "Physical Characteristics": "Physical",
        "Environmental Characteristics": "Environmental",
        "Sustainable Living": "Sustainable",
        "Economic Characteristics": "Economic",
        "Socio-Demographic Characteristics": "Socio-demographic",
        "Protected Area Functions": "Protected",
        "Geological Infrastructure": "Geological",
        "Geomorphological Characteristics": "Geomorphology",
        "Waste Management and Recycling": "Waste",
        "Energy Management": "Energy",
        "Climatic Conditions": "Climatic",
        "Disaster Management": "Disaster",
    }
    return replacements.get(label, label)


def group_variable_descriptor(group_label: str) -> str:
    descriptors = {
        "Transportation, Communication and Integration": "transport or network indicator",
        "Disaster Management": "hazard indicator",
        "Accessibility to Urban Functions": "urban-function proximity indicator",
        "Physical Characteristics": "building or parcel attribute",
        "Environmental Characteristics": "environmental indicator",
        "Sustainable Living": "sustainability indicator",
        "Economic Characteristics": "economic indicator",
        "Socio-Demographic Characteristics": "socio-demographic indicator",
        "Protected Area Functions": "protected-area indicator",
        "Geological Infrastructure": "geological indicator",
        "Geomorphological Characteristics": "terrain indicator",
        "Waste Management and Recycling": "waste-management indicator",
        "Energy Management": "energy indicator",
        "Climatic Conditions": "climatic indicator",
    }
    return descriptors.get(group_label, "decision indicator")


def plot_method_framework(path: Path):
    """Write the five-stage workflow diagram (PNG + PDF)."""
    fig, ax = plt.subplots(figsize=(13.2, 5.6))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    stages = [
        ("1", "GIS data\nassembly",
         ["property units", "sub-criteria", "municipal, OSM and", "institutional layers"],
         "#1f4e5f"),
        ("2", "Variable\nscreening",
         ["remove constant criteria", "active sub-criteria", "redundancy and", "effective dimensionality"],
         "#2a6f97"),
        ("3", "Weight\ncalibration",
         ["group AHP eigenvector", "LLSM, LAD-LP, BWM", "ABC and MDE", "weight ensemble"],
         "#3a7d5d"),
        ("4", "Screened\nTOPSIS",
         ["benefit-cost ideals", "equal within-group", "allocation", "unit priority scores"],
         "#9a6a2f"),
        ("5", "Uncertainty and\nrobustness",
         ["judgment Monte Carlo", "benchmark and leave-", "one-group tests", "structural priority core"],
         "#7a4b6b"),
    ]

    n = len(stages)
    box_w = 0.166
    gap = (1.0 - n * box_w) / (n + 1)
    header_h = 0.20
    body_top = 0.66
    body_bottom = 0.20
    y_center = (body_top + body_bottom) / 2

    centers = []
    for i, (num, title, details, color) in enumerate(stages):
        x0 = gap + i * (box_w + gap)
        xc = x0 + box_w / 2
        centers.append(xc)
        ax.add_patch(FancyBboxPatch(
            (x0, body_bottom), box_w, body_top - body_bottom,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor="#f7f9fa", edgecolor=color, linewidth=1.4, zorder=2,
        ))
        ax.add_patch(FancyBboxPatch(
            (x0, body_top), box_w, header_h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=color, edgecolor=color, linewidth=1.4, zorder=3,
        ))
        ax.text(xc, body_top + header_h / 2 + 0.012, title,
                ha="center", va="center", fontsize=11.5, fontweight="bold",
                color="white", zorder=4, linespacing=1.05)
        ax.add_patch(plt.Circle(
            (x0 + 0.020, body_top + header_h - 0.028), 0.018,
            facecolor="white", edgecolor=color, linewidth=1.2, zorder=5,
        ))
        ax.text(x0 + 0.020, body_top + header_h - 0.028, num,
                ha="center", va="center", fontsize=8.5, fontweight="bold",
                color=color, zorder=6)
        for j, line in enumerate(details):
            ax.text(xc, body_top - 0.052 - j * 0.082, line,
                    ha="center", va="center", fontsize=8.6, color="#2b2b2b", zorder=4)

    for i in range(n - 1):
        x_start = centers[i] + box_w / 2
        x_end = centers[i + 1] - box_w / 2
        ax.annotate("", xy=(x_end, y_center), xytext=(x_start, y_center),
                    arrowprops=dict(arrowstyle="-|>", color="#5b6b70", lw=1.8,
                                   shrinkA=0, shrinkB=0), zorder=1)

    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=500, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # --- Data manifest ---
    raw_files = sorted([p for p in DATA.iterdir() if p.is_file()])
    manifest_rows = [
        {"file": p.name, "bytes": p.stat().st_size, "sha256": sha256(p),
         "role": "raw input"}
        for p in raw_files
    ]
    write_csv(PROCESSED / "raw_file_manifest.csv", manifest_rows,
              ["file", "bytes", "sha256", "role"])

    # --- Stage 1: Load decision matrix ---
    mat_data = sio.loadmat(DATA / "decision_matrix.mat", squeeze_me=False)
    X_active, directions, active_group_index, active_sub_index, group_rows = (
        build_active_matrix(mat_data)
    )
    active_counts = np.array([row["Active sub-criteria"] for row in group_rows], dtype=int)

    group_starts = []
    cursor = 1
    for key, _ in GROUPS:
        group_starts.append(cursor)
        cursor += int(np.asarray(mat_data[key]).shape[1])

    active_subcriterion_labels = [
        f"{short_label(GROUPS[int(gidx)][1])} {int(global_idx) - group_starts[int(gidx)] + 1}"
        f": {group_variable_descriptor(GROUPS[int(gidx)][1])}"
        for gidx, global_idx in zip(active_group_index, active_sub_index)
    ]

    # --- Stage 3: Load AHP weights and calibration ensemble ---
    ahp_npz = np.load(DATA / "ahp_weights.npz", allow_pickle=True)
    matrix = np.asarray(ahp_npz["matrix"], dtype=float)
    npz_criteria = [NPZ_TO_MANUSCRIPT[str(x)] for x in ahp_npz["criteria"]]
    manuscript_order = [label for _, label in GROUPS]
    npz_to_order = [npz_criteria.index(label) for label in manuscript_order]

    w_ahp_matrix_order = ahp_npz["w_cl"]
    w_llsm_matrix_order = llsm_weights(matrix)
    w_lad_matrix_order = lad_lp_weights(matrix)
    abc_all_matrix_order = ahp_npz["abc_all_weights"]
    mde_all_matrix_order = ahp_npz["mde_all_weights"]
    w_abc_best_matrix_order = abc_all_matrix_order[
        np.argmin(ahp_npz["run_data"]["ABC_Fitness"])
    ]
    w_mde_best_matrix_order = mde_all_matrix_order[
        np.argmin(ahp_npz["run_data"]["MDE_Fitness"])
    ]

    w_ahp = w_ahp_matrix_order[npz_to_order]
    w_llsm = w_llsm_matrix_order[npz_to_order]
    w_lad = w_lad_matrix_order[npz_to_order]
    abc_all = abc_all_matrix_order[:, npz_to_order]
    mde_all = mde_all_matrix_order[:, npz_to_order]
    w_abc_mean = abc_all.mean(axis=0)
    w_mde_mean = mde_all.mean(axis=0)
    w_abc_best = abc_all[np.argmin(ahp_npz["run_data"]["ABC_Fitness"])]
    w_mde_best = mde_all[np.argmin(ahp_npz["run_data"]["MDE_Fitness"])]

    # --- Normalise weights for active sub-criteria ---
    active_group_weights: dict = {}
    active_sub_weights: dict = {}
    for name, weights in [
        ("AHP", w_ahp),
        ("LLSM", w_llsm),
        ("LAD-LP", w_lad),
        ("ABC", w_abc_mean),
        ("MDE", w_mde_mean),
        ("Equal main", np.ones(len(GROUPS)) / len(GROUPS)),
    ]:
        active_group_weights[name], active_sub_weights[name] = (
            normalize_group_weights_for_active(weights, active_counts)
        )
    active_sub_weights["Count-adjusted AHP"] = count_adjusted_subweights(
        w_ahp, active_counts, active_group_index
    )
    active_sub_weights["Equal subcriteria"] = (
        np.ones(X_active.shape[1]) / X_active.shape[1]
    )

    Z = benefit_cost_minmax(X_active, directions)
    active_sub_weights["Entropy"] = entropy_weights(Z)
    active_sub_weights["CRITIC"] = critic_weights(Z)

    active_labels = [
        label for (_, label), count in zip(GROUPS, active_counts) if count > 0
    ]
    active_short_labels = [short_label(label) for label in active_labels]

    group_profile = np.full((X_active.shape[0], len(GROUPS)), np.nan)
    for gidx in range(len(GROUPS)):
        mask = active_group_index == gidx
        if mask.any():
            group_profile[:, gidx] = Z[:, mask].mean(axis=1)

    # --- Stage 2 outputs: redundancy diagnostics ---
    corr = np.corrcoef(Z, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    upper_mask = np.triu(np.ones(corr.shape, dtype=bool), 1)
    abs_corr_upper = np.abs(corr[upper_mask])
    pca_unit_scores, explained_variance, eigenvalues = pca_scores(Z, n_components=2)
    cumulative_explained = np.cumsum(explained_variance)
    effective_dimension = (eigenvalues.sum() ** 2) / np.sum(eigenvalues ** 2)

    redundancy_rows = [
        {"Metric": "Alternatives", "Value": X_active.shape[0]},
        {"Metric": "Retained sub-criteria", "Value": X_active.shape[1]},
        {"Metric": "Maximum possible PCA rank",
         "Value": min(X_active.shape[0] - 1, X_active.shape[1])},
        {"Metric": "Mean absolute pairwise correlation",
         "Value": f"{abs_corr_upper.mean():.4f}"},
        {"Metric": "Median absolute pairwise correlation",
         "Value": f"{np.median(abs_corr_upper):.4f}"},
        {"Metric": "Pairs with |r| > 0.90",
         "Value": int((abs_corr_upper > 0.90).sum())},
        {"Metric": "Pairs with |r| > 0.95",
         "Value": int((abs_corr_upper > 0.95).sum())},
        {"Metric": "Components for 80% variance",
         "Value": int(np.searchsorted(cumulative_explained, 0.80) + 1)},
        {"Metric": "Components for 90% variance",
         "Value": int(np.searchsorted(cumulative_explained, 0.90) + 1)},
        {"Metric": "Effective dimensionality",
         "Value": f"{effective_dimension:.2f}"},
    ]
    write_csv(PROCESSED / "redundancy_summary.csv", redundancy_rows,
              ["Metric", "Value"])
    write_latex_table(
        TABLES / "table_redundancy_summary.tex", redundancy_rows,
        [("Metric", "Diagnostic"), ("Value", "Value")],
        "Redundancy and dimensionality diagnostics for the screened decision matrix.",
        "tab:redundancy", align="lr",
    )

    # --- Stage 2 outputs: variable screening table ---
    for row, ahp_weight in zip(group_rows, active_group_weights["AHP"]):
        row["Retained AHP weight"] = f"{ahp_weight:.4f}"
    write_csv(
        PROCESSED / "active_criterion_screening.csv", group_rows,
        ["Criterion", "Original sub-criteria", "Constant sub-criteria",
         "Active sub-criteria", "Status", "Retained AHP weight"],
    )
    write_latex_table(
        TABLES / "table_active_criteria.tex", group_rows,
        [
            ("Criterion", "Main criterion"),
            ("Original sub-criteria", "Total"),
            ("Constant sub-criteria", "Constant"),
            ("Active sub-criteria", "Retained"),
            ("Retained AHP weight", "Renormalized AHP weight"),
        ],
        "Variable screening applied to the GIS-derived decision matrix.",
        "tab:active_criteria", align="lrrrr",
    )

    # --- Stage 4: TOPSIS rankings ---
    scores: dict = {}
    ranks: dict = {}
    for method, weights in active_sub_weights.items():
        scores[method], ranks[method] = topsis(X_active, weights, directions)

    score_rows = []
    for i in range(X_active.shape[0]):
        row = {"Unit": i + 1}
        for method in active_sub_weights:
            row[f"{method} score"] = f"{scores[method][i]:.8f}"
            row[f"{method} rank"] = int(ranks[method][i])
        score_rows.append(row)
    score_fields = ["Unit"]
    for method in active_sub_weights:
        score_fields.extend([f"{method} score", f"{method} rank"])
    write_csv(PROCESSED / "active_topsis_scores.csv", score_rows, score_fields)

    base_ranks = ranks["AHP"]

    # --- Stage 5: Benchmark comparison table ---
    benchmark_rows = []
    for method in active_sub_weights:
        top10 = (np.argsort(ranks[method])[:10] + 1).tolist()
        if method == "AHP":
            spearman = kendall = mean_shift = max_shift = top10_overlap = ""
        else:
            spearman = f"{spearmanr(base_ranks, ranks[method]).statistic:.4f}"
            kendall = f"{kendalltau(base_ranks, ranks[method]).statistic:.4f}"
            shifts = np.abs(base_ranks - ranks[method])
            mean_shift = f"{shifts.mean():.2f}"
            max_shift = int(shifts.max())
            top10_overlap = len(
                set(np.argsort(base_ranks)[:10]).intersection(
                    set(np.argsort(ranks[method])[:10])
                )
            )
        benchmark_rows.append(
            {
                "Method": method,
                "Score min": f"{scores[method].min():.4f}",
                "Score max": f"{scores[method].max():.4f}",
                "Top-10 units": ", ".join(map(str, top10)),
                "Spearman vs AHP": spearman,
                "Kendall vs AHP": kendall,
                "Mean rank shift": mean_shift,
                "Max rank shift": max_shift,
                "Top-10 overlap": top10_overlap,
            }
        )
    write_csv(
        PROCESSED / "topsis_benchmark_summary.csv", benchmark_rows,
        ["Method", "Score min", "Score max", "Top-10 units",
         "Spearman vs AHP", "Kendall vs AHP",
         "Mean rank shift", "Max rank shift", "Top-10 overlap"],
    )
    write_latex_table(
        TABLES / "table_topsis_benchmarks.tex", benchmark_rows,
        [
            ("Method", "Weighting scheme"),
            ("Spearman vs AHP", "$\\rho$"),
            ("Kendall vs AHP", "$\\tau$"),
            ("Mean rank shift", "Mean shift"),
            ("Max rank shift", "Max shift"),
            ("Top-10 overlap", "Top-10 overlap"),
        ],
        "Rank agreement between screened AHP-TOPSIS and alternative weighting schemes.",
        "tab:topsis_benchmarks", align="lrrrrr",
    )

    # --- Stage 5: Reduced-model robustness ---
    active_gidx = np.where(active_counts > 0)[0]
    group_matrix = group_profile[:, active_gidx]
    group_directions = np.ones(group_matrix.shape[1], dtype=int)

    cluster_matrix, cluster_weights, cluster_directions, cluster_counts, cluster_sizes = (
        correlation_cluster_composite(Z, active_group_index,
                                      active_group_weights["AHP"], threshold=0.95)
    )

    single_variable_groups = np.where(active_counts == 1)[0]
    keep_single = ~np.isin(active_group_index, single_variable_groups)
    keep_counts = active_counts.copy()
    keep_counts[single_variable_groups] = 0
    _, no_single_weights = normalize_group_weights_for_active(w_ahp, keep_counts)

    reduced_specs = [
        ("Group-composite AHP", group_matrix,
         active_group_weights["AHP"][active_gidx] / active_group_weights["AHP"][active_gidx].sum(),
         group_directions),
        ("Group-composite equal", group_matrix,
         np.ones(len(active_gidx)) / len(active_gidx), group_directions),
        ("Correlation-clustered AHP", cluster_matrix, cluster_weights, cluster_directions),
        ("No single-variable groups", X_active[:, keep_single],
         no_single_weights, directions[keep_single]),
    ]

    reduced_rows = []
    for label, matrix_r, weights_r, directions_r in reduced_specs:
        _, reduced_ranks = topsis(matrix_r, weights_r, directions_r)
        shifts = np.abs(base_ranks - reduced_ranks)
        top10 = (np.argsort(reduced_ranks)[:10] + 1).tolist()
        reduced_rows.append(
            {
                "Reduced model": label,
                "Variables used": matrix_r.shape[1],
                "Spearman vs screened AHP":
                    f"{spearmanr(base_ranks, reduced_ranks).statistic:.4f}",
                "Mean rank shift": f"{shifts.mean():.2f}",
                "Max rank shift": int(shifts.max()),
                "Top-5 overlap": len(
                    set(np.argsort(base_ranks)[:5]).intersection(
                        set(np.argsort(reduced_ranks)[:5])
                    )
                ),
                "Top-10 overlap": len(
                    set(np.argsort(base_ranks)[:10]).intersection(
                        set(np.argsort(reduced_ranks)[:10])
                    )
                ),
                "Top-10 units": ", ".join(map(str, top10)),
            }
        )
    write_csv(
        PROCESSED / "reduced_model_robustness.csv", reduced_rows,
        ["Reduced model", "Variables used", "Spearman vs screened AHP",
         "Mean rank shift", "Max rank shift",
         "Top-5 overlap", "Top-10 overlap", "Top-10 units"],
    )
    write_latex_table(
        TABLES / "table_reduced_model_robustness.tex", reduced_rows,
        [
            ("Reduced model", "Robustness check"),
            ("Variables used", "Variables"),
            ("Spearman vs screened AHP", "$\\rho$"),
            ("Mean rank shift", "Mean shift"),
            ("Max rank shift", "Max shift"),
            ("Top-5 overlap", "Top-5"),
            ("Top-10 overlap", "Top-10"),
        ],
        "Reduced-matrix robustness checks against the screened AHP-TOPSIS ranking.",
        "tab:reduced_robustness", align="lrrrrrr",
    )

    # --- Stage 5: Single-variable cap sensitivity ---
    cap_rows = []
    for cap_multiplier in [10, 5, 2]:
        cap_weights = capped_single_variable_subweights(
            active_sub_weights["AHP"], active_counts, active_group_index, cap_multiplier
        )
        _, cap_ranks = topsis(X_active, cap_weights, directions)
        shifts = np.abs(base_ranks - cap_ranks)
        top10 = (np.argsort(cap_ranks)[:10] + 1).tolist()
        cap_rows.append(
            {
                "Scenario": f"{cap_multiplier}x equal-subcriterion cap",
                "Spearman vs screened AHP":
                    f"{spearmanr(base_ranks, cap_ranks).statistic:.4f}",
                "Mean rank shift": f"{shifts.mean():.2f}",
                "Max rank shift": int(shifts.max()),
                "Top-5 overlap": len(
                    set(np.argsort(base_ranks)[:5]).intersection(
                        set(np.argsort(cap_ranks)[:5])
                    )
                ),
                "Top-10 overlap": len(
                    set(np.argsort(base_ranks)[:10]).intersection(
                        set(np.argsort(cap_ranks)[:10])
                    )
                ),
                "Top-10 units": ", ".join(map(str, top10)),
            }
        )
    write_csv(
        PROCESSED / "single_variable_cap_sensitivity.csv", cap_rows,
        ["Scenario", "Spearman vs screened AHP",
         "Mean rank shift", "Max rank shift",
         "Top-5 overlap", "Top-10 overlap", "Top-10 units"],
    )

    # --- Workflow figure ---
    plot_method_framework(FIGURES / "workflow_diagram")

    print(f"Core analysis complete.")
    print(f"  Alternatives : {X_active.shape[0]}")
    print(f"  Active sub-criteria: {X_active.shape[1]}")
    print(f"  Effective dimensionality: {effective_dimension:.2f}")


if __name__ == "__main__":
    main()
