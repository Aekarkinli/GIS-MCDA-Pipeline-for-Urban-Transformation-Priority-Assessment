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


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
SUPP = ROOT / "supplementary"
LOGS = ROOT / "logs"

LOCAL_DEPS = ROOT / ".deps"
if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))

for directory in [PROCESSED, TABLES, FIGURES, SUPP, LOGS]:
    directory.mkdir(parents=True, exist_ok=True)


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

RI = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
    11: 1.51,
    12: 1.48,
    13: 1.56,
    14: 1.57,
    15: 1.59,
}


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
    return "".join(part if part.startswith("$") and part.endswith("$") else escape_plain(part) for part in pieces)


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


def build_active_matrix(mat_data: dict):
    criterion_direction = mat_data["kriter_yonu"].ravel().astype(int)
    active_blocks = []
    active_dirs = []
    active_group_index = []
    active_sub_index = []
    group_rows = []
    cursor = 0

    for gidx, (key, label) in enumerate(GROUPS):
        block = np.asarray(mat_data[key], dtype=float)
        n_cols = block.shape[1]
        directions = criterion_direction[cursor : cursor + n_cols]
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


def normalize_group_weights_for_active(main_weights, active_counts):
    weights = np.asarray(main_weights, dtype=float).copy()
    active_counts = np.asarray(active_counts, dtype=int)
    weights[active_counts == 0] = 0.0
    weights /= weights.sum()
    sub_weights = []
    for weight, count in zip(weights, active_counts):
        if count:
            sub_weights.extend([weight / count] * count)
    return weights, np.asarray(sub_weights, dtype=float)


def topsis(X: np.ndarray, weights: np.ndarray, directions: np.ndarray):
    norm = np.sqrt((X**2).sum(axis=0))
    R = np.divide(X, norm, out=np.zeros_like(X, dtype=float), where=norm != 0)
    V = R * weights
    positive = np.where(directions == 1, V.max(axis=0), V.min(axis=0))
    negative = np.where(directions == 1, V.min(axis=0), V.max(axis=0))
    d_pos = np.sqrt(((V - positive) ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - negative) ** 2).sum(axis=1))
    scores = d_neg / (d_pos + d_neg)
    ranks = ranks_from_scores(scores)
    return scores, ranks


def topsis_minmax(Z: np.ndarray, weights: np.ndarray):
    V = Z * weights
    positive = weights
    negative = np.zeros_like(weights)
    d_pos = np.sqrt(((V - positive) ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - negative) ** 2).sum(axis=1))
    scores = d_neg / (d_pos + d_neg)
    ranks = ranks_from_scores(scores)
    return scores, ranks


def saw(Z: np.ndarray, weights: np.ndarray):
    scores = Z @ weights
    ranks = ranks_from_scores(scores)
    return scores, ranks


def benefit_cost_minmax(X: np.ndarray, directions: np.ndarray):
    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    denominator = maxs - mins
    Z = np.divide(X - mins, denominator, out=np.zeros_like(X, dtype=float), where=denominator != 0)
    return np.where(directions == 1, Z, 1.0 - Z)


def count_adjusted_subweights(main_weights, active_counts, active_group_index):
    group_weights, _ = normalize_group_weights_for_active(main_weights, active_counts)
    weights = np.array([group_weights[int(gidx)] for gidx in active_group_index], dtype=float)
    return weights / weights.sum()


def capped_single_variable_subweights(base_sub_weights, active_counts, active_group_index, cap_multiplier: float):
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
        weights[recipient_mask] += excess * weights[recipient_mask] / weights[recipient_mask].sum()
    return weights / weights.sum()


def correlation_cluster_composite(
    Z: np.ndarray,
    active_group_index: np.ndarray,
    group_weights: np.ndarray,
    threshold: float = 0.95,
):
    columns = []
    weights = []
    cluster_counts = {}
    cluster_sizes = {}

    for gidx in sorted(set(active_group_index.tolist())):
        cols = np.where(active_group_index == gidx)[0]
        components = []
        if len(cols) == 1:
            components = [[0]]
        else:
            sub_corr = np.abs(np.corrcoef(Z[:, cols], rowvar=False))
            sub_corr = np.nan_to_num(sub_corr, nan=0.0)
            visited = np.zeros(len(cols), dtype=bool)
            for start in range(len(cols)):
                if visited[start]:
                    continue
                stack = [start]
                visited[start] = True
                comp = []
                while stack:
                    node = stack.pop()
                    comp.append(node)
                    neighbours = np.where((sub_corr[node] >= threshold) & (~visited))[0]
                    for neighbour in neighbours:
                        visited[neighbour] = True
                        stack.append(int(neighbour))
                components.append(sorted(comp))

        cluster_counts[gidx] = len(components)
        cluster_sizes[gidx] = [len(comp) for comp in components]
        for comp in components:
            original_cols = cols[comp]
            columns.append(Z[:, original_cols].mean(axis=1))
            weights.append(group_weights[gidx] / len(components))

    matrix = np.column_stack(columns)
    weights = np.asarray(weights, dtype=float)
    return matrix, weights / weights.sum(), np.ones(matrix.shape[1], dtype=int), cluster_counts, cluster_sizes


def entropy_weights(Z: np.ndarray):
    column_sums = Z.sum(axis=0)
    P = np.divide(Z, column_sums, out=np.zeros_like(Z, dtype=float), where=column_sums != 0)
    entropy = -(P * np.log(P + 1e-12)).sum(axis=0) / math.log(Z.shape[0])
    diversity = 1.0 - entropy
    if np.isclose(diversity.sum(), 0.0):
        return np.ones(Z.shape[1]) / Z.shape[1]
    return diversity / diversity.sum()


def critic_weights(Z: np.ndarray):
    std = Z.std(axis=0, ddof=1)
    corr = np.corrcoef(Z, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    information = std * (1.0 - corr).sum(axis=1)
    if np.isclose(information.sum(), 0.0):
        return np.ones(Z.shape[1]) / Z.shape[1]
    return information / information.sum()


def llsm_weights(matrix: np.ndarray) -> np.ndarray:
    log_rows = np.log(matrix + 1e-100).mean(axis=1)
    weights = np.exp(log_rows - log_rows.max())
    return weights / weights.sum()


def lad_lp_weights(matrix: np.ndarray) -> np.ndarray:
    pairs = []
    obs = []
    n = matrix.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((i, j))
            obs.append(float(np.log(matrix[i, j])))
    m = len(pairs)
    c = np.r_[np.zeros(n), np.ones(m)]
    a_ub = []
    b_ub = []
    for k, ((i, j), value) in enumerate(zip(pairs, obs)):
        row = np.zeros(n + m)
        row[i] = 1.0
        row[j] = -1.0
        row[n + k] = -1.0
        a_ub.append(row)
        b_ub.append(value)

        row = np.zeros(n + m)
        row[i] = -1.0
        row[j] = 1.0
        row[n + k] = -1.0
        a_ub.append(row)
        b_ub.append(-value)
    a_eq = np.zeros((1, n + m))
    a_eq[0, :n] = 1.0
    bounds = [(None, None)] * n + [(0.0, None)] * m
    result = linprog(
        c,
        A_ub=np.asarray(a_ub),
        b_ub=np.asarray(b_ub),
        A_eq=a_eq,
        b_eq=np.array([0.0]),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        return llsm_weights(matrix)
    y = result.x[:n]
    weights = np.exp(y - y.max())
    return weights / weights.sum()


def objective_l1(matrix: np.ndarray, weights: np.ndarray) -> float:
    w = np.abs(np.asarray(weights, dtype=float))
    w = w / w.sum()
    log_w = np.log(w + 1e-100)
    residuals = []
    for i in range(matrix.shape[0]):
        for j in range(i + 1, matrix.shape[1]):
            if matrix[i, j] > 1e-9:
                residuals.append(abs(np.log(matrix[i, j]) - (log_w[i] - log_w[j])))
    return float(np.mean(residuals))


def objective_l2(matrix: np.ndarray, weights: np.ndarray) -> float:
    w = np.abs(np.asarray(weights, dtype=float))
    w = w / w.sum()
    log_w = np.log(w + 1e-100)
    residuals = []
    for i in range(matrix.shape[0]):
        for j in range(i + 1, matrix.shape[1]):
            if matrix[i, j] > 1e-9:
                residuals.append((np.log(matrix[i, j]) - (log_w[i] - log_w[j])) ** 2)
    return float(np.mean(residuals))


def residual_stats(matrix: np.ndarray, weights: np.ndarray):
    w = np.asarray(weights, dtype=float)
    log_w = np.log(w + 1e-100)
    residuals = []
    fitted = []
    observed = []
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
        "rmse": float(np.sqrt(np.mean(residuals**2))),
        "residuals": residuals,
        "fitted": np.asarray(fitted),
        "observed": np.asarray(observed),
    }


def local_inconsistency_triads(matrix: np.ndarray, labels: list[str], limit: int = 10) -> list[dict]:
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
    rows.sort(key=lambda row: float(row["Koczkodaj index"]), reverse=True)
    return rows[:limit]


def pair_residual_extremes(matrix: np.ndarray, labels: list[str], weights: np.ndarray, limit: int = 10) -> list[dict]:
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
    rows.sort(key=lambda row: float(row["Abs residual"]), reverse=True)
    return rows[:limit]


def consistency_metrics(matrix: np.ndarray, weights: np.ndarray):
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
    squared = []
    for i in range(n):
        for j in range(i + 1, n):
            squared.append((np.log(matrix[i, j]) - (log_w[i] - log_w[j])) ** 2)
    gci = float(2.0 * sum(squared) / ((n - 1) * (n - 2)))
    return lambda_max, ci, cr, koczkodaj, worst, gci


def plot_method_framework(path: Path):
    fig, ax = plt.subplots(figsize=(13.2, 5.6))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    stages = [
        ("1", "GIS data\nassembly", ["54 property units", "311 indicators", "municipal, OSM and", "institutional layers"], "#1f4e5f"),
        ("2", "Variable\nscreening", ["remove constant criteria", "284 active sub-criteria", "redundancy and", "effective dimensionality"], "#2a6f97"),
        ("3", "Weight\ncalibration", ["group AHP eigenvector", "LLSM, LAD-LP, BWM", "ABC and MDE", "weight ensemble"], "#3a7d5d"),
        ("4", "Screened\nTOPSIS", ["benefit-cost ideals", "equal within-group", "allocation", "unit priority scores"], "#9a6a2f"),
        ("5", "Uncertainty and\nrobustness", ["judgment Monte Carlo", "benchmark and leave-", "one-group tests", "structural priority core"], "#7a4b6b"),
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
        # body box
        ax.add_patch(
            FancyBboxPatch(
                (x0, body_bottom),
                box_w,
                body_top - body_bottom,
                boxstyle="round,pad=0.004,rounding_size=0.012",
                facecolor="#f7f9fa",
                edgecolor=color,
                linewidth=1.4,
                zorder=2,
            )
        )
        # coloured header band
        ax.add_patch(
            FancyBboxPatch(
                (x0, body_top),
                box_w,
                header_h,
                boxstyle="round,pad=0.004,rounding_size=0.012",
                facecolor=color,
                edgecolor=color,
                linewidth=1.4,
                zorder=3,
            )
        )
        ax.text(xc, body_top + header_h / 2 + 0.012, title, ha="center", va="center",
                fontsize=11.5, fontweight="bold", color="white", zorder=4, linespacing=1.05)
        # stage number badge
        ax.add_patch(plt.Circle((x0 + 0.020, body_top + header_h - 0.028), 0.018,
                                 facecolor="white", edgecolor=color, linewidth=1.2, zorder=5))
        ax.text(x0 + 0.020, body_top + header_h - 0.028, num, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color=color, zorder=6)
        # detail lines
        for j, line in enumerate(details):
            ax.text(xc, body_top - 0.052 - j * 0.082, line, ha="center", va="center",
                    fontsize=8.6, color="#2b2b2b", zorder=4)

    # connecting arrows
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


def standardize_columns(X: np.ndarray) -> np.ndarray:
    centered = X - X.mean(axis=0)
    scale = X.std(axis=0, ddof=1)
    return np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 0)


def pca_scores(X: np.ndarray, n_components: int = 2):
    Z = standardize_columns(X)
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    scores = u[:, :n_components] * s[:n_components]
    eigenvalues = (s**2) / (Z.shape[0] - 1)
    explained = eigenvalues / eigenvalues.sum()
    return scores, explained, eigenvalues


def add_panel_label(ax, label: str) -> None:
    ax.text(
        -0.08,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
    )


def load_subcriterion_labels(total_count: int = 311) -> list[str]:
    labels = [f"Criterion {i}" for i in range(1, total_count + 1)]
    candidates = list(RAW.glob("RW1_*.xlsx"))
    if not candidates:
        return labels
    try:
        from openpyxl import load_workbook
    except Exception:
        return labels
    try:
        workbook = load_workbook(candidates[0], read_only=True, data_only=True)
        sheet = workbook.worksheets[0]
    except Exception:
        return labels

    current_topic = ""
    for col in range(1, min(total_count, sheet.max_column) + 1):
        topic = sheet.cell(5, col).value
        code = sheet.cell(7, col).value
        if topic not in (None, ""):
            current_topic = str(topic).strip()
        local = str(code).strip() if code not in (None, "") else f"S{col}"
        if current_topic:
            labels[col - 1] = f"{current_topic} {local}".strip()
        else:
            labels[col - 1] = local
    return labels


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


def main() -> None:
    raw_files = sorted([p for p in RAW.iterdir() if p.is_file()])
    manifest_rows = [
        {
            "file": p.name,
            "bytes": p.stat().st_size,
            "sha256": sha256(p),
            "role": "raw input or reference copy",
        }
        for p in raw_files
    ]
    write_csv(PROCESSED / "raw_file_manifest.csv", manifest_rows, ["file", "bytes", "sha256", "role"])

    mat_data = sio.loadmat(RAW / "Donusum_Oncesi_Veri.mat", squeeze_me=False)
    X_active, directions, active_group_index, active_sub_index, group_rows = build_active_matrix(mat_data)
    active_counts = np.array([row["Active sub-criteria"] for row in group_rows], dtype=int)
    group_starts = []
    cursor = 1
    for key, _ in GROUPS:
        group_starts.append(cursor)
        cursor += int(np.asarray(mat_data[key]).shape[1])
    active_subcriterion_labels = [
        f"{short_label(GROUPS[int(gidx)][1])} {int(global_idx) - group_starts[int(gidx)] + 1}: {group_variable_descriptor(GROUPS[int(gidx)][1])}"
        for gidx, global_idx in zip(active_group_index, active_sub_index)
    ]

    ahp_npz = np.load(RAW / "ahp_PID1_Robust_raw_arrays.npz", allow_pickle=True)
    matrix = np.asarray(ahp_npz["matrix"], dtype=float)
    npz_criteria = [NPZ_TO_MANUSCRIPT[str(x)] for x in ahp_npz["criteria"]]
    manuscript_order = [label for _, label in GROUPS]
    npz_to_order = [npz_criteria.index(label) for label in manuscript_order]

    w_ahp_matrix_order = ahp_npz["w_cl"]
    w_llsm_matrix_order = llsm_weights(matrix)
    w_lad_matrix_order = lad_lp_weights(matrix)
    abc_all_matrix_order = ahp_npz["abc_all_weights"]
    mde_all_matrix_order = ahp_npz["mde_all_weights"]
    w_abc_best_matrix_order = abc_all_matrix_order[np.argmin(ahp_npz["run_data"]["ABC_Fitness"])]
    w_mde_best_matrix_order = mde_all_matrix_order[np.argmin(ahp_npz["run_data"]["MDE_Fitness"])]

    w_ahp = w_ahp_matrix_order[npz_to_order]
    w_llsm = w_llsm_matrix_order[npz_to_order]
    w_lad = w_lad_matrix_order[npz_to_order]
    abc_all = abc_all_matrix_order[:, npz_to_order]
    mde_all = mde_all_matrix_order[:, npz_to_order]
    w_abc_mean = abc_all.mean(axis=0)
    w_mde_mean = mde_all.mean(axis=0)
    w_abc_best = abc_all[np.argmin(ahp_npz["run_data"]["ABC_Fitness"])]
    w_mde_best = mde_all[np.argmin(ahp_npz["run_data"]["MDE_Fitness"])]

    active_group_weights = {}
    active_sub_weights = {}
    for name, weights in [
        ("AHP", w_ahp),
        ("LLSM", w_llsm),
        ("LAD-LP", w_lad),
        ("ABC", w_abc_mean),
        ("MDE", w_mde_mean),
        ("Equal main", np.ones(len(GROUPS)) / len(GROUPS)),
    ]:
        active_group_weights[name], active_sub_weights[name] = normalize_group_weights_for_active(weights, active_counts)
    active_sub_weights["Count-adjusted AHP"] = count_adjusted_subweights(w_ahp, active_counts, active_group_index)
    active_sub_weights["Equal subcriteria"] = np.ones(X_active.shape[1]) / X_active.shape[1]

    Z = benefit_cost_minmax(X_active, directions)
    active_sub_weights["Entropy"] = entropy_weights(Z)
    active_sub_weights["CRITIC"] = critic_weights(Z)
    active_labels = [label for (_, label), count in zip(GROUPS, active_counts) if count > 0]
    active_short_labels = [short_label(label) for label in active_labels]
    group_profile = np.full((X_active.shape[0], len(GROUPS)), np.nan)
    for gidx, (_, label) in enumerate(GROUPS):
        mask = active_group_index == gidx
        if mask.any():
            group_profile[:, gidx] = Z[:, mask].mean(axis=1)

    corr = np.corrcoef(Z, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    upper_mask = np.triu(np.ones(corr.shape, dtype=bool), 1)
    abs_corr_upper = np.abs(corr[upper_mask])
    pca_unit_scores, explained_variance, eigenvalues = pca_scores(Z, n_components=2)
    cumulative_explained = np.cumsum(explained_variance)
    effective_dimension = (eigenvalues.sum() ** 2) / np.sum(eigenvalues**2)
    redundancy_rows = [
        {"Metric": "Alternatives", "Value": X_active.shape[0]},
        {"Metric": "Retained sub-criteria", "Value": X_active.shape[1]},
        {"Metric": "Maximum possible PCA rank", "Value": min(X_active.shape[0] - 1, X_active.shape[1])},
        {"Metric": "Mean absolute pairwise correlation", "Value": f"{abs_corr_upper.mean():.4f}"},
        {"Metric": "Median absolute pairwise correlation", "Value": f"{np.median(abs_corr_upper):.4f}"},
        {"Metric": "Pairs with |r| > 0.90", "Value": int((abs_corr_upper > 0.90).sum())},
        {"Metric": "Pairs with |r| > 0.95", "Value": int((abs_corr_upper > 0.95).sum())},
        {"Metric": "Components for 80% variance", "Value": int(np.searchsorted(cumulative_explained, 0.80) + 1)},
        {"Metric": "Components for 90% variance", "Value": int(np.searchsorted(cumulative_explained, 0.90) + 1)},
        {"Metric": "Effective dimensionality", "Value": f"{effective_dimension:.2f}"},
    ]
    write_csv(PROCESSED / "redundancy_summary.csv", redundancy_rows, ["Metric", "Value"])
    write_latex_table(
        TABLES / "table_redundancy_summary.tex",
        redundancy_rows,
        [("Metric", "Diagnostic"), ("Value", "Value")],
        "Redundancy and dimensionality diagnostics for the screened decision matrix.",
        "tab:redundancy",
        align="lr",
    )

    pair_indices = np.argwhere(upper_mask)
    top_corr_order = np.argsort(-abs_corr_upper)[:12]
    high_corr_rows = []
    for order_id in top_corr_order:
        a, b = pair_indices[order_id]
        ga = int(active_group_index[a])
        gb = int(active_group_index[b])
        high_corr_rows.append(
            {
                "Criterion A": active_subcriterion_labels[a],
                "Group A": short_label(GROUPS[ga][1]),
                "Criterion B": active_subcriterion_labels[b],
                "Group B": short_label(GROUPS[gb][1]),
                "|r|": f"{abs(corr[a, b]):.4f}",
                "Interpretation": "Within-group redundancy" if ga == gb else "Cross-group association",
            }
        )
    write_csv(
        PROCESSED / "highest_correlated_active_subcriteria.csv",
        high_corr_rows,
        ["Criterion A", "Group A", "Criterion B", "Group B", "|r|", "Interpretation"],
    )
    write_latex_table(
        TABLES / "table_high_correlations.tex",
        high_corr_rows[:6],
        [
            ("Criterion A", "Criterion A"),
            ("Criterion B", "Criterion B"),
            ("|r|", "$|r|$"),
            ("Interpretation", "Interpretation"),
        ],
        "Highest absolute correlations among retained sub-criteria; descriptive labels replace internal criterion codes in the main text.",
        "tab:high_correlations",
        align="llrl",
    )

    group_signature_rows = []
    group_signature_methods = list(active_sub_weights.keys())
    group_signature_matrix = []
    for method in group_signature_methods:
        row = {"Method": method}
        values = []
        for gidx, (_, label) in enumerate(GROUPS):
            if active_counts[gidx] == 0:
                continue
            share = float(active_sub_weights[method][active_group_index == gidx].sum())
            row[short_label(label)] = f"{share:.4f}"
            values.append(share)
        group_signature_rows.append(row)
        group_signature_matrix.append(values)
    group_signature_matrix = np.asarray(group_signature_matrix)
    write_csv(PROCESSED / "benchmark_group_weight_decomposition.csv", group_signature_rows, ["Method", *active_short_labels])

    group_summary_rows = []
    for method, values in zip(group_signature_methods, group_signature_matrix):
        order = np.argsort(-values)
        hhi = float(np.sum(values**2))
        eff_groups = 1.0 / hhi if hhi > 0 else 0.0
        group_summary_rows.append(
            {
                "Method": method,
                "Largest group": active_short_labels[order[0]],
                "Largest share": f"{values[order[0]]:.3f}",
                "Second group": active_short_labels[order[1]],
                "Second share": f"{values[order[1]]:.3f}",
                "Effective groups": f"{eff_groups:.2f}",
            }
        )
    write_csv(
        PROCESSED / "benchmark_group_weight_summary.csv",
        group_summary_rows,
        ["Method", "Largest group", "Largest share", "Second group", "Second share", "Effective groups"],
    )
    write_latex_table(
        TABLES / "table_benchmark_group_weights.tex",
        group_summary_rows,
        [
            ("Method", "Weighting scheme"),
            ("Largest group", "Largest group"),
            ("Largest share", "Share"),
            ("Second group", "Second group"),
            ("Second share", "Share"),
            ("Effective groups", "Effective groups"),
        ],
        "Main-criterion weight concentration implied by benchmark weighting schemes.",
        "tab:benchmark_group_weights",
        align="llrlrr",
    )

    for row, ahp_weight in zip(group_rows, active_group_weights["AHP"]):
        row["Retained AHP weight"] = f"{ahp_weight:.4f}"
    write_csv(
        PROCESSED / "active_criterion_screening.csv",
        group_rows,
        ["Criterion", "Original sub-criteria", "Constant sub-criteria", "Active sub-criteria", "Status", "Retained AHP weight"],
    )
    write_latex_table(
        TABLES / "table_active_criteria.tex",
        group_rows,
        [
            ("Criterion", "Main criterion"),
            ("Original sub-criteria", "Total"),
            ("Constant sub-criteria", "Constant"),
            ("Active sub-criteria", "Retained"),
            ("Retained AHP weight", "Renormalized AHP weight"),
        ],
        "Variable screening applied to the GIS-derived decision matrix. The weight column reports the AHP main-criterion weight after non-discriminating groups are removed and the retained groups are renormalized.",
        "tab:active_criteria",
        align="lrrrr",
    )

    equal_sub_weight = 1.0 / X_active.shape[1]
    effective_rows = []
    for gidx, (_, label) in enumerate(GROUPS):
        count = int(active_counts[gidx])
        if count == 0:
            per_sub = 0.0
            ratio_equal = 0.0
        else:
            per_sub = float(active_group_weights["AHP"][gidx] / count)
            ratio_equal = per_sub / equal_sub_weight
        effective_rows.append(
            {
                "Main criterion": label,
                "Active sub-criteria": count,
                "Renormalized AHP weight": f"{active_group_weights['AHP'][gidx]:.4f}",
                "Per-subcriterion weight": f"{per_sub:.6f}",
                "Ratio to equal-subcriterion": f"{ratio_equal:.2f}",
                "Share of active variables": f"{(count / X_active.shape[1]):.3f}",
            }
        )
    write_csv(
        PROCESSED / "effective_subcriterion_weights.csv",
        effective_rows,
        [
            "Main criterion",
            "Active sub-criteria",
            "Renormalized AHP weight",
            "Per-subcriterion weight",
            "Ratio to equal-subcriterion",
            "Share of active variables",
        ],
    )
    write_latex_table(
        TABLES / "table_effective_subweights.tex",
        effective_rows,
        [
            ("Main criterion", "Main criterion"),
            ("Active sub-criteria", "Retained"),
            ("Renormalized AHP weight", "AHP group weight"),
            ("Per-subcriterion weight", "Per-subcriterion"),
            ("Ratio to equal-subcriterion", "Ratio vs. equal allocation"),
        ],
        "Effective sub-criterion weights after retained-group renormalization and equal within-group allocation.",
        "tab:effective_subweights",
        align="lrrrr",
    )

    scores = {}
    ranks = {}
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
    base_order = np.argsort(base_ranks)
    score_ranked = scores["AHP"][base_order]
    score_threshold_rows = [
        {"Metric": "Rank 1 score", "Value": f"{score_ranked[0]:.6f}"},
        {"Metric": "Rank 5 score", "Value": f"{score_ranked[4]:.6f}"},
        {"Metric": "Rank 10 score", "Value": f"{score_ranked[9]:.6f}"},
        {"Metric": "Rank 11 score", "Value": f"{score_ranked[10]:.6f}"},
        {"Metric": "Top-10 score span", "Value": f"{score_ranked[0] - score_ranked[9]:.6f}"},
        {"Metric": "Rank 10-11 score gap", "Value": f"{score_ranked[9] - score_ranked[10]:.6f}"},
    ]
    write_csv(PROCESSED / "topsis_score_thresholds.csv", score_threshold_rows, ["Metric", "Value"])
    write_latex_table(
        TABLES / "table_topsis_score_thresholds.tex",
        score_threshold_rows,
        [("Metric", "Metric"), ("Value", "Value")],
        "Score-threshold diagnostics for the screened AHP-TOPSIS ranking.",
        "tab:score_thresholds",
        align="lr",
    )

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
            top10_overlap = len(set(np.argsort(base_ranks)[:10]).intersection(set(np.argsort(ranks[method])[:10])))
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
        PROCESSED / "topsis_benchmark_summary.csv",
        benchmark_rows,
        [
            "Method",
            "Score min",
            "Score max",
            "Top-10 units",
            "Spearman vs AHP",
            "Kendall vs AHP",
            "Mean rank shift",
            "Max rank shift",
            "Top-10 overlap",
        ],
    )
    write_latex_table(
        TABLES / "table_topsis_benchmarks.tex",
        benchmark_rows,
        [
            ("Method", "Weighting scheme"),
            ("Spearman vs AHP", "$\\rho$"),
            ("Kendall vs AHP", "$\\tau$"),
            ("Mean rank shift", "Mean shift"),
            ("Max rank shift", "Max shift"),
            ("Top-10 overlap", "Top-10 overlap"),
        ],
        "Rank agreement between screened AHP-TOPSIS and alternative weighting schemes.",
        "tab:topsis_benchmarks",
        align="lrrrrr",
    )

    active_gidx = np.where(active_counts > 0)[0]
    group_matrix = group_profile[:, active_gidx]
    group_directions = np.ones(group_matrix.shape[1], dtype=int)
    reduced_rows = []
    reduced_rank_sets = {}

    reduced_specs = [
        (
            "Group-composite AHP",
            group_matrix,
            active_group_weights["AHP"][active_gidx] / active_group_weights["AHP"][active_gidx].sum(),
            group_directions,
        ),
        (
            "Group-composite equal",
            group_matrix,
            np.ones(len(active_gidx)) / len(active_gidx),
            group_directions,
        ),
    ]
    cluster_matrix, cluster_weights, cluster_directions, cluster_counts, cluster_sizes = correlation_cluster_composite(
        Z,
        active_group_index,
        active_group_weights["AHP"],
        threshold=0.95,
    )
    reduced_specs.append(
        (
            "Correlation-clustered AHP",
            cluster_matrix,
            cluster_weights,
            cluster_directions,
        )
    )

    single_variable_groups = np.where(active_counts == 1)[0]
    if len(single_variable_groups):
        keep_single = ~np.isin(active_group_index, single_variable_groups)
        keep_counts = active_counts.copy()
        keep_counts[single_variable_groups] = 0
        _, no_single_weights = normalize_group_weights_for_active(w_ahp, keep_counts)
        reduced_specs.append(
            (
                "No single-variable groups",
                X_active[:, keep_single],
                no_single_weights,
                directions[keep_single],
            )
        )

    for label, matrix_reduced, weights_reduced, directions_reduced in reduced_specs:
        reduced_scores, reduced_ranks = topsis(matrix_reduced, weights_reduced, directions_reduced)
        reduced_rank_sets[label] = reduced_ranks
        shifts = np.abs(base_ranks - reduced_ranks)
        top10 = (np.argsort(reduced_ranks)[:10] + 1).tolist()
        reduced_rows.append(
            {
                "Reduced model": label,
                "Variables used": matrix_reduced.shape[1],
                "Spearman vs screened AHP": f"{spearmanr(base_ranks, reduced_ranks).statistic:.4f}",
                "Kendall vs screened AHP": f"{kendalltau(base_ranks, reduced_ranks).statistic:.4f}",
                "Mean rank shift": f"{shifts.mean():.2f}",
                "Max rank shift": int(shifts.max()),
                "Top-5 overlap": len(set(np.argsort(base_ranks)[:5]).intersection(set(np.argsort(reduced_ranks)[:5]))),
                "Top-10 overlap": len(set(np.argsort(base_ranks)[:10]).intersection(set(np.argsort(reduced_ranks)[:10]))),
                "Top-10 units": ", ".join(map(str, top10)),
            }
        )
    write_csv(
        PROCESSED / "reduced_model_robustness.csv",
        reduced_rows,
        [
            "Reduced model",
            "Variables used",
            "Spearman vs screened AHP",
            "Kendall vs screened AHP",
            "Mean rank shift",
            "Max rank shift",
            "Top-5 overlap",
            "Top-10 overlap",
            "Top-10 units",
        ],
    )
    write_latex_table(
        TABLES / "table_reduced_model_robustness.tex",
        reduced_rows,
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
        "tab:reduced_robustness",
        align="lrrrrrr",
    )

    cluster_summary_rows = []
    for gidx in active_gidx:
        sizes = cluster_sizes.get(int(gidx), [])
        cluster_summary_rows.append(
            {
                "Main criterion": GROUPS[int(gidx)][1],
                "Retained sub-criteria": int(active_counts[gidx]),
                "Clusters": int(cluster_counts.get(int(gidx), 0)),
                "Largest cluster": max(sizes) if sizes else 0,
            }
        )
    write_csv(
        PROCESSED / "correlation_cluster_summary.csv",
        cluster_summary_rows,
        ["Main criterion", "Retained sub-criteria", "Clusters", "Largest cluster"],
    )
    write_latex_table(
        TABLES / "table_correlation_cluster_summary.tex",
        cluster_summary_rows,
        [
            ("Main criterion", "Main criterion"),
            ("Retained sub-criteria", "Retained"),
            ("Clusters", "Clusters"),
            ("Largest cluster", "Largest cluster"),
        ],
        "Within-group correlation clusters formed at $|r| \\geq 0.95$ for the cluster-composite robustness model.",
        "tab:cluster_summary",
        align="lrrr",
    )

    method_sensitivity = {
        "Vector TOPSIS": (scores["AHP"], ranks["AHP"]),
        "Min-max TOPSIS": topsis_minmax(Z, active_sub_weights["AHP"]),
        "SAW": saw(Z, active_sub_weights["AHP"]),
    }
    method_rows = []
    for label, (method_scores, method_ranks) in method_sensitivity.items():
        shifts = np.abs(base_ranks - method_ranks)
        top10 = (np.argsort(method_ranks)[:10] + 1).tolist()
        method_rows.append(
            {
                "Method": label,
                "Spearman vs vector TOPSIS": "" if label == "Vector TOPSIS" else f"{spearmanr(base_ranks, method_ranks).statistic:.4f}",
                "Kendall vs vector TOPSIS": "" if label == "Vector TOPSIS" else f"{kendalltau(base_ranks, method_ranks).statistic:.4f}",
                "Mean rank shift": "" if label == "Vector TOPSIS" else f"{shifts.mean():.2f}",
                "Max rank shift": "" if label == "Vector TOPSIS" else int(shifts.max()),
                "Top-5 overlap": "" if label == "Vector TOPSIS" else len(set(np.argsort(base_ranks)[:5]).intersection(set(np.argsort(method_ranks)[:5]))),
                "Top-10 overlap": "" if label == "Vector TOPSIS" else len(set(np.argsort(base_ranks)[:10]).intersection(set(np.argsort(method_ranks)[:10]))),
                "Top-10 units": ", ".join(map(str, top10)),
                "Score min": f"{method_scores.min():.4f}",
                "Score max": f"{method_scores.max():.4f}",
            }
        )
    write_csv(
        PROCESSED / "aggregation_method_sensitivity.csv",
        method_rows,
        [
            "Method",
            "Spearman vs vector TOPSIS",
            "Kendall vs vector TOPSIS",
            "Mean rank shift",
            "Max rank shift",
            "Top-5 overlap",
            "Top-10 overlap",
            "Top-10 units",
            "Score min",
            "Score max",
        ],
    )
    write_latex_table(
        TABLES / "table_aggregation_method_sensitivity.tex",
        method_rows,
        [
            ("Method", "Scoring method"),
            ("Spearman vs vector TOPSIS", "$\\rho$"),
            ("Mean rank shift", "Mean shift"),
            ("Max rank shift", "Max shift"),
            ("Top-5 overlap", "Top-5"),
            ("Top-10 overlap", "Top-10"),
        ],
        "Sensitivity of the screened AHP ranking to TOPSIS normalization and additive scoring.",
        "tab:method_sensitivity",
        align="lrrrrr",
    )

    capped_rank_sets = {}
    cap_rows = []
    for cap_multiplier in [10, 5, 2]:
        cap_weights = capped_single_variable_subweights(active_sub_weights["AHP"], active_counts, active_group_index, cap_multiplier)
        cap_scores, cap_ranks = topsis(X_active, cap_weights, directions)
        capped_rank_sets[f"Single-variable cap {cap_multiplier}x"] = cap_ranks
        shifts = np.abs(base_ranks - cap_ranks)
        socio_group = [idx for idx, (_, label) in enumerate(GROUPS) if label == "Socio-Demographic Characteristics"][0]
        socio_share = cap_weights[active_group_index == socio_group].sum()
        cap_rows.append(
            {
                "Scenario": f"{cap_multiplier}x equal-subcriterion cap",
                "Socio-demographic weight": f"{socio_share:.4f}",
                "Unit 10 rank": int(cap_ranks[9]),
                "Spearman vs screened AHP": f"{spearmanr(base_ranks, cap_ranks).statistic:.4f}",
                "Kendall vs screened AHP": f"{kendalltau(base_ranks, cap_ranks).statistic:.4f}",
                "Mean rank shift": f"{shifts.mean():.2f}",
                "Max rank shift": int(shifts.max()),
                "Top-5 overlap": len(set(np.argsort(base_ranks)[:5]).intersection(set(np.argsort(cap_ranks)[:5]))),
                "Top-10 overlap": len(set(np.argsort(base_ranks)[:10]).intersection(set(np.argsort(cap_ranks)[:10]))),
                "Top-10 units": ", ".join(map(str, (np.argsort(cap_ranks)[:10] + 1).tolist())),
            }
        )
    write_csv(
        PROCESSED / "single_variable_cap_sensitivity.csv",
        cap_rows,
        [
            "Scenario",
            "Socio-demographic weight",
            "Unit 10 rank",
            "Spearman vs screened AHP",
            "Kendall vs screened AHP",
            "Mean rank shift",
            "Max rank shift",
            "Top-5 overlap",
            "Top-10 overlap",
            "Top-10 units",
        ],
    )
    write_latex_table(
        TABLES / "table_single_variable_cap_sensitivity.tex",
        cap_rows,
        [
            ("Scenario", "Scenario"),
            ("Socio-demographic weight", "Socio-demographic weight"),
            ("Unit 10 rank", "Unit 10 rank"),
            ("Spearman vs screened AHP", "$\\rho$"),
            ("Mean rank shift", "Mean shift"),
            ("Top-10 overlap", "Top-10"),
        ],
        "Sensitivity to capping the effective weight of single-variable main-criterion groups.",
        "tab:single_variable_caps",
        align="lrrrrr",
    )

    weight_rows = []
    abc_ci = 1.96 * abc_all.std(axis=0, ddof=1) / math.sqrt(abc_all.shape[0])
    mde_ci = 1.96 * mde_all.std(axis=0, ddof=1) / math.sqrt(mde_all.shape[0])
    rank_ahp = ranks_from_weights(w_ahp)
    rank_abc_runs = np.vstack([ranks_from_weights(row) for row in abc_all])
    rank_mde_runs = np.vstack([ranks_from_weights(row) for row in mde_all])
    for i, label in enumerate(manuscript_order):
        weight_rows.append(
            {
                "Criterion": label,
                "AHP": f"{w_ahp[i]:.4f}",
                "LLSM": f"{w_llsm[i]:.4f}",
                "LAD-LP": f"{w_lad[i]:.4f}",
                "ABC mean": f"{w_abc_mean[i]:.4f}",
                "ABC 95 CI": f"{w_abc_mean[i]:.4f} +/- {abc_ci[i]:.4f}",
                "MDE mean": f"{w_mde_mean[i]:.4f}",
                "MDE 95 CI": f"{w_mde_mean[i]:.4f} +/- {mde_ci[i]:.4f}",
                "AHP rank": int(rank_ahp[i]),
                "ABC rank mean": f"{rank_abc_runs[:, i].mean():.2f}",
                "MDE rank mean": f"{rank_mde_runs[:, i].mean():.2f}",
            }
        )
    weight_rows.sort(key=lambda r: int(r["AHP rank"]))
    write_csv(
        PROCESSED / "weight_summary.csv",
        weight_rows,
        [
            "Criterion",
            "AHP",
            "LLSM",
            "LAD-LP",
            "ABC mean",
            "ABC 95 CI",
            "MDE mean",
            "MDE 95 CI",
            "AHP rank",
            "ABC rank mean",
            "MDE rank mean",
        ],
    )
    write_latex_table(
        TABLES / "table_weight_summary.tex",
        weight_rows,
        [
            ("Criterion", "Criterion"),
            ("AHP", "AHP"),
            ("LLSM", "LLSM"),
            ("LAD-LP", "LAD-LP"),
            ("ABC mean", "ABC"),
            ("MDE mean", "MDE"),
            ("AHP rank", "AHP rank"),
            ("ABC rank mean", "ABC rank"),
            ("MDE rank mean", "MDE rank"),
        ],
        "Consensus AHP weights and evolutionary calibrated weights.",
        "tab:weights",
        align="lrrrrrrrr",
    )

    run_data = ahp_npz["run_data"]
    abc_fit = run_data["ABC_Fitness"]
    mde_fit = run_data["MDE_Fitness"]
    u_stat, p_val = mannwhitneyu(abc_fit, mde_fit, alternative="two-sided")
    n1, n2 = len(abc_fit), len(mde_fit)
    cles_abc_better = sum(a < m for a in abc_fit for m in mde_fit) / (n1 * n2)
    pooled_std = math.sqrt((abc_fit.std(ddof=1) ** 2 + mde_fit.std(ddof=1) ** 2) / 2)
    cohens_d = (abc_fit.mean() - mde_fit.mean()) / pooled_std
    performance_rows = [
        {
            "Metric": "Robust L1 error, minimum",
            "AHP": f"{objective_l1(matrix, w_ahp_matrix_order):.6f}",
            "ABC": f"{abc_fit.min():.6f}",
            "MDE": f"{mde_fit.min():.6f}",
        },
        {
            "Metric": "Robust L1 error, mean",
            "AHP": f"{objective_l1(matrix, w_ahp_matrix_order):.6f}",
            "ABC": f"{abc_fit.mean():.6f}",
            "MDE": f"{mde_fit.mean():.6f}",
        },
        {
            "Metric": "Runtime per run, mean seconds",
            "AHP": "0.006",
            "ABC": f"{run_data['ABC_Time'].mean():.3f}",
            "MDE": f"{run_data['MDE_Time'].mean():.3f}",
        },
        {
            "Metric": "Spearman weight correlation, mean",
            "AHP": "1.000",
            "ABC": f"{run_data['ABC_Corr'].mean():.4f}",
            "MDE": f"{run_data['MDE_Corr'].mean():.4f}",
        },
        {
            "Metric": "ABC-MDE Mann-Whitney p",
            "AHP": "",
            "ABC": f"U={u_stat:.1f}",
            "MDE": f"p={p_val:.2e}",
        },
        {
            "Metric": "Effect size",
            "AHP": "",
            "ABC": f"CLES={cles_abc_better:.3f}",
            "MDE": f"d={cohens_d:.3f}",
        },
    ]
    write_csv(PROCESSED / "optimization_performance.csv", performance_rows, ["Metric", "AHP", "ABC", "MDE"])
    write_latex_table(
        TABLES / "table_optimization_performance.tex",
        performance_rows,
        [("Metric", "Metric"), ("AHP", "AHP"), ("ABC", "ABC"), ("MDE", "MDE")],
        "Optimization diagnostics for the consensus pairwise comparison matrix.",
        "tab:optimization",
        align="lrrr",
    )

    parameter_rows = [
        {"Parameter": "Decision dimension", "ABC": "14", "MDE": "14"},
        {"Parameter": "Candidate bounds", "ABC": "[0.1, 10.0]", "MDE": "[0.1, 10.0]"},
        {"Parameter": "Population structure", "ABC": "30 colonies: 15 employed bees and 15 onlookers", "MDE": "90 main pool; 30-member sampled sub-population"},
        {"Parameter": "Iterations", "ABC": "250", "MDE": "250"},
        {"Parameter": "Independent runs", "ABC": "30", "MDE": "30"},
        {"Parameter": "Fitness function", "ABC": "Mean absolute log-ratio error", "MDE": "Mean absolute log-ratio error"},
        {"Parameter": "Search operator", "ABC": "Single-component employed/onlooker perturbation", "MDE": "Partial-elitist differential perturbation"},
        {"Parameter": "Scale or crossover control", "ABC": "phi sampled from U(-1, 1)", "MDE": "Internally generated stochastic scale and parameter-free mask"},
        {"Parameter": "Replacement", "ABC": "Greedy if fitness improves", "MDE": "Greedy if fitness improves"},
        {"Parameter": "Additional setting", "ABC": "Scout limit = 50", "MDE": "Diversity noise updated after each iteration"},
    ]
    write_csv(PROCESSED / "calibration_parameter_settings.csv", parameter_rows, ["Parameter", "ABC", "MDE"])
    write_latex_table(
        TABLES / "table_calibration_parameters.tex",
        parameter_rows,
        [("Parameter", "Parameter"), ("ABC", "ABC"), ("MDE", "MDE")],
        "Parameter settings and implementation details for the evolutionary calibration runs.",
        "tab:calibration_parameters",
        align="lll",
    )

    calibration_weight_sets = {
        "AHP eigenvector": (w_ahp_matrix_order, "AHP"),
        "LLSM geometric mean": (w_llsm_matrix_order, "LLSM"),
        "LAD-LP deterministic L1": (w_lad_matrix_order, "LAD-LP"),
        "ABC best run": (w_abc_best_matrix_order, "ABC"),
        "MDE best run": (w_mde_best_matrix_order, "MDE"),
    }
    baseline_rows = []
    for label, (weights_matrix_order, ranking_key) in calibration_weight_sets.items():
        if ranking_key == "AHP":
            rank_corr = "1.0000"
            top_overlap = 10
        else:
            weights_manuscript_order = weights_matrix_order[npz_to_order]
            _, calibration_sub_weights = normalize_group_weights_for_active(weights_manuscript_order, active_counts)
            _, calibration_ranks = topsis(X_active, calibration_sub_weights, directions)
            rank_corr = f"{spearmanr(base_ranks, calibration_ranks).statistic:.4f}"
            top_overlap = len(set(np.argsort(base_ranks)[:10]).intersection(set(np.argsort(calibration_ranks)[:10])))
        baseline_rows.append(
            {
                "Calibration method": label,
                "L1 error": f"{objective_l1(matrix, weights_matrix_order):.6f}",
                "L2 error": f"{objective_l2(matrix, weights_matrix_order):.6f}",
                "Spearman TOPSIS vs AHP": rank_corr,
                "Top-10 overlap": top_overlap,
            }
        )
    write_csv(
        PROCESSED / "calibration_baselines.csv",
        baseline_rows,
        ["Calibration method", "L1 error", "L2 error", "Spearman TOPSIS vs AHP", "Top-10 overlap"],
    )
    write_latex_table(
        TABLES / "table_calibration_baselines.tex",
        baseline_rows,
        [
            ("Calibration method", "Weight calibration"),
            ("L1 error", "Mean $|r|$"),
            ("L2 error", "Mean $r^2$"),
            ("Spearman TOPSIS vs AHP", "$\\rho$"),
            ("Top-10 overlap", "Top-10 overlap"),
        ],
        "Deterministic and evolutionary weight-calibration baselines.",
        "tab:calibration_baselines",
        align="lrrrr",
    )

    lambda_max, ci, cr, k_index, worst, gci = consistency_metrics(matrix, w_ahp_matrix_order)
    residual_methods = {
        "AHP": w_ahp_matrix_order,
        "ABC best": w_abc_best_matrix_order,
        "MDE best": w_mde_best_matrix_order,
    }
    residual_rows = []
    for name, weights in residual_methods.items():
        stats = residual_stats(matrix, weights)
        residual_rows.append(
            {
                "Method": name,
                "Mean abs residual": f"{stats['mean_abs']:.6f}",
                "Median abs residual": f"{stats['median_abs']:.6f}",
                "Q75 abs residual": f"{stats['q75_abs']:.6f}",
                "Max abs residual": f"{stats['max_abs']:.6f}",
                "RMSE": f"{stats['rmse']:.6f}",
            }
        )
    write_csv(
        PROCESSED / "residual_diagnostics.csv",
        residual_rows,
        ["Method", "Mean abs residual", "Median abs residual", "Q75 abs residual", "Max abs residual", "RMSE"],
    )
    write_latex_table(
        TABLES / "table_residual_diagnostics.tex",
        residual_rows,
        [
            ("Method", "Method"),
            ("Mean abs residual", "Mean $|r|$"),
            ("Median abs residual", "Median $|r|$"),
            ("RMSE", "RMSE"),
            ("Max abs residual", "Max $|r|$"),
        ],
        "Log-ratio residual diagnostics for the consensus AHP matrix.",
        "tab:residuals",
        align="lrrrr",
    )
    consistency_rows = [
        {"Metric": "lambda max", "Value": f"{lambda_max:.6f}"},
        {"Metric": "Consistency index", "Value": f"{ci:.6f}"},
        {"Metric": "Saaty consistency ratio", "Value": f"{cr:.6f}"},
        {"Metric": "Koczkodaj local inconsistency", "Value": f"{k_index:.6f}"},
        {"Metric": "Worst local triad", "Value": "-".join(map(str, worst))},
        {"Metric": "Geometric consistency index", "Value": f"{gci:.6f}"},
    ]
    write_csv(PROCESSED / "consistency_metrics.csv", consistency_rows, ["Metric", "Value"])

    triad_rows = local_inconsistency_triads(matrix, npz_criteria, limit=12)
    write_csv(
        PROCESSED / "local_inconsistency_triads.csv",
        triad_rows,
        ["Triad", "Criterion i", "Criterion j", "Criterion k", "Koczkodaj index", "Triad ratio"],
    )
    write_latex_table(
        TABLES / "table_inconsistency_triads.tex",
        triad_rows[:6],
        [("Triad", "Triad"), ("Koczkodaj index", "Index"), ("Triad ratio", "Ratio")],
        "Largest local triadic inconsistencies in the consensus pairwise comparison matrix. Index is Koczkodaj's triad indicator. Ratio is $a_{ik}/(a_{ij}a_{jk})$; values away from 1 indicate local multiplicative inconsistency.",
        "tab:inconsistency_triads",
        align="lrr",
    )

    residual_extreme_rows = []
    for method_name, weights in [
        ("AHP", w_ahp_matrix_order),
        ("LAD-LP", w_lad_matrix_order),
        ("MDE best", w_mde_best_matrix_order),
    ]:
        for row in pair_residual_extremes(matrix, npz_criteria, weights, limit=6):
            residual_extreme_rows.append({"Method": method_name, **row})
    write_csv(
        PROCESSED / "pair_residual_extremes.csv",
        residual_extreme_rows,
        ["Method", "Pair", "Observed log ratio", "Fitted log ratio", "Residual", "Abs residual"],
    )
    write_latex_table(
        TABLES / "table_pair_residual_extremes.tex",
        [row for row in residual_extreme_rows if row["Method"] == "MDE best"][:6],
        [
            ("Pair", "Pair"),
            ("Observed log ratio", "Observed"),
            ("Fitted log ratio", "Fitted"),
            ("Residual", "Residual"),
            ("Abs residual", "$|r|$"),
        ],
        "Largest pairwise log-ratio residuals after MDE best-run calibration.",
        "tab:pair_residual_extremes",
        align="lrrrr",
    )

    # Propagate empirical evolutionary weights through screened TOPSIS.
    empirical_ranks = []
    for source, weight_matrix in [("ABC", abc_all), ("MDE", mde_all)]:
        for run_id, weights in enumerate(weight_matrix, start=1):
            _, sub_weights = normalize_group_weights_for_active(weights, active_counts)
            _, rr = topsis(X_active, sub_weights, directions)
            empirical_ranks.append((source, run_id, rr))
    empirical_rank_array = np.vstack([r for _, _, r in empirical_ranks])
    top10_frequency = (empirical_rank_array <= 10).mean(axis=0)
    rank_mean = empirical_rank_array.mean(axis=0)
    rank_sd = empirical_rank_array.std(axis=0, ddof=1)
    rank_min = empirical_rank_array.min(axis=0)
    rank_max = empirical_rank_array.max(axis=0)
    structural_rank_sets = {
        "Count-adjusted AHP": ranks["Count-adjusted AHP"],
        "Group-composite AHP": reduced_rank_sets["Group-composite AHP"],
        "Correlation-clustered AHP": reduced_rank_sets["Correlation-clustered AHP"],
        "Single-variable cap 5x": capped_rank_sets["Single-variable cap 5x"],
        "Min-max TOPSIS": method_sensitivity["Min-max TOPSIS"][1],
        "SAW": method_sensitivity["SAW"][1],
    }
    if "No single-variable groups" in reduced_rank_sets:
        structural_rank_sets["No single-variable groups"] = reduced_rank_sets["No single-variable groups"]
    structural_top10_count = np.zeros(X_active.shape[0], dtype=int)
    structural_top10_models = {idx: [] for idx in range(X_active.shape[0])}
    for model_name, model_ranks in structural_rank_sets.items():
        in_top10 = model_ranks <= 10
        structural_top10_count += in_top10.astype(int)
        for idx in np.where(in_top10)[0]:
            structural_top10_models[int(idx)].append(model_name)

    top_units = np.argsort(base_ranks)[:15]
    priority_rows = []
    for idx in top_units:
        priority_rows.append(
            {
                "Unit": int(idx + 1),
                "AHP rank": int(ranks["AHP"][idx]),
                "ABC rank": int(ranks["ABC"][idx]),
                "MDE rank": int(ranks["MDE"][idx]),
                "Empirical rank mean": f"{rank_mean[idx]:.2f}",
                "Empirical rank sd": f"{rank_sd[idx]:.2f}",
                "Empirical rank range": f"{int(rank_min[idx])}-{int(rank_max[idx])}",
                "Top-10 frequency": f"{top10_frequency[idx]:.2f}",
            }
        )
    write_csv(
        PROCESSED / "priority_unit_stability.csv",
        priority_rows,
        [
            "Unit",
            "AHP rank",
            "ABC rank",
            "MDE rank",
            "Empirical rank mean",
            "Empirical rank sd",
            "Empirical rank range",
            "Top-10 frequency",
        ],
    )
    write_latex_table(
        TABLES / "table_priority_unit_stability.tex",
        priority_rows[:10],
        [
            ("Unit", "Unit"),
            ("AHP rank", "AHP"),
            ("ABC rank", "ABC"),
            ("MDE rank", "MDE"),
            ("Empirical rank range", "Empirical range"),
            ("Top-10 frequency", "Top-10 freq."),
        ],
        "Stability of the highest-priority independent units under empirical ABC and MDE weight variation.",
        "tab:priority_units",
        align="lrrrrr",
    )

    benchmark_top10_count = np.zeros(X_active.shape[0], dtype=int)
    for method in active_sub_weights:
        benchmark_top10_count += (ranks[method] <= 10).astype(int)
    priority_class_rows = []
    for idx in range(X_active.shape[0]):
        rank_width = int(rank_max[idx] - rank_min[idx])
        if base_ranks[idx] <= 10 and top10_frequency[idx] >= 0.999 and structural_top10_count[idx] >= 5:
            priority_class = "Structurally supported core"
        elif base_ranks[idx] <= 10 and top10_frequency[idx] >= 0.999:
            priority_class = "Weight-stable / structure-sensitive"
        elif base_ranks[idx] <= 15 and top10_frequency[idx] >= 0.50:
            priority_class = "High but weight-sensitive"
        elif rank_width >= 8 or benchmark_top10_count[idx] >= 3 or structural_top10_count[idx] >= 2:
            priority_class = "Model-sensitive middle"
        elif base_ranks[idx] >= 40:
            priority_class = "Lower priority"
        else:
            priority_class = "Intermediate"
        priority_class_rows.append(
            {
                "Unit": int(idx + 1),
                "AHP rank": int(base_ranks[idx]),
                "AHP score": f"{scores['AHP'][idx]:.6f}",
                "Empirical rank min": int(rank_min[idx]),
                "Empirical rank max": int(rank_max[idx]),
                "Rank width": rank_width,
                "Top-10 frequency": f"{top10_frequency[idx]:.2f}",
                "Benchmark top-10 count": int(benchmark_top10_count[idx]),
                "Structural top-10 count": int(structural_top10_count[idx]),
                "Priority class": priority_class,
            }
        )
    write_csv(
        PROCESSED / "priority_classes.csv",
        priority_class_rows,
        [
            "Unit",
            "AHP rank",
            "AHP score",
            "Empirical rank min",
            "Empirical rank max",
            "Rank width",
            "Top-10 frequency",
            "Benchmark top-10 count",
            "Structural top-10 count",
            "Priority class",
        ],
    )

    stable_core_rows = []
    structural_total = len(structural_rank_sets)
    for idx in top_units:
        stable_core_rows.append(
            {
                "Unit": int(idx + 1),
                "Base rank": int(base_ranks[idx]),
                "AHP score": f"{scores['AHP'][idx]:.6f}",
                "Empirical top-10 frequency": f"{top10_frequency[idx]:.2f}",
                "Structural top-10 count": f"{int(structural_top10_count[idx])}/{structural_total}",
                "Structural models": ", ".join(structural_top10_models[idx]),
                "Priority class": priority_class_rows[idx]["Priority class"],
            }
        )
    write_csv(
        PROCESSED / "stable_priority_core.csv",
        stable_core_rows,
        [
            "Unit",
            "Base rank",
            "AHP score",
            "Empirical top-10 frequency",
            "Structural top-10 count",
            "Structural models",
            "Priority class",
        ],
    )
    write_latex_table(
        TABLES / "table_stable_priority_core.tex",
        stable_core_rows[:10],
        [
            ("Unit", "Unit"),
            ("Base rank", "Base rank"),
            ("AHP score", "Score"),
            ("Empirical top-10 frequency", "Empirical freq."),
            ("Structural top-10 count", "Structural count"),
            ("Priority class", "Class"),
        ],
        "Priority-core classification combining calibrated weight propagation with structural robustness models.",
        "tab:stable_core",
        align="lrrrll",
    )

    active_gidx = np.where(active_counts > 0)[0]
    priority_profile_rows = []
    for idx in np.argsort(base_ranks)[:15]:
        contribution = group_profile[idx, active_gidx] * active_group_weights["AHP"][active_gidx]
        driver_order = np.argsort(-contribution)
        top_drivers = [
            f"{short_label(GROUPS[int(active_gidx[pos])][1])} ({group_profile[idx, active_gidx[pos]]:.2f})"
            for pos in driver_order[:3]
        ]
        row = {
            "Unit": int(idx + 1),
            "AHP rank": int(base_ranks[idx]),
            "AHP score": f"{scores['AHP'][idx]:.6f}",
            "Empirical range": f"{int(rank_min[idx])}-{int(rank_max[idx])}",
            "Top-10 frequency": f"{top10_frequency[idx]:.2f}",
            "Top evidence profiles": ", ".join(top_drivers),
            "Priority class": priority_class_rows[idx]["Priority class"],
        }
        for gidx in active_gidx:
            row[short_label(GROUPS[int(gidx)][1])] = f"{group_profile[idx, gidx]:.4f}"
        priority_profile_rows.append(row)
    write_csv(
        PROCESSED / "priority_unit_profiles.csv",
        priority_profile_rows,
        ["Unit", "AHP rank", "AHP score", "Empirical range", "Top-10 frequency", "Top evidence profiles", "Priority class", *active_short_labels],
    )
    write_latex_table(
        TABLES / "table_priority_unit_profiles.tex",
        priority_profile_rows[:10],
        [
            ("Unit", "Unit"),
            ("AHP rank", "Rank"),
            ("AHP score", "TOPSIS score"),
            ("Empirical range", "Empirical range"),
            ("Top-10 frequency", "Top-10 freq."),
            ("Top evidence profiles", "Highest group profiles"),
        ],
        "Evidence profiles and empirical rank stability of the highest-priority independent units. Values in parentheses are benefit-cost normalized group means.",
        "tab:priority_profiles",
        align="lrrrll",
    )

    # Leave-one-main-criterion-out robustness.
    loo_rows = []
    for gidx, (_, label) in enumerate(GROUPS):
        if active_counts[gidx] == 0:
            continue
        keep_columns = active_group_index != gidx
        keep_groups = active_counts.copy()
        keep_groups[gidx] = 0
        _, loo_weights = normalize_group_weights_for_active(w_ahp, keep_groups)
        loo_scores, loo_ranks = topsis(X_active[:, keep_columns], loo_weights, directions[keep_columns])
        shifts = np.abs(base_ranks - loo_ranks)
        score_changes = np.abs(scores["AHP"] - loo_scores)
        top10_overlap = len(set(np.argsort(base_ranks)[:10]).intersection(set(np.argsort(loo_ranks)[:10])))
        loo_rows.append(
            {
                "Omitted criterion": label,
                "Spearman vs base": f"{spearmanr(base_ranks, loo_ranks).statistic:.4f}",
                "Kendall vs base": f"{kendalltau(base_ranks, loo_ranks).statistic:.4f}",
                "Mean rank shift": f"{shifts.mean():.2f}",
                "Max rank shift": int(shifts.max()),
                "Mean score change": f"{score_changes.mean():.6f}",
                "Max score change": f"{score_changes.max():.6f}",
                "Top-10 overlap": top10_overlap,
            }
        )
    write_csv(
        PROCESSED / "leave_one_group_out.csv",
        loo_rows,
        [
            "Omitted criterion",
            "Spearman vs base",
            "Kendall vs base",
            "Mean rank shift",
            "Max rank shift",
            "Mean score change",
            "Max score change",
            "Top-10 overlap",
        ],
    )
    write_latex_table(
        TABLES / "table_leave_one_group_out.tex",
        loo_rows,
        [
            ("Omitted criterion", "Omitted criterion"),
            ("Spearman vs base", "$\\rho$"),
            ("Mean rank shift", "Mean shift"),
            ("Max rank shift", "Max shift"),
            ("Mean score change", "Mean score change"),
            ("Max score change", "Max score change"),
            ("Top-10 overlap", "Top-10 overlap"),
        ],
        "Leave-one-main-criterion-out robustness of the screened AHP-TOPSIS ranking.",
        "tab:loo",
        align="lrrrrrr",
    )

    # Processed matrices for reproducibility.
    np.savetxt(PROCESSED / "active_decision_matrix.csv", X_active, delimiter=",", fmt="%.10g")
    np.savetxt(PROCESSED / "active_criterion_directions.csv", directions[None, :], delimiter=",", fmt="%d")
    np.savetxt(PROCESSED / "active_subcriterion_original_indices.csv", active_sub_index[None, :], delimiter=",", fmt="%d")
    np.savetxt(PROCESSED / "consensus_ahp_matrix.csv", matrix, delimiter=",", fmt="%.10g")

    # Figures.
    plot_method_framework(FIGURES / "workflow_schematic_auto")  # published Figure 3 is figures/fig3_methodological_framework.pdf

    fig, ax = plt.subplots(figsize=(10.0, 8.6))
    order = np.argsort(w_ahp)
    y = np.arange(len(order))
    weight_stack = np.vstack([w_ahp, w_llsm, w_lad, w_abc_mean, w_mde_mean])
    lo = weight_stack[:, order].min(axis=0)
    hi = weight_stack[:, order].max(axis=0)
    # subtle band showing the spread of the five calibrated weights per criterion
    ax.barh(y, hi - lo, left=lo, height=0.82, color="#eef2f4", edgecolor="#d4dde1", linewidth=0.6, zorder=0)
    # vertical offsets keep the five near-identical weights individually readable
    method_specs = [
        ("AHP", w_ahp, "#1b1b1b", "o", 0.30, 60),
        ("LLSM", w_llsm, "#7a5195", "s", 0.15, 46),
        ("LAD-LP", w_lad, "#ef5675", "D", 0.00, 44),
        ("ABC", w_abc_mean, "#2a6f97", "^", -0.15, 50),
        ("MDE", w_mde_mean, "#c44536", "v", -0.30, 50),
    ]
    for name, weights, color, marker, off, size in method_specs:
        if name == "ABC":
            ax.errorbar(weights[order], y + off, xerr=abc_ci[order], fmt=marker, color=color, ms=6, capsize=2, elinewidth=0.9, label=name, zorder=3)
        elif name == "MDE":
            ax.errorbar(weights[order], y + off, xerr=mde_ci[order], fmt=marker, color=color, ms=6, capsize=2, elinewidth=0.9, label=name, zorder=3)
        else:
            ax.scatter(weights[order], y + off, marker=marker, color=color, s=size, edgecolor="white", linewidth=0.5, label=name, zorder=3)
    for yi in y[:-1]:
        ax.axhline(yi + 0.5, color="#f0f0f0", linewidth=0.6, zorder=0)
    ax.set_xlabel("Main-criterion weight", fontsize=11)
    ax.set_yticks(y)
    ax.set_yticklabels([short_label(manuscript_order[i]) for i in order], fontsize=10)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.tick_params(axis="x", labelsize=9)
    ax.legend(frameon=False, ncols=5, loc="upper center", bbox_to_anchor=(0.5, 1.05), fontsize=10, handletextpad=0.3, columnspacing=1.1)
    ax.grid(axis="x", alpha=0.30, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_weight_comparison.png", dpi=500, bbox_inches="tight")
    fig.savefig(FIGURES / "fig5_weight_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ahp_npz["best_abc_run_conv"], label="ABC", color="#2a6f97", linewidth=2)
    ax.plot(ahp_npz["best_mde_run_conv"], label="MDE", color="#c44536", linewidth=2)
    lad_ref = objective_l1(matrix, w_lad_matrix_order)
    ax.axhline(lad_ref, color="#444444", linewidth=1.1, linestyle="--")
    ax.text(len(ahp_npz["best_abc_run_conv"]) * 0.56, lad_ref + 0.00008, "LAD-LP reference", fontsize=8, color="#444444")
    ax.set_ylim(0.2660, 0.2865)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mean absolute log-ratio error (best run)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig16_convergence.png", dpi=500, bbox_inches="tight")
    fig.savefig(FIGURES / "fig16_convergence.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    residual_lists = [np.abs(residual_stats(matrix, w)["residuals"]) for w in [w_ahp, w_abc_best, w_mde_best]]
    violins = axes[0].violinplot(residual_lists, showmeans=False, showmedians=True, showextrema=True)
    for body, color in zip(violins["bodies"], ["#8c8c8c", "#2a6f97", "#c44536"]):
        body.set_facecolor(color)
        body.set_edgecolor("white")
        body.set_alpha(0.65)
    for key in ["cmedians", "cmins", "cmaxes", "cbars"]:
        violins[key].set_color("#333333")
        violins[key].set_linewidth(0.9)
    axes[0].set_xticks([1, 2, 3])
    axes[0].set_xticklabels(["AHP", "ABC best", "MDE best"])
    axes[0].set_ylabel("Absolute log-ratio residual")
    axes[0].grid(axis="y", alpha=0.25)
    stats = residual_stats(matrix, w_mde_best)
    axes[1].scatter(stats["fitted"], stats["observed"], s=22, alpha=0.7, color="#2a6f97")
    lo = min(stats["fitted"].min(), stats["observed"].min())
    hi = max(stats["fitted"].max(), stats["observed"].max())
    axes[1].plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Model log weight ratio")
    axes[1].set_ylabel("Observed log judgment")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig6_residual_diagnostics.png", dpi=500, bbox_inches="tight")
    fig.savefig(FIGURES / "fig6_residual_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)

    top_n = 15
    units_by_base = np.argsort(base_ranks)[:top_n]
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    x_methods = np.arange(3)
    method_sequence = [("AHP", "#222222"), ("ABC", "#2a6f97"), ("MDE", "#c44536")]
    for unit_idx in units_by_base:
        ys = [ranks[method][unit_idx] for method, _ in method_sequence]
        ax.plot(x_methods, ys, color="#9aa6aa", linewidth=1.2, alpha=0.75)
        ax.scatter(x_methods, ys, s=28, color=[color for _, color in method_sequence], zorder=3)
        ax.text(2.06, ys[-1], str(unit_idx + 1), va="center", fontsize=8)
    ax.set_xticks(x_methods)
    ax.set_xticklabels([method for method, _ in method_sequence])
    ax.invert_yaxis()
    ax.set_ylabel("TOPSIS rank")
    ax.set_xlim(-0.15, 2.38)
    ax.set_title("Top-15 unit rank trajectories")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig8_rank_shift_top25.png", dpi=500, bbox_inches="tight")
    fig.savefig(FIGURES / "fig8_rank_shift_top25.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(priority_rows[:15]))
    units = [int(row["Unit"]) for row in priority_rows[:15]]
    means = np.array([rank_mean[u - 1] for u in units])
    low = np.array([rank_min[u - 1] for u in units])
    high = np.array([rank_max[u - 1] for u in units])
    ax.errorbar(means, y, xerr=[means - low, high - means], fmt="o", color="#2a6f97", ecolor="#879da8", capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels([str(u) for u in units])
    ax.invert_yaxis()
    ax.set_xlabel("Empirical rank range across 60 calibrated weight vectors")
    ax.set_ylabel("Independent unit")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig9_empirical_rank_uncertainty.png", dpi=500, bbox_inches="tight")
    fig.savefig(FIGURES / "fig9_empirical_rank_uncertainty.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    rank_positions = np.arange(1, len(score_ranked) + 1)
    colors = np.where(rank_positions <= 10, "#2a6f97", "#9aa6aa")
    ax.scatter(rank_positions, score_ranked, s=np.where(rank_positions <= 10, 44, 24), color=colors, edgecolor="white", linewidth=0.4)
    ax.axvline(10.5, color="#444444", linestyle="--", linewidth=1.0)
    ax.annotate(
        f"Rank 10-11 gap = {score_ranked[9] - score_ranked[10]:.4f}",
        xy=(10.5, (score_ranked[9] + score_ranked[10]) / 2),
        xytext=(16, score_ranked[9] + 0.006),
        textcoords="data",
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8),
    )
    ax.set_xlabel("Rank under screened AHP-TOPSIS")
    ax.set_ylabel("TOPSIS closeness coefficient")
    ax.set_title("Score distribution across all 54 units")
    ax.grid(alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig7_topsis_score_distribution.png", dpi=500, bbox_inches="tight")
    fig.savefig(FIGURES / "fig7_topsis_score_distribution.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    loo_order = np.argsort([float(row["Spearman vs base"]) for row in loo_rows])
    loo_spearman = np.array([float(row["Spearman vs base"]) for row in loo_rows])[loo_order]
    loo_labels = [short_label(loo_rows[i]["Omitted criterion"]) for i in loo_order]
    colors = ["#c44536" if value < 0.70 else "#52796f" for value in loo_spearman]
    ax.barh(np.arange(len(loo_rows)), loo_spearman, color=colors)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Spearman correlation with base ranking")
    ax.axvline(1.0, color="#333333", linewidth=1.0, linestyle="--")
    ax.set_yticks(np.arange(len(loo_rows)))
    ax.set_yticklabels(loo_labels, fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig14_leave_one_group_out.png", dpi=500, bbox_inches="tight")
    fig.savefig(FIGURES / "fig14_leave_one_group_out.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    red_labels = [row["Reduced model"] for row in reduced_rows]
    red_spearman = np.array([float(row["Spearman vs screened AHP"]) for row in reduced_rows])
    y_red = np.arange(len(reduced_rows))
    red_colors = ["#52796f" if value >= 0.70 else "#c44536" if value < 0.50 else "#2a6f97" for value in red_spearman]
    ax.barh(y_red, red_spearman, color=red_colors)
    ax.set_yticks(y_red)
    ax.set_yticklabels(red_labels, fontsize=9)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Spearman correlation with screened AHP-TOPSIS")
    for i, row in enumerate(reduced_rows):
        ax.text(float(row["Spearman vs screened AHP"]) + 0.015, i, f"Top-10={row['Top-10 overlap']}/10", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig15_reduced_model_robustness.png", dpi=500, bbox_inches="tight")
    fig.savefig(FIGURES / "fig15_reduced_model_robustness.pdf", bbox_inches="tight")
    plt.close(fig)

    profile_units = np.array([int(row["Unit"]) - 1 for row in priority_profile_rows])
    profile_values = group_profile[profile_units[:, None], active_gidx[None, :]]
    fig, ax = plt.subplots(figsize=(11.2, 5.9))
    im = ax.imshow(profile_values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(active_gidx)))
    ax.set_xticklabels(active_short_labels, rotation=42, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(profile_units)))
    ax.set_yticklabels([str(i + 1) for i in profile_units], fontsize=8.5)
    ax.set_xlabel("Retained main-criterion group")
    ax.set_ylabel("Independent unit ordered by AHP-TOPSIS rank")
    cbar = fig.colorbar(im, ax=ax, fraction=0.026, pad=0.02)
    cbar.set_label("Benefit-cost normalized group profile")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig11_priority_profile_heatmap.png", dpi=500, bbox_inches="tight")
    fig.savefig(FIGURES / "fig11_priority_profile_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11.4, 5.4))
    left = np.zeros(len(group_signature_methods))
    colors = plt.cm.tab20(np.linspace(0, 1, len(active_short_labels)))
    for col_id, (label, color) in enumerate(zip(active_short_labels, colors)):
        ax.barh(group_signature_methods, group_signature_matrix[:, col_id], left=left, color=color, edgecolor="white", linewidth=0.4, label=label)
        left += group_signature_matrix[:, col_id]
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of total retained sub-criterion weight")
    ax.legend(frameon=False, fontsize=7, ncols=2, bbox_to_anchor=(1.01, 1.0), loc="upper left")
    ax.grid(axis="x", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_benchmark_group_weight_signatures.png", dpi=500, bbox_inches="tight")
    fig.savefig(FIGURES / "fig13_benchmark_group_weight_signatures.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(abs_corr_upper, bins=30, color="#52796f", edgecolor="white")
    axes[0].axvline(0.90, color="#c44536", linestyle="--", linewidth=1.3)
    axes[0].axvline(0.95, color="#7a5195", linestyle=":", linewidth=1.5)
    axes[0].set_xlabel("Absolute pairwise correlation")
    axes[0].set_ylabel("Sub-criterion pairs")
    axes[0].grid(axis="y", alpha=0.20)
    add_panel_label(axes[0], "A")

    active_effective_rows = [row for row in effective_rows if int(row["Active sub-criteria"]) > 0]
    active_effective_rows.sort(key=lambda row: float(row["Ratio to equal-subcriterion"]))
    ratios = np.array([float(row["Ratio to equal-subcriterion"]) for row in active_effective_rows])
    labels = [short_label(row["Main criterion"]) for row in active_effective_rows]
    y_eff = np.arange(len(active_effective_rows))
    axes[1].hlines(y_eff, 0, ratios, color="#b9c9cf", linewidth=2.2)
    axes[1].scatter(ratios, y_eff, color="#2a6f97", s=42, zorder=3)
    axes[1].axvline(1.0, color="black", linewidth=1, linestyle="--")
    axes[1].set_yticks(y_eff)
    axes[1].set_yticklabels(labels, fontsize=8)
    axes[1].set_xlabel("Per-subcriterion AHP weight / equal-subcriterion weight")
    axes[1].grid(axis="x", alpha=0.20)
    add_panel_label(axes[1], "B")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_redundancy_effective_weight.png", dpi=500, bbox_inches="tight")
    fig.savefig(FIGURES / "fig4_redundancy_effective_weight.pdf", bbox_inches="tight")
    plt.close(fig)

    class_order = [
        "Structurally supported core",
        "Weight-stable / structure-sensitive",
        "High but weight-sensitive",
        "Model-sensitive middle",
        "Intermediate",
        "Lower priority",
    ]
    class_colors = {
        "Structurally supported core": "#1b9e77",
        "Weight-stable / structure-sensitive": "#4daf4a",
        "High but weight-sensitive": "#66a61e",
        "Model-sensitive middle": "#d95f02",
        "Intermediate": "#7570b3",
        "Lower priority": "#8c8c8c",
    }
    class_markers = {
        "Structurally supported core": "o",
        "Weight-stable / structure-sensitive": "P",
        "High but weight-sensitive": "s",
        "Model-sensitive middle": "^",
        "Intermediate": "D",
        "Lower priority": "X",
    }
    unit_classes = [row["Priority class"] for row in priority_class_rows]
    fig, ax = plt.subplots(figsize=(10.0, 6.8))
    for class_name in class_order:
        mask = np.array([value == class_name for value in unit_classes])
        if mask.any():
            ax.scatter(
                pca_unit_scores[mask, 0],
                pca_unit_scores[mask, 1],
                s=58,
                label=class_name,
                color=class_colors[class_name],
                marker=class_markers[class_name],
                alpha=0.85,
                edgecolor="white",
                linewidth=0.5,
            )
    top_label_offsets = {
        int(np.argsort(base_ranks)[0]): (16, 13),
        int(np.argsort(base_ranks)[1]): (18, -15),
        int(np.argsort(base_ranks)[2]): (-28, 13),
        int(np.argsort(base_ranks)[3]): (-36, 20),
        int(np.argsort(base_ranks)[4]): (-42, -15),
    }
    for idx in np.argsort(base_ranks)[:5]:
        ax.annotate(
            str(idx + 1),
            xy=(pca_unit_scores[idx, 0], pca_unit_scores[idx, 1]),
            xytext=top_label_offsets[int(idx)],
            textcoords="offset points",
            fontsize=9,
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6, alpha=0.70),
        )
    ax.set_xlabel(f"PC1 ({explained_variance[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained_variance[1] * 100:.1f}% variance)")
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.01, 1.0), loc="upper left")
    ax.grid(alpha=0.20)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig12_gis_evidence_embedding.png", dpi=500, bbox_inches="tight")
    fig.savefig(FIGURES / "fig12_gis_evidence_embedding.pdf", bbox_inches="tight")
    plt.close(fig)

    environment = [
        "Computational environment",
        f"Python script: {Path(__file__).name}",
        f"NumPy: {np.__version__}",
        f"SciPy: {scipy.__version__}",
        f"Matplotlib: {matplotlib.__version__}",
        "",
        "Important design choices",
        "TOPSIS was recomputed after removing constant sub-criteria.",
        "Main-criterion weights assigned to excluded groups were removed and the remaining main weights were renormalized.",
        "Within each retained main criterion, the main weight was distributed equally across retained sub-criteria in the base model.",
        "Entropy and CRITIC were computed on benefit-cost adjusted min-max normalized retained sub-criteria.",
        "Additional robustness checks include count-adjusted AHP allocation, correlation-cluster composites, single-variable caps, min-max TOPSIS, and SAW.",
    ]
    (SUPP / "computational_environment.txt").write_text("\n".join(environment), encoding="utf-8")

    audit_lines = [
        "Analysis audit",
        f"Raw files copied: {len(raw_files)}",
        f"Decision alternatives: {X_active.shape[0]}",
        "Original sub-criteria: 311",
        f"Retained non-constant sub-criteria: {X_active.shape[1]}",
        f"Consensus AHP matrix size: {matrix.shape[0]} x {matrix.shape[1]}",
        f"Saaty CR for consensus matrix: {cr:.6f}",
        f"Koczkodaj local inconsistency for consensus matrix: {k_index:.6f}",
        f"ABC best run: {int(np.argmin(abc_fit)) + 1}",
        f"MDE best run: {int(np.argmin(mde_fit)) + 1}",
        f"ABC vs MDE Mann-Whitney p: {p_val:.6e}",
        "No original file outside the rebuild directory was modified.",
    ]
    (LOGS / "analysis_audit.txt").write_text("\n".join(audit_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
