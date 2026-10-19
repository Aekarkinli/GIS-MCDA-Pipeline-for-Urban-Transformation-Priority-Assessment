"""Principled judgment-uncertainty analysis for the screened GIS-MCDA workflow.

This module complements ``analysis_core.py`` with two additions: (a) a
principled robustness check that varies the expert judgments rather than only
re-running an optimiser, and (b) a comparison with the Best-Worst Method derived
from the same expert evidence (Section 5.5 and Table 8 of the published article,
Land 2026, 15, 1445, https://doi.org/10.3390/land15081445).

It imports the shared building blocks from ``analysis_core`` so the screened
decision matrix, criterion directions, and TOPSIS routine are identical to the
main analysis. Nothing here re-runs the main pipeline; importing the core module
only exposes its functions.

Two analyses are produced.

1. Monte Carlo perturbation of the consensus pairwise comparison matrix.
   Each upper-triangular judgment is multiplied by a lognormal factor,
   ``a'_ij = a_ij * exp(sigma * eps)``, with ``eps ~ N(0,1)`` and the reciprocal
   entry updated accordingly. This is the multiplicative error model under which
   the row geometric mean (logarithmic least squares) is the maximum-likelihood
   priority estimator (Crawford and Williams, 1985), so the geometric-mean
   weights are recomputed for every perturbed matrix and propagated through the
   screened TOPSIS model. Increasing ``sigma`` represents increasing
   expert-judgment noise measured on the natural-log scale of the Saaty ratios.

2. Best-Worst Method weights reconstructed from the best and worst reference
   comparisons embedded in the consensus matrix (Rezaei, 2015, 2016), solved with
   the linear BWM program, and propagated through the same screened TOPSIS model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.io as sio
from scipy.optimize import linprog
from scipy.stats import spearmanr, kendalltau

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import analysis_core as core

RNG = np.random.default_rng(20260607)
SIGMA_LEVELS = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
N_SAMPLES = 3000
REFERENCE_SIGMA = 0.30


def load_base_objects():
    mat_data = sio.loadmat(core.RAW / "Donusum_Oncesi_Veri.mat", squeeze_me=False)
    X_active, directions, active_group_index, active_sub_index, group_rows = core.build_active_matrix(mat_data)
    active_counts = np.array([row["Active sub-criteria"] for row in group_rows], dtype=int)

    ahp_npz = np.load(core.RAW / "ahp_PID1_Robust_raw_arrays.npz", allow_pickle=True)
    matrix = np.asarray(ahp_npz["matrix"], dtype=float)
    npz_criteria = [core.NPZ_TO_MANUSCRIPT[str(x)] for x in ahp_npz["criteria"]]
    manuscript_order = [label for _, label in core.GROUPS]
    npz_to_order = [npz_criteria.index(label) for label in manuscript_order]

    w_ahp = np.asarray(ahp_npz["w_cl"], dtype=float)[npz_to_order]
    _, base_sub_weights = core.normalize_group_weights_for_active(w_ahp, active_counts)
    base_scores, base_ranks = core.topsis(X_active, base_sub_weights, directions)

    return {
        "X_active": X_active,
        "directions": directions,
        "active_counts": active_counts,
        "matrix": matrix,
        "npz_to_order": npz_to_order,
        "manuscript_order": manuscript_order,
        "w_ahp": w_ahp,
        "w_ahp_matrix_order": np.asarray(ahp_npz["w_cl"], dtype=float),
        "base_scores": base_scores,
        "base_ranks": base_ranks,
    }


def ranks_for_matrix_order_weights(weights_matrix_order, obj):
    weights = np.asarray(weights_matrix_order, dtype=float)[obj["npz_to_order"]]
    _, sub_weights = core.normalize_group_weights_for_active(weights, obj["active_counts"])
    scores, ranks = core.topsis(obj["X_active"], sub_weights, obj["directions"])
    return scores, ranks


def eigvec_weights(matrix):
    """Principal-eigenvector (classical AHP) weights, normalised to sum one.

    Using the same priority estimator for the base ranking and for every
    perturbed matrix makes the sigma = 0 row reproduce the base AHP-TOPSIS
    ranking exactly.
    """
    vals, vecs = np.linalg.eig(matrix)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    return w / w.sum()


def perturb_matrix(matrix, sigma):
    n = matrix.shape[0]
    out = matrix.copy()
    if sigma <= 0:
        return out
    noise = RNG.normal(0.0, sigma, size=(n, n))
    for i in range(n):
        for j in range(i + 1, n):
            factor = np.exp(noise[i, j])
            out[i, j] = matrix[i, j] * factor
            out[j, i] = 1.0 / out[i, j]
    return out


def monte_carlo_stability(obj):
    base_ranks = obj["base_ranks"]
    base_top5 = set(np.argsort(base_ranks)[:5].tolist())
    base_top10 = set(np.argsort(base_ranks)[:10].tolist())
    n_units = obj["X_active"].shape[0]

    summary_rows = []
    reference_rank_samples = None
    for sigma in SIGMA_LEVELS:
        spearman_vals = np.empty(N_SAMPLES)
        kendall_vals = np.empty(N_SAMPLES)
        top5_keep = np.empty(N_SAMPLES)
        top10_keep = np.empty(N_SAMPLES)
        exact_top5 = 0
        rank_samples = np.empty((N_SAMPLES, n_units), dtype=int)
        for s in range(N_SAMPLES):
            pert = perturb_matrix(obj["matrix"], sigma)
            w = eigvec_weights(pert)
            _, ranks = ranks_for_matrix_order_weights(w, obj)
            rank_samples[s] = ranks
            spearman_vals[s] = spearmanr(base_ranks, ranks).statistic
            kendall_vals[s] = kendalltau(base_ranks, ranks).statistic
            pert_top5 = set(np.argsort(ranks)[:5].tolist())
            pert_top10 = set(np.argsort(ranks)[:10].tolist())
            top5_keep[s] = len(base_top5 & pert_top5)
            top10_keep[s] = len(base_top10 & pert_top10)
            if pert_top5 == base_top5:
                exact_top5 += 1
        summary_rows.append(
            {
                "Sigma": f"{sigma:.2f}",
                "Mean Spearman": f"{np.mean(spearman_vals):.4f}",
                "Mean Kendall": f"{np.mean(kendall_vals):.4f}",
                "Top-5 retained": f"{np.mean(top5_keep):.2f}",
                "Top-10 retained": f"{np.mean(top10_keep):.2f}",
                "Exact top-5 preserved": f"{exact_top5 / N_SAMPLES:.3f}",
            }
        )
        if abs(sigma - REFERENCE_SIGMA) < 1e-9:
            reference_rank_samples = rank_samples
    return summary_rows, reference_rank_samples


def unit_stability(obj, reference_rank_samples):
    base_ranks = obj["base_ranks"]
    top_units = np.argsort(base_ranks)[:15]
    rows = []
    for idx in top_units:
        col = reference_rank_samples[:, idx]
        rows.append(
            {
                "Unit": int(idx + 1),
                "Base rank": int(base_ranks[idx]),
                "MC median rank": f"{np.median(col):.1f}",
                "MC rank P5": int(np.percentile(col, 5)),
                "MC rank P95": int(np.percentile(col, 95)),
                "Top-10 frequency": f"{np.mean(col <= 10):.3f}",
            }
        )
    return rows, top_units


def linear_bwm_weights(matrix, manuscript_order, reference_weights):
    """Reconstruct linear-BWM weights from the consensus matrix.

    The best and worst criteria are taken as the highest- and lowest-weight
    criteria in the consensus AHP solution, so the reference comparisons match
    the criterion importance reported in the main analysis. The best-to-others
    and others-to-worst reference vectors are the corresponding row and column of
    the consensus matrix, and the linear BWM program of Rezaei (2016) is solved.
    """
    n = matrix.shape[0]
    best = int(np.argmax(reference_weights))
    worst = int(np.argmin(reference_weights))
    a_best = matrix[best, :]  # best-to-others
    a_worst = matrix[:, worst]  # others-to-worst

    # Variables: w_1..w_n, xi  (xi is the last variable)
    c = np.zeros(n + 1)
    c[-1] = 1.0
    a_ub = []
    b_ub = []
    for j in range(n):
        if j == best:
            continue
        # |w_best - a_best_j * w_j| <= xi
        row = np.zeros(n + 1)
        row[best] += 1.0
        row[j] -= a_best[j]
        row[-1] = -1.0
        a_ub.append(row.copy())
        b_ub.append(0.0)
        row = np.zeros(n + 1)
        row[best] -= 1.0
        row[j] += a_best[j]
        row[-1] = -1.0
        a_ub.append(row.copy())
        b_ub.append(0.0)
    for j in range(n):
        if j == worst:
            continue
        # |w_j - a_worst_j * w_worst| <= xi
        row = np.zeros(n + 1)
        row[j] += 1.0
        row[worst] -= a_worst[j]
        row[-1] = -1.0
        a_ub.append(row.copy())
        b_ub.append(0.0)
        row = np.zeros(n + 1)
        row[j] -= 1.0
        row[worst] += a_worst[j]
        row[-1] = -1.0
        a_ub.append(row.copy())
        b_ub.append(0.0)
    a_eq = np.zeros((1, n + 1))
    a_eq[0, :n] = 1.0
    bounds = [(0.0, None)] * n + [(0.0, None)]
    res = linprog(c, A_ub=np.asarray(a_ub), b_ub=np.asarray(b_ub), A_eq=a_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError("Linear BWM LP failed")
    w = res.x[:n]
    w = w / w.sum()
    xi = res.x[-1]
    # Consistency ratio of BWM uses the best-to-worst value a_BW and Rezaei's CI table.
    a_bw = matrix[best, worst]
    ci_table = {1: 0.0, 2: 0.44, 3: 1.0, 4: 1.63, 5: 2.30, 6: 3.0, 7: 3.73, 8: 4.47, 9: 5.23}
    a_bw_round = int(min(9, max(1, round(a_bw))))
    cr_bwm = xi / ci_table[a_bw_round] if ci_table[a_bw_round] > 0 else 0.0
    return w, best, worst, xi, cr_bwm, manuscript_order[best], manuscript_order[worst]


def main():
    obj = load_base_objects()

    # --- Monte Carlo perturbation ---
    summary_rows, reference_rank_samples = monte_carlo_stability(obj)
    core.write_csv(
        core.PROCESSED / "monte_carlo_rank_stability.csv",
        summary_rows,
        ["Sigma", "Mean Spearman", "Mean Kendall", "Top-5 retained", "Top-10 retained", "Exact top-5 preserved"],
    )
    core.write_latex_table(
        core.TABLES / "table_monte_carlo_stability.tex",
        summary_rows,
        [
            ("Sigma", "$\\sigma$"),
            ("Mean Spearman", "Mean $\\rho$"),
            ("Top-5 retained", "Top-5 kept"),
            ("Top-10 retained", "Top-10 kept"),
            ("Exact top-5 preserved", "P(top-5 exact)"),
        ],
        "Monte Carlo robustness of the screened AHP-TOPSIS ranking under lognormal perturbation of the consensus pairwise judgments. Each row aggregates 3000 perturbed matrices; $\\sigma$ is the standard deviation of the multiplicative judgment noise on the natural-log scale.",
        "tab:monte_carlo",
        align="lrrrr",
    )

    unit_rows, top_units = unit_stability(obj, reference_rank_samples)
    core.write_csv(
        core.PROCESSED / "monte_carlo_unit_stability.csv",
        unit_rows,
        ["Unit", "Base rank", "MC median rank", "MC rank P5", "MC rank P95", "Top-10 frequency"],
    )
    core.write_latex_table(
        core.TABLES / "table_monte_carlo_units.tex",
        unit_rows[:12],
        [
            ("Unit", "Unit"),
            ("Base rank", "Base rank"),
            ("MC median rank", "Median"),
            ("MC rank P5", "P5"),
            ("MC rank P95", "P95"),
            ("Top-10 frequency", "Top-10 freq."),
        ],
        f"Monte Carlo rank intervals for the highest-priority units at the reference perturbation level $\\sigma={REFERENCE_SIGMA:.2f}$ (3000 perturbed matrices).",
        "tab:monte_carlo_units",
        align="lrrrrr",
    )

    # --- BWM comparison ---
    w_bwm_matrix_order, best, worst, xi, cr_bwm, best_label, worst_label = linear_bwm_weights(
        obj["matrix"], _npz_labels(obj), obj["w_ahp_matrix_order"]
    )
    _, bwm_ranks = ranks_for_matrix_order_weights(w_bwm_matrix_order, obj)
    base_ranks = obj["base_ranks"]
    bwm_top10 = set(np.argsort(bwm_ranks)[:10].tolist())
    base_top10 = set(np.argsort(base_ranks)[:10].tolist())
    bwm_rows = [
        {"Metric": "Best criterion", "Value": best_label},
        {"Metric": "Worst criterion", "Value": worst_label},
        {"Metric": "BWM ksi*", "Value": f"{xi:.4f}"},
        {"Metric": "BWM consistency ratio", "Value": f"{cr_bwm:.4f}"},
        {"Metric": "Spearman TOPSIS vs AHP", "Value": f"{spearmanr(base_ranks, bwm_ranks).statistic:.4f}"},
        {"Metric": "Kendall TOPSIS vs AHP", "Value": f"{kendalltau(base_ranks, bwm_ranks).statistic:.4f}"},
        {"Metric": "Top-10 overlap with AHP", "Value": f"{len(base_top10 & bwm_top10)}/10"},
    ]
    core.write_csv(core.PROCESSED / "bwm_comparison.csv", bwm_rows, ["Metric", "Value"])
    core.write_latex_table(
        core.TABLES / "table_bwm_comparison.tex",
        bwm_rows,
        [("Metric", "BWM diagnostic"), ("Value", "Value")],
        "Best-Worst Method weights reconstructed from the best and worst reference comparisons of the consensus matrix, and the agreement of the resulting TOPSIS ranking with the screened AHP-TOPSIS ranking.",
        "tab:bwm",
        align="lr",
    )

    bwm_weight_rows = []
    w_geom = core.llsm_weights(obj["matrix"])
    npz_labels = _npz_labels(obj)
    order = np.argsort(-w_geom)
    for i in order:
        bwm_weight_rows.append(
            {
                "Criterion": npz_labels[i],
                "AHP geometric weight": f"{w_geom[i]:.4f}",
                "BWM weight": f"{w_bwm_matrix_order[i]:.4f}",
            }
        )
    core.write_csv(
        core.PROCESSED / "bwm_weights.csv",
        bwm_weight_rows,
        ["Criterion", "AHP geometric weight", "BWM weight"],
    )

    # --- Figure: Monte Carlo stability curve and per-unit rank intervals ---
    make_uncertainty_figure(obj, summary_rows, reference_rank_samples, top_units)

    print("Monte Carlo + BWM analysis complete.")
    print(f"BWM best={best_label} worst={worst_label} xi={xi:.4f} CR={cr_bwm:.4f}")
    print("Stability summary:")
    for row in summary_rows:
        print("  ", row)


def _npz_labels(obj):
    # Manuscript labels in matrix (npz) order. npz_to_order[manuscript_pos] gives
    # the matrix column of that criterion, so place each manuscript label at its
    # matrix position.
    manuscript_order = obj["manuscript_order"]
    npz_to_order = obj["npz_to_order"]
    labels = [None] * len(manuscript_order)
    for manuscript_pos, matrix_pos in enumerate(npz_to_order):
        labels[matrix_pos] = manuscript_order[manuscript_pos]
    return labels


def make_uncertainty_figure(obj, summary_rows, reference_rank_samples, top_units):
    sigmas = np.array([float(r["Sigma"]) for r in summary_rows])
    top5 = np.array([float(r["Top-5 retained"]) for r in summary_rows])
    top10 = np.array([float(r["Top-10 retained"]) for r in summary_rows])
    exact5 = np.array([float(r["Exact top-5 preserved"]) for r in summary_rows])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.plot(sigmas, top5 / 5.0, "-o", color="#2a6f97", label="Top-5 set retained")
    ax.plot(sigmas, top10 / 10.0, "-s", color="#52796f", label="Top-10 set retained")
    ax.plot(sigmas, exact5, "-^", color="#c44536", label="Exact top-5 preserved")
    ax.set_xlabel("Judgment-noise standard deviation $\\sigma$ (log scale)")
    ax.set_ylabel("Fraction retained / preserved")
    ax.set_ylim(0, 1.03)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    core_add_panel_label(ax, "A")

    ax = axes[1]
    units = [int(i + 1) for i in top_units[:12]]
    data = [reference_rank_samples[:, i] for i in top_units[:12]]
    bp = ax.boxplot(data, vert=True, patch_artist=True, showfliers=False, widths=0.6)
    for patch in bp["boxes"]:
        patch.set_facecolor("#cfe0e6")
        patch.set_edgecolor("#2a6f97")
    for whisk in bp["whiskers"]:
        whisk.set_color("#5b7d88")
    for med in bp["medians"]:
        med.set_color("#c44536")
    ax.axhline(10.5, color="#444444", linestyle="--", linewidth=1.0)
    ax.set_xticklabels([str(u) for u in units], fontsize=8.5)
    ax.set_xlabel("Independent unit (ordered by base rank)")
    ax.set_ylabel(f"TOPSIS rank under perturbation ($\\sigma={REFERENCE_SIGMA:.2f}$)")
    ax.invert_yaxis()
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    core_add_panel_label(ax, "B")

    fig.tight_layout()
    fig.savefig(core.FIGURES / "fig10_judgment_uncertainty.png", dpi=500, bbox_inches="tight")
    fig.savefig(core.FIGURES / "fig10_judgment_uncertainty.pdf", bbox_inches="tight")
    plt.close(fig)


def core_add_panel_label(ax, label):
    ax.text(-0.08, 1.04, label, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="left")


if __name__ == "__main__":
    main()
