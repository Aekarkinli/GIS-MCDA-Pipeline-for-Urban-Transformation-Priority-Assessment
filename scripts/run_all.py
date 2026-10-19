"""Reproduce the full analysis reported in Land 2026, 15, 1445.

https://doi.org/10.3390/land15081445

Run from the project root:

    python scripts/run_all.py

Step 1 recomputes variable screening, AHP/LLSM/LAD-LP/ABC/MDE weight
calibration, consistency diagnostics, screened TOPSIS, benchmark weighting,
empirical rank propagation, leave-one-group-out, and structural robustness.

Step 2 adds the principled judgment-uncertainty analyses: Monte Carlo
perturbation of the consensus pairwise matrix and the Best-Worst Method
comparison.

All processed tables, LaTeX fragments, and figures are written under
``data/processed``, ``tables``, and ``figures``.
"""

from __future__ import annotations

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    print("[1/2] Core screened GIS-MCDA analysis ...")
    runpy.run_path(str(ROOT / "scripts" / "analysis_core.py"), run_name="__main__")
    print("[2/2] Judgment-uncertainty analysis (Monte Carlo + BWM) ...")
    runpy.run_path(str(ROOT / "scripts" / "uncertainty_analysis.py"), run_name="__main__")
    print("Done. Outputs in data/processed, tables, figures.")


if __name__ == "__main__":
    main()
