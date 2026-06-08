"""Run the full GIS-MCDA analysis pipeline.

Usage
-----
    python run_all.py

Step 1 — Core analysis (``analysis_core.py``)
    Variable screening, AHP / LLSM / LAD-LP / ABC / MDE weight calibration,
    consistency diagnostics, screened TOPSIS, benchmark weighting, reduced-model
    robustness, and structural stress tests.

Step 2 — Uncertainty analysis (``uncertainty_analysis.py``)
    Monte Carlo perturbation of the consensus pairwise matrix (3000 samples per
    noise level) and Best-Worst Method weight reconstruction and comparison.

All outputs (CSV tables, LaTeX fragments, and figures) are written to
``data/processed/``, ``tables/``, and ``figures/``.
"""

from __future__ import annotations

import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    print("=" * 60)
    print("GIS-MCDA Analysis Pipeline")
    print("=" * 60)

    print("\n[1/2] Core screened GIS-MCDA analysis ...")
    runpy.run_path(str(ROOT / "analysis_core.py"), run_name="__main__")

    print("\n[2/2] Judgment-uncertainty analysis (Monte Carlo + BWM) ...")
    runpy.run_path(str(ROOT / "uncertainty_analysis.py"), run_name="__main__")

    print("\nDone.  Outputs in data/processed/, tables/, figures/")


if __name__ == "__main__":
    main()
