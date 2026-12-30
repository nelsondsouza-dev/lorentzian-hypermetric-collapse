#!/usr/bin/env python3
"""One-command verifier runner for Tables 2-4 and 6-9 of:
Unbounded Lorentzian Ratios, Gaussian Halfspace Duality, and Low-Dimensional Hypermetric Collapse.

Runs all standalone verification scripts cold under single-threaded BLAS.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

SCRIPTS = [
    (
        "Table 2 (Quantized Gaussian bounds & non-commuting limit blowup)",
        "verify_gaussian_halfspace_duality_exact_single_origin_collapse_and_noncommuting_boundary_limit_dichotomy.py",
    ),
    (
        "Tables 3-4 & Theorem 3.6 (Exact H^2, all-q boundary constants, S^2/S^3 interval-arithmetic certificates)",
        "verify_exact_h2_and_all_q_boundary_constants_spherical_cap_duality_and_dimension_separation.py",
    ),
    (
        "Table 6, Table 9 & Lemma B.3(ii) (Circular wheels, Cut_4..6 DD facets, Orbit 4 symbolic Mobius polynomials)",
        "verify_small_order_facets_orbit4_and_circular_wheels.py",
    ),
    (
        "Tables 7-8 (RKHS log-majorization, det C^(q), and H^3/H^2 boundary hypermetrics)",
        "verify_universal_h3_hypermetric_collapse_and_rkhs_log_majorization.py",
    ),
]


def select_python() -> str:
    """Return a Python executable with mpmath, sympy, scipy, and numpy installed."""
    candidates = [sys.executable]
    mise_root = Path.home() / ".local" / "share" / "mise" / "installs" / "python"
    if mise_root.is_dir():
        for py in sorted(mise_root.glob("*/bin/python3"), reverse=True):
            candidates.append(str(py))
    probe = "import mpmath, sympy, scipy, numpy"
    for cand in candidates:
        try:
            r = subprocess.run([cand, "-c", probe], capture_output=True, timeout=15)
            if r.returncode == 0:
                return cand
        except Exception:
            continue
    raise RuntimeError("No Python interpreter found with mpmath, sympy, scipy, and numpy.")


def main() -> int:
    py_exe = select_python()
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    print(f"Using Python: {py_exe}")
    t0 = time.monotonic()
    for label, script_name in SCRIPTS:
        script_path = HERE / script_name
        if not script_path.exists():
            print(f"FAIL: missing {script_path}")
            return 1
        print(f"\n==> Running {label}\n    script: {script_name}")
        t_start = time.monotonic()
        proc = subprocess.run([py_exe, "-B", str(script_path)], cwd=str(HERE), env=env)
        dt = time.monotonic() - t_start
        if proc.returncode != 0:
            print(f"FAIL: {script_name} exited with {proc.returncode} after {dt:.2f}s")
            return proc.returncode
        print(f"    PASS ({dt:.2f}s)")
    total = time.monotonic() - t0
    print(f"\nALL VERIFIER CHECKS PASSED in {total:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
