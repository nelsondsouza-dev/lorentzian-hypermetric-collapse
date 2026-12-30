# Verifier Bundle — Unbounded Lorentzian Ratios, Gaussian Halfspace Duality, and Low-Dimensional Hypermetric Collapse

This bundle contains standalone, zero-black-box Python/`mpmath`/`sympy`/`scipy` verification scripts reproducing the certified numerical tables and symbolic identities for **Tables 2–4 and 6–9** of the accompanying paper:

| Script | Paper Coverage |
| --- | --- |
| `verify_gaussian_halfspace_duality_exact_single_origin_collapse_and_noncommuting_boundary_limit_dichotomy.py` | **Table 2** (`tab:quantized-gaussian`), Theorems 3.1 ($q=1$ collapse, quantized $T_q^*$, Mills–Euler law), 3.3, and 4.7 ($\Omega(\log/\log\log\log)$ blowup). |
| `verify_exact_h2_and_all_q_boundary_constants_spherical_cap_duality_and_dimension_separation.py` | **Tables 3 & 4** (`tab:exact-q`, `tab:s2-s3-certs`), Theorems 3.4 ($\Fbdry(\HH^2)$), 3.5 ($\Fbdry(q)$ for $q=1\dots 7$ and $O(q^{-1/2})$ rate), and 3.6 ($S^2$/$S^3$ 25-digit interval-arithmetic continuum certificates and dimension separation). |
| `verify_small_order_facets_orbit4_and_circular_wheels.py` | **Tables 6 & 9** (`tab:circular-wheels`, `tab:cut-facets`), Theorem 5.1 (odd circular wheels peaking at $M=7$, $n=9$, cut checks for $M=5,7,9$, derivative and hub-separation bounds), and Appendix B Lemma B.3(ii) (`lem:orbit3-4(ii)`, exact SymPy $Q_1(t), Q_2(t)$, rational endpoint bounds, and $\HH^4$ witness). |
| `verify_universal_h3_hypermetric_collapse_and_rkhs_log_majorization.py` | **Tables 7 & 8** (`tab:rkhs-cert`, `tab:h3-boundary-mult`), Proposition 6.3, Theorem 6.4, Corollaries 6.5–6.6, Proposition 6.7, and Theorem 6.8 (60-digit RKHS log-majorization and $\partial\HH^3$/$\partial\HH^2$ boundary hypermetric collapse). |

## Requirements

- Python 3.10+ with `mpmath`, `sympy`, `scipy`, and `numpy`.

## One-Command Cold Verification

Run from inside `verifier_bundle/` with light CPU and single-threaded BLAS:

```bash
nice -n 10 python3 -B verify_all.py
```

`verify_all.py` enforces single-threaded BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`), runs all four scripts cold, writes JSON certificates under `results/`, and exits `0` only if every symbolic and high-precision check passes. Integrity checksums for all bundle scripts are recorded in `SHA256SUMS.txt` (`sha256sum -c SHA256SUMS.txt`).
