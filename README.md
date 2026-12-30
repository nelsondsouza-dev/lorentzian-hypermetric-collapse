# Unbounded Lorentzian Ratios, Gaussian Halfspace Duality, and Low-Dimensional Hypermetric Collapse

Preprint PDF, LaTeX sources, and standalone Python verification bundle for **Unbounded Lorentzian Ratios, Gaussian Halfspace Duality, and Low-Dimensional Hypermetric Collapse** by Nelson Dsouza.

## Summary

- **Negative resolution of Footnote 3 of Huang, Huh, Soskin, and Wang ([arXiv:2510.25030](https://arxiv.org/abs/2510.25030)):** Working in hyperbolic space via $O^+(1, d)$ isometries, I show unconditionally that $\sup F_P(\beta) = +\infty$ across orders, even when the negative-edge graph is bipartite (at rates $\Omega(\log r / \log\log\log r)$ and $\Omega(\sqrt{\log r / \log\log\log r})$ in rank $r$), while negative-type ratios collapse to at most $1$.
- **Gaussian halfspace duality and exact boundary constants:** $F_{\mathrm{bdry}}(1) = 2$, $F_{\mathrm{bdry}}(\mathbb{H}^2) = \frac{1}{4} e^{8G/\pi}$, exact finite-$q$ formulas for all $q \ge 2$ with $F_{\mathrm{bdry}}(q) = e^{\pi/2}(1 - \frac{\pi^{3/2}}{2\sqrt{q}} + O(q^{-1}))$, and strict consecutive-dimension separation via 25-digit interval-arithmetic rational cap certificates on $S^2$ and $S^3$.
- **Odd circular wheels and low-dimensional hypermetric collapse:** An infinite family of odd circular wheels $CW_{M+2,2}^1$ peaking uniquely at $M = 7$ ($n = 9$), self-contained geometric proofs for $n \le 6$ complementing Tang and Wang ([arXiv:2612.38194](https://arxiv.org/abs/2612.38194)), and RKHS log-majorization proving all-$q$ boundary hypermetric collapse in $\mathbb{H}^3$ and $\mathbb{H}^2$ (lifting to interior collapse for mixed visual-Poisson kernels $(P, Q_k)$).

## Quick Verification

Requires Python 3.10+ with `mpmath`, `sympy`, `scipy`, and `numpy`:

```bash
cd verifier_bundle
sha256sum -c SHA256SUMS.txt
nice -n 10 python3 -B verify_all.py
```

`verify_all.py` runs all four standalone scripts cold under single-threaded BLAS (~34 seconds total), reproducing Table 2, Tables 3-4 and Theorem 3.6 interval-arithmetic certificates, Table 6, Table 9 exact rational Double Description facets and Lemma B.3(ii) symbolic Mobius polynomials, and Tables 7-8 (60-digit RKHS and $\partial\mathbb{H}^3$ checks).

## Repository Layout

- `lorentzian_hypermetric_collapse.pdf`: compiled 48-page preprint.
- `paper/`: LaTeX sources (`main.tex`, `sections/*.tex`, `fig1_hyperbolic_geometry_and_wheels.pdf`, `prior_art_sweep.json`).
- `verifier_bundle/`: `verify_all.py`, the four standalone `verify_*.py` scripts, `README.md`, and `SHA256SUMS.txt`.

## License

MIT. See [LICENSE](LICENSE).
