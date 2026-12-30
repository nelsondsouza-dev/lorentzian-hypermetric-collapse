#!/usr/bin/env python3
"""Standalone verifier for Appendix B (Table 9, Lemma B.3(ii)) and Section 5 (Table 6):
- Exact rational Double Description enumeration of Cut_4, Cut_5, Cut_6 facets (Table 9).
- Exact SymPy Mobius polynomials Q_1(t), Q_2(t), exact rational endpoint checks, and
  50-dps H^4 witness for Orbit 4 (Lemma B.3(ii)).
- Exact cut-cone checks for CW_{M+2,2}^1 (M = 5, 7, 9), 50-dps Table 6 g(M) and R = 10
  witnesses, derivative monotonicity bounds, and hub-separation constants (Theorem 5.1).
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import sympy as sp

mp.mp.dps = 50


def _dd_extreme_rays(ineqs: list[list[int]], dim: int) -> list[list[Fraction]]:
    """Exact rational Double Description for pointed cone {x : a.x <= 0}."""
    basis_idx: list[int] = []
    mat: list[list[int]] = []
    for idx, row in enumerate(ineqs):
        aug = [r[:] for r in mat] + [row[:]]
        tmp = [[Fraction(v) for v in r] for r in aug]
        rk = 0
        for c in range(dim):
            piv = None
            for r in range(rk, len(tmp)):
                if tmp[r][c] != 0:
                    piv = r
                    break
            if piv is None:
                continue
            tmp[rk], tmp[piv] = tmp[piv], tmp[rk]
            pv = tmp[rk][c]
            for r in range(rk + 1, len(tmp)):
                if tmp[r][c] != 0:
                    fac = tmp[r][c] / pv
                    for j in range(c, dim):
                        tmp[r][j] -= fac * tmp[rk][j]
            rk += 1
        if rk > len(mat):
            mat.append(row[:])
            basis_idx.append(idx)
            if len(mat) == dim:
                break
    assert len(mat) == dim

    a_mat = [[Fraction(v) for v in r] for r in mat]
    inv_mat = [[Fraction(1 if i == j else 0) for j in range(dim)] for i in range(dim)]
    for c in range(dim):
        piv = next(r for r in range(c, dim) if a_mat[r][c] != 0)
        a_mat[c], a_mat[piv] = a_mat[piv], a_mat[c]
        inv_mat[c], inv_mat[piv] = inv_mat[piv], inv_mat[c]
        pv = a_mat[c][c]
        for j in range(dim):
            a_mat[c][j] /= pv
            inv_mat[c][j] /= pv
        for r in range(dim):
            if r != c and a_mat[r][c] != 0:
                fac = a_mat[r][c]
                for j in range(dim):
                    a_mat[r][j] -= fac * a_mat[c][j]
                    inv_mat[r][j] -= fac * inv_mat[c][j]

    rays = [
        ([-inv_mat[i][j] for i in range(dim)], frozenset(k for k in range(dim) if k != j))
        for j in range(dim)
    ]
    used = set(basis_idx)
    cur_id = dim
    for idx in range(len(ineqs)):
        if idx in used:
            continue
        a = ineqs[idx]
        neg, zero, pos = [], [], []
        for vec, zset in rays:
            val = sum(a[k] * vec[k] for k in range(dim))
            if val < 0:
                neg.append((vec, zset))
            elif val == 0:
                zero.append((vec, zset | {cur_id}))
            else:
                pos.append((vec, zset, val))
        new_rays = neg + zero
        for r_neg, z_neg in neg:
            v_neg = -sum(a[k] * r_neg[k] for k in range(dim))
            for r_pos, z_pos, v_pos in pos:
                inter = z_neg & z_pos
                if len(inter) < dim - 2:
                    continue
                if any(
                    zset is not z_neg and zset is not z_pos and inter.issubset(zset)
                    for _, zset in rays
                ):
                    continue
                comb = [v_pos * r_neg[k] + v_neg * r_pos[k] for k in range(dim)]
                nz = next(abs(x) for x in comb if x != 0)
                comb = [x / nz for x in comb]
                new_rays.append((comb, inter | {cur_id}))
        rays = new_rays
        cur_id += 1
    return [vec for vec, _ in rays]


def _classify_hypermetric_ray(ray: list[Fraction], n: int) -> tuple[tuple[int, ...], int]:
    """Identify the hypermetric vector b (up to integer scaling) generating a Cut_n^* extreme ray."""
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    # Check against all candidate S_n orbits for n <= 6:
    # W=1: (1,1,0,...,0,-1); W=2: (1,1,1,0,...,-1,-1); W=4 O3: (2,1,1,-1,-1,-1); W=4 O4: (1,1,1,1,-1,-2)
    import itertools

    orbit_seeds = [(1, 1) + (0,) * (n - 3) + (-1,)]
    if n >= 5:
        orbit_seeds.append((1, 1, 1) + (0,) * (n - 5) + (-1, -1))
    if n == 6:
        orbit_seeds.append((2, 1, 1, -1, -1, -1))
        orbit_seeds.append((1, 1, 1, 1, -1, -2))
    for seed in orbit_seeds:
        for perm in set(itertools.permutations(seed)):
            vec = [perm[i] * perm[j] for (i, j) in edges]
            nz_idx = next(k for k, v in enumerate(vec) if v != 0)
            scale = ray[nz_idx] / Fraction(vec[nz_idx])
            if scale > 0 and all(ray[k] == scale * vec[k] for k in range(len(edges))):
                w_val = (sum(b * b for b in seed) - 1) // 2
                return seed, w_val
    raise AssertionError(f"Unclassified extreme ray for n={n}: {ray}")


def verify_table6_cut_facets() -> dict:
    """Exact rational Double Description verification of Table 6 (Cut_4, Cut_5, Cut_6)."""
    summary = {}
    expected_counts = {
        4: {((1, 1, 0, -1), 1): 12},
        5: {((1, 1, 0, 0, -1), 1): 30, ((1, 1, 1, -1, -1), 2): 10},
        6: {
            ((1, 1, 0, 0, 0, -1), 1): 60,
            ((1, 1, 1, 0, -1, -1), 2): 60,
            ((2, 1, 1, -1, -1, -1), 4): 60,
            ((1, 1, 1, 1, -1, -2), 4): 30,
        },
    }
    for n in (4, 5, 6):
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
        cuts = []
        for mask in range(1, 1 << (n - 1)):
            s_set = {i + 1 for i in range(n - 1) if (mask >> i) & 1}
            cuts.append([1 if (i in s_set) != (j in s_set) else 0 for (i, j) in edges])
        rays = _dd_extreme_rays(cuts, len(edges))
        for ray in rays:
            assert all(sum(c[k] * ray[k] for k in range(len(edges))) <= 0 for c in cuts)
        counts: dict[tuple[tuple[int, ...], int], int] = {}
        for ray in rays:
            key = _classify_hypermetric_ray(ray, n)
            counts[key] = counts.get(key, 0) + 1
        assert counts == expected_counts[n], f"n={n}: got {counts}, expected {expected_counts[n]}"
        summary[f"Cut_{n}"] = {
            "dim": len(edges),
            "nonzero_cuts": len(cuts),
            "total_facets": len(rays),
            "orbits": {f"{list(k[0])}_W{k[1]}": v for k, v in counts.items()},
        }
    return summary


def verify_orbit4_mobius_and_witness() -> dict:
    """Verify Lemma B.3(ii) / former Lemma 5.3(ii): Q_1(t), Q_2(t), exact endpoints, H^4 witness."""
    s, t = sp.symbols("s t", positive=True)
    f1 = (
        3 * sp.log(1 - sp.Rational(4, 3) * s)
        - 5 * sp.log(1 - s)
        + 3 * (1 - s) * sp.log(1 - sp.Rational(2, 3) * s)
        - (1 - s) * sp.log(1 - s)
        + s * sp.log(s * (3 - s) / 2)
    )
    f1_dd = sp.together(sp.diff(f1, s, 2))
    denom1 = s * (3 - s) ** 2 * (1 - s) ** 2 * (3 - 2 * s) ** 2 * (3 - 4 * s) ** 2
    p1 = sp.simplify(f1_dd * denom1)
    q1 = sp.simplify(((4 * (1 + t)) ** 6) * p1.subs(s, sp.Rational(1, 4) / (1 + t)))
    expected_q1 = (
        2985984 * t**6
        + 13436928 * t**5
        + 24468480 * t**4
        + 22868352 * t**3
        + 11379888 * t**2
        + 2764080 * t
        + 234704
    )
    assert sp.simplify(q1 - expected_q1) == 0

    f2 = (
        sp.log(sp.Rational(4096, 3125))
        + 3 * (1 - s) * sp.log(1 - sp.Rational(2, 3) * s)
        - (1 - s) * sp.log(1 - s)
        + s * sp.log(s * (3 - s) / 2)
    )
    f2_dd = sp.together(sp.diff(f2, s, 2))
    denom2 = s * (3 - s) ** 2 * (1 - s) * (3 - 2 * s) ** 2
    p2 = sp.simplify(f2_dd * denom2)
    q2 = sp.simplify(((4 * (1 + t)) ** 4) * p2.subs(s, (1 + 3 * t) / (4 * (1 + t))))
    expected_q2 = 1620 * t**4 + 13176 * t**3 + 32832 * t**2 + 33096 * t + 11948
    assert sp.simplify(q2 - expected_q2) == 0

    # Exact rational endpoint checks: exp(4 * f)
    e4_f1_quarter = sp.simplify(sp.exp(4 * f1.subs(s, sp.Rational(1, 4))))
    e4_f2_quarter = sp.simplify(sp.exp(4 * f2.subs(s, sp.Rational(1, 4))))
    e4_f2_three_q = sp.simplify(sp.exp(4 * f2.subs(s, sp.Rational(3, 4))))
    assert Fraction(int(e4_f1_quarter.p), int(e4_f1_quarter.q)) == Fraction(377957122048000000000, 984770902183611232881) < 1
    assert Fraction(int(e4_f2_quarter.p), int(e4_f2_quarter.q)) == Fraction(12094627905536, 25949267578125) < 1
    assert Fraction(int(e4_f2_three_q.p), int(e4_f2_three_q.q)) == Fraction(84537841287168, 95367431640625) < 1

    # 50-dps H^4 witness for Orbit 4: b = (1, 1, 1, 1, -2, -1)
    h_big = mp.mpf(10) ** 3
    r_big = mp.mpf(10) ** 6
    eps = mp.mpf(10) ** (-6)
    pts = [
        (mp.mpf(1), mp.mpf(0), mp.mpf(0), eps),
        (mp.mpf(-0.5), mp.sqrt(3) / 2, mp.mpf(0), eps),
        (mp.mpf(-0.5), -mp.sqrt(3) / 2, mp.mpf(0), eps),
        (mp.mpf(0), mp.mpf(0), r_big, eps),
        (mp.mpf(0), mp.mpf(0), mp.mpf(0), mp.mpf(1)),
        (mp.mpf(0), mp.mpf(0), mp.mpf(0), h_big),
    ]

    def p_uhs(a, b_pt):
        d2 = (a[0] - b_pt[0]) ** 2 + (a[1] - b_pt[1]) ** 2 + (a[2] - b_pt[2]) ** 2 + a[3] ** 2 + b_pt[3] ** 2
        return d2 / (2 * a[3] * b_pt[3])

    num = (p_uhs(pts[4], pts[5]) ** 2) * mp.fprod(p_uhs(pts[i], pts[j]) for i in range(4) for j in range(i + 1, 4))
    den = mp.fprod((p_uhs(pts[i], pts[4]) ** 2) * p_uhs(pts[i], pts[5]) for i in range(4))
    f_obs = (num / den) ** mp.mpf("0.25")
    f_lim = mp.mpf(27) ** mp.mpf("0.25") / mp.sqrt(2)
    assert abs(f_obs - mp.mpf("1.6118540918")) < mp.mpf("1e-9")
    assert f_obs < f_lim < 2

    return {
        "Q1_Q2_symbolic_match": True,
        "exp_4f1_1_4": f"{e4_f1_quarter.p}/{e4_f1_quarter.q}",
        "exp_4f2_1_4": f"{e4_f2_quarter.p}/{e4_f2_quarter.q}",
        "exp_4f2_3_4": f"{e4_f2_three_q.p}/{e4_f2_three_q.q}",
        "H4_witness_F": mp.nstr(f_obs, 12),
        "orbit4_sharp_limit": mp.nstr(f_lim, 20),
    }


def verify_table7_circular_wheels() -> dict:
    """Verify Table 7 & Theorem 5.1: cut-cone validity, 50-dps g(M), R=10 witnesses, derivatives."""
    cut_checks = {}
    for m_odd, exp_tight in [(5, 20), (7, 42), (9, 93)]:
        n = m_odd + 2
        a_idx, b_idx = m_odd, m_odd + 1
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
        beta = {}
        for k in range(m_odd):
            e_cyc = tuple(sorted((k, (k + 1) % m_odd)))
            beta[e_cyc] = 1
            beta[(k, a_idx)] = -1
            beta[(k, b_idx)] = -1
        beta[(a_idx, b_idx)] = 1
        tight = 0
        nonzero = 0
        for mask in range(1, (1 << n) - 1):
            if (mask & 1) == 1:
                continue  # break complement symmetry
            nonzero += 1
            s_set = {i for i in range(n) if (mask >> i) & 1}
            val = sum(w for (i, j), w in beta.items() if (i in s_set) != (j in s_set))
            assert val <= 0
            if val == 0:
                tight += 1
        assert tight == exp_tight
        cut_checks[f"M={m_odd}"] = {"nonzero_cuts": nonzero, "tight_cuts": tight}

    # Table 7: g(M) and R=10 witness in H^2
    tanh10_sq = mp.tanh(10) ** 2
    rows = []
    for m_odd in [5, 7, 9, 11, 13]:
        g_m = (1 + mp.cos(mp.pi / m_odd)) ** (mp.mpf(m_odd) / (m_odd - 1))
        w_10 = (1 + tanh10_sq * mp.cos(mp.pi / m_odd)) ** (mp.mpf(m_odd) / (m_odd - 1))
        rows.append({
            "M": m_odd,
            "n": m_odd + 2,
            "W": m_odd - 1,
            "g_M_20d": mp.nstr(g_m, 20),
            "R10_witness_10d": mp.nstr(w_10, 10),
        })
    assert rows[0]["g_M_20d"] < rows[1]["g_M_20d"] > rows[2]["g_M_20d"]

    # Derivative monotonicity check on (0, pi/14]
    x_end = mp.pi / 14
    phi_p_end = (1 - x_end / mp.pi) / (mp.cos(x_end) ** 2) - mp.tan(x_end) / mp.pi
    assert phi_p_end > mp.mpf("0.85591927")
    h7_scaled = -mp.log(2) + mp.pi * (1 - mp.mpf(1) / 14) * mp.tan(x_end)
    assert h7_scaled < mp.mpf("-0.02731687")

    # Hub-separation thresholds at s = 17/20 (M >= 5) and s = 3/4 (M >= 7)
    def hub_factor(s_frac: Fraction) -> mp.mpf:
        s_mp = mp.mpf(s_frac.numerator) / s_frac.denominator
        return (1 + s_mp) * ((1 + mp.sqrt(s_mp)) ** 2) / (2 * (s_mp**2))

    assert hub_factor(Fraction(17, 20)) < 8 * (mp.cos(mp.pi / 10) ** 10)
    assert hub_factor(Fraction(3, 4)) < 8 * (mp.cos(mp.pi / 14) ** 14)

    return {
        "cut_cone_checks": cut_checks,
        "table7_rows": rows,
        "phi_prime_pi_14": mp.nstr(phi_p_end, 10),
        "M7_deriv_upper": mp.nstr(h7_scaled, 10),
    }


def main() -> None:
    out = {
        "section_ref": "Appendix B & Section 5",
        "status": "PASS",
        "table6_cut_facets": verify_table6_cut_facets(),
        "lemma_orbit4_mobius": verify_orbit4_mobius_and_witness(),
        "table7_circular_wheels": verify_table7_circular_wheels(),
    }
    res_dir = Path(__file__).resolve().parent / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "small_order_facets_orbit4_and_circular_wheels.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("PASS: Table 6 (Cut_4/5/6 DD), Orbit 4 Mobius/H^4 witness, and Table 7 circular wheels verified.")


if __name__ == "__main__":
    main()
