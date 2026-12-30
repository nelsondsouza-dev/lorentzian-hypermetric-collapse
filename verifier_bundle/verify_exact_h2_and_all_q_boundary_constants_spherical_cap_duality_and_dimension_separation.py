#!/usr/bin/env python3
"""Standalone verifier for Section 3.2-3.3 / Theorems 3.4-3.6 / Tables 3-4:
Exact H^2 and all-q boundary constants, sharp spherical-cap duality on S^2 and S^3,
and strict consecutive-dimension separation.

Runs completely offline and deterministically under single-threaded BLAS.
Zero sphere inversion and zero height inversion are used anywhere.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import linprog


HERE = Path(__file__).resolve().parent
OUT_JSON = (
    HERE
    / "results"
    / "exact_h2_and_all_q_boundary_constants_spherical_cap_duality_and_dimension_separation.json"
)


# Exact rational spherical-cap-origin dual certificates (alpha/pi, s, w)
# for Theorem 3 on S^2 (19 atoms) and S^3 (14 atoms).
S2_CERT_ATOMS: list[tuple[str, str, str]] = [
    ("11/40", "1/100", "6753/20000"),
    ("29/100", "1/25", "1271/3125"),
    ("3/10", "1/20", "987/5000"),
    ("63/200", "2/25", "19683/50000"),
    ("33/100", "11/100", "23647/100000"),
    ("17/50", "13/100", "10039/100000"),
    ("17/50", "7/50", "3973/50000"),
    ("71/200", "17/100", "16059/50000"),
    ("37/100", "1/5", "221/1250"),
    ("19/50", "11/50", "9181/50000"),
    ("79/200", "1/4", "4539/20000"),
    ("81/200", "7/25", "629/5000"),
    ("21/50", "31/100", "101/400"),
    ("87/200", "7/20", "14137/100000"),
    ("89/200", "37/100", "511/3125"),
    ("23/50", "41/100", "817/4000"),
    ("19/40", "11/25", "2197/12500"),
    ("97/200", "23/50", "2053/20000"),
    ("1/2", "1/2", "12797/100000"),
]

S3_CERT_ATOMS: list[tuple[str, str, str]] = [
    ("3/10", "3/100", "58057/100000"),
    ("63/200", "1/20", "21291/50000"),
    ("33/100", "2/25", "20883/50000"),
    ("69/200", "11/100", "1433/4000"),
    ("9/25", "7/50", "8339/25000"),
    ("3/8", "9/50", "30327/100000"),
    ("39/100", "21/100", "974/3125"),
    ("41/100", "13/50", "35771/100000"),
    ("17/40", "3/10", "5023/25000"),
    ("11/25", "17/50", "12961/50000"),
    ("91/200", "19/50", "4427/20000"),
    ("47/100", "21/50", "4613/20000"),
    ("97/200", "23/50", "21683/100000"),
    ("1/2", "1/2", "11569/100000"),
]


def _mp_phi(x: mp.mpf) -> mp.mpf:
    """Standard normal CDF Phi(x) at active mpmath precision."""
    return mp.mpf("0.5") * mp.erfc(-x / mp.sqrt(2))


def _mp_phi_neg(t: mp.mpf) -> mp.mpf:
    """Standard normal tail Phi(-t) at active mpmath precision."""
    return mp.mpf("0.5") * mp.erfc(t / mp.sqrt(2))


def _mp_phi2(t: mp.mpf, theta: mp.mpf, gl_nodes: list[tuple[mp.mpf, mp.mpf]]) -> mp.mpf:
    """Exact bivariate normal orthant probability Phi_2(t, t; cos(theta))
    via the smooth non-singular integral:
      (1 / (2*pi)) * int_theta^pi exp(-t^2 / (2 * cos^2(psi / 2))) dpsi.
    """
    if theta >= mp.pi:
        return mp.mpf(0)
    if t == 0:
        return (mp.pi - theta) / (2 * mp.pi)
    half_len = (mp.pi - theta) / 2
    mid = (mp.pi + theta) / 2
    t2_half = (t * t) / 2
    acc = mp.mpf(0)
    for x, w in gl_nodes:
        psi = mid + half_len * x
        c = mp.cos(psi / 2)
        acc += w * mp.exp(-t2_half / (c * c))
    return (half_len * acc) / (2 * mp.pi)


def _gauss_legendre_mp(n: int) -> list[tuple[mp.mpf, mp.mpf]]:
    """Deterministic n-point Gauss-Legendre nodes/weights computed via mpmath."""
    # Newton refinement of Legendre P_n roots at current mp.mp.dps
    nodes_weights: list[tuple[mp.mpf, mp.mpf]] = []
    half = (n + 1) // 2
    for i in range(1, half + 1):
        # Asymptotic initial guess
        x = mp.cos(mp.pi * (mp.mpf(i) - mp.mpf("0.25")) / (mp.mpf(n) + mp.mpf("0.5")))
        for _ in range(12):
            p0 = mp.mpf(1)
            p1 = x
            for k in range(2, n + 1):
                p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
                p0, p1 = p1, p2
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < mp.mpf(10) ** (-(mp.mp.dps - 3)):
                break
        w = 2 / ((1 - x * x) * dp * dp)
        nodes_weights.append((x, w))
        if abs(x) > mp.mpf("1e-20"):
            nodes_weights.append((-x, w))
    nodes_weights.sort(key=lambda pair: pair[0])
    return nodes_weights


def verify_sympy_identities() -> dict:
    """Exact symbolic checks for Lemma 1, Theorem 1, Theorem 2, and Theorem 3."""
    p, s, phi, q, j, z, u, th = sp.symbols("p s phi q j z u th", real=True, positive=True)

    # 1. Exact cut-potential algebraic identity (i.i.d. Bern(s) on O_q):
    #    c_OO + M_UU - 2*M_UO = 2*s*(2*p - s) - 2*phi
    c_oo_iid = 2 * s * (1 - s)
    m_uu = 2 * p - 2 * phi
    m_uo = p + s - 2 * p * s
    id_iid = sp.simplify((c_oo_iid + m_uu - 2 * m_uo) - (2 * s * (2 * p - s) - 2 * phi))
    assert id_iid == 0

    # 2. Exact Theorem 1 S^1 kernel identity: s(p) = 2*p - 1/2
    s_s1 = 2 * p - sp.Rational(1, 2)
    id_s1_pot = sp.simplify(2 * s_s1 * (2 * p - s_s1) - (2 * p - sp.Rational(1, 2)))
    id_s1_cost = sp.simplify(
        2 * s_s1 * (1 - s_s1) - (-8 * p**2 + 8 * p - sp.Rational(3, 2))
    )
    assert id_s1_pot == 0 and id_s1_cost == 0

    # 3. Exact Theorem 1 antiderivatives (integration by parts)
    antideriv_1 = -(2 * p - sp.Rational(1, 2)) * sp.pi * sp.cot(sp.pi * p) + 2 * sp.log(
        sp.sin(sp.pi * p)
    )
    id_s1_ibp1 = sp.simplify(
        sp.diff(antideriv_1, p) - (2 * p - sp.Rational(1, 2)) * sp.pi**2 / sp.sin(sp.pi * p) ** 2
    )
    assert id_s1_ibp1 == 0

    # 4. Exact Theorem 2 uniform j-subset identity:
    #    R_q(j, t; theta) = (b_q(j, p) - 2*phi) / c_q(j) = 1/q + ((q-1)/q) * G(s, p, phi)
    #    where s = j/q and G(s, p, phi) = (2*p - s - phi/s) / (1 - s).
    c_qj = 2 * j * (q - j) / (q * (q - 1))
    b_qj = (2 * j / q) * (2 * p - (j - 1) / (q - 1))
    # Also verify b_q(j, p) = c_q(j) + 2*p - 2*(p + j/q - 2*p*j/q)
    id_bq_cut = sp.simplify(
        (c_qj + (2 * p - 2 * phi) - 2 * (p + j / q - 2 * p * j / q)) - (b_qj - 2 * phi)
    )
    assert id_bq_cut == 0

    G_expr = (2 * p - (j / q) - phi / (j / q)) / (1 - j / q)
    id_rq_affine = sp.simplify((b_qj - 2 * phi) / c_qj - (1 / q + ((q - 1) / q) * G_expr))
    assert id_rq_affine == 0

    # 5. Even-q hemisphere simplification: j = q/2, p = 1/2, phi = 1/2 - th/(2*pi)
    a_q = (q - 2) / (2 * (q - 1))
    id_even_hemi = sp.simplify(
        (b_qj.subs({j: q / 2, p: sp.Rational(1, 2)}) - 2 * (sp.Rational(1, 2) - th / (2 * sp.pi)))
        - (th / sp.pi - a_q)
    )
    assert id_even_hemi == 0

    # 6. Envelope numerator N(s; theta) simplification for Theorem 2 Part 1:
    #    d/ds [(2*p - s - phi/s) / (1 - s)] = [2*p - 1 + (1 - 2*s)/s^2 * phi] / (1 - s)^2
    G_s = (2 * p - s - phi / s) / (1 - s)
    id_env_num = sp.simplify(
        sp.diff(G_s, s) - (2 * p - 1 + ((1 - 2 * s) / s**2) * phi) / (1 - s) ** 2
    )
    assert id_env_num == 0

    # 7. Komatsu-Birnbaum Mills derivative numerator identity:
    #    R = sqrt(z^2 + 4), d/dz [2*exp(-z^2/2)/(z + R)] + exp(-z^2/2)
    R = sp.sqrt(z**2 + 4)
    kb_diff = sp.simplify(
        (sp.diff(2 * sp.exp(-z**2 / 2) / (z + R), z) + sp.exp(-z**2 / 2))
        / sp.exp(-z**2 / 2)
    )
    kb_expected = (z**2 + 2 - z * R) / (R * (z + R))
    id_kb = sp.simplify(kb_diff - kb_expected)
    id_kb_pos = sp.simplify((z**2 + 2) ** 2 - (z * R) ** 2 - 4)
    assert id_kb == 0 and id_kb_pos == 0

    # 8. Elementary Phi bound derivative identity:
    #    d/dz [(R + z)^2 / 8] = (z^2 + 2) / (2*R) + z/2
    id_phi_rhs = sp.simplify(
        sp.diff((R + z) ** 2 / 8, z) - ((z**2 + 2) / (2 * R) + z / 2)
    )
    id_phi_amgm = sp.simplify((z**2 + 2) ** 2 - R**2 - (z**4 + 3 * z**2))
    assert id_phi_rhs == 0 and id_phi_amgm == 0

    # 9. Theorem 2 Part 3 exact Taylor sandwich derivatives on [0, pi/2]:
    #    f_lb(u) = log(1 + sin u) - (u - u^2/2): substitute x = tan(u/2)
    x = sp.symbols("x", real=True, positive=True)
    #    f_lb'(u) = cos(u)/(1 + sin u) - 1 + u; with u = 2*atan(x), cos(u)/(1+sin u) = (1-x)/(1+x)
    id_lb_deriv = sp.simplify(
        sp.diff(2 * sp.atan(x) - 2 * x / (1 + x), x) - 4 * x / ((1 + x**2) * (1 + x) ** 2)
    )
    assert id_lb_deriv == 0

    #    f_ub(u) = (u - u^2/2 + u^3/6) - log(1 + sin u): second derivative
    f_ub = u - u**2 / 2 + u**3 / 6 - sp.log(1 + sp.sin(u))
    id_ub_d2 = sp.simplify(sp.diff(f_ub, u, 2) - (u - sp.sin(u) / (1 + sp.sin(u))))
    assert id_ub_d2 == 0

    # 10. Theorem 3 S^3 cap overlap closed form:
    #     (1/pi) * int_{th/2}^a (1 - cos^2(a) / cos^2(u)) du
    a_sym = sp.symbols("a_sym", real=True, positive=True)
    phi3_closed = (
        a_sym
        - th / 2
        - sp.sin(a_sym) * sp.cos(a_sym)
        + sp.cos(a_sym) ** 2 * sp.tan(th / 2)
    ) / sp.pi
    id_s3_deriv = sp.simplify(
        sp.diff(phi3_closed, th) + (1 - sp.cos(a_sym) ** 2 / sp.cos(th / 2) ** 2) / (2 * sp.pi)
    )
    id_s3_end = sp.simplify(phi3_closed.subs(th, 2 * a_sym))
    assert id_s3_deriv == 0 and id_s3_end == 0

    return {
        "cut_potential_iid_diff": str(id_iid),
        "s1_potential_diff": str(id_s1_pot),
        "s1_cost_poly_diff": str(id_s1_cost),
        "s1_ibp_diff": str(id_s1_ibp1),
        "bq_cut_diff": str(id_bq_cut),
        "rq_affine_diff": str(id_rq_affine),
        "even_hemi_diff": str(id_even_hemi),
        "envelope_numerator_diff": str(id_env_num),
        "komatsu_birnbaum_deriv_diff": str(id_kb),
        "komatsu_birnbaum_pos_diff": str(id_kb_pos),
        "phi_rhs_deriv_diff": str(id_phi_rhs),
        "phi_amgm_diff": str(id_phi_amgm),
        "taylor_lb_deriv_diff": str(id_lb_deriv),
        "taylor_ub_d2_diff": str(id_ub_d2),
        "s3_overlap_deriv_diff": str(id_s3_deriv),
        "s3_overlap_endpoint_diff": str(id_s3_end),
        "all_zero": True,
    }


def verify_theorem1_h2() -> dict:
    """50-dps verification of Theorem 1: exact F_bdry(H^2) = (1/4) * exp(8*G/pi)."""
    mp.mp.dps = 50
    G = mp.catalan
    T_exact = 8 * G / mp.pi - mp.log(4)
    F_exact = mp.exp(T_exact)

    def rho(p: mp.mpf) -> mp.mpf:
        return (mp.pi**2) / (mp.sin(mp.pi * p) ** 2)

    # Cost integral
    T_quad = mp.quad(
        lambda p: 2 * (2 * p - mp.mpf("0.5")) * (mp.mpf("1.5") - 2 * p) * rho(p),
        [mp.mpf(1) / 4, mp.mpf(1) / 2],
    )
    T_err = abs(T_quad - T_exact)
    assert T_err < mp.mpf("1e-40")

    # Clausen / Fourier integral: int_{pi/4}^{pi/2} log(2*sin(x)) dx = G / 2
    clausen_quad = mp.quad(lambda x: mp.log(2 * mp.sin(x)), [mp.pi / 4, mp.pi / 2])
    clausen_err = abs(clausen_quad - G / 2)
    assert clausen_err < mp.mpf("1e-40")

    # M_UO integral (finite and bounded on [1/4, 1/2])
    M_UO = mp.quad(
        lambda p: (p + (2 * p - mp.mpf("0.5")) - 2 * p * (2 * p - mp.mpf("0.5"))) * rho(p),
        [mp.mpf(1) / 4, mp.mpf(1) / 2],
    )

    # Envelope F(theta) check on [pi/2, pi] (equality) and (0, pi/2) (strict inequality)
    obtuse_thetas = [mp.pi * mp.mpf(k) / 12 for k in range(6, 13)]
    max_obtuse_err = mp.mpf(0)
    for th in obtuse_thetas:
        cut_pt = th / (2 * mp.pi)
        val = mp.log(2) - 2 * mp.quad(
            lambda p: (p - cut_pt) * rho(p), [cut_pt, mp.mpf(1) / 2]
        )
        err = abs(val - mp.log(1 - mp.cos(th)))
        if err > max_obtuse_err:
            max_obtuse_err = err
    assert max_obtuse_err < mp.mpf("1e-40")

    acute_thetas = [mp.pi * mp.mpf(k) / 12 for k in range(1, 6)]
    min_acute_gap = mp.mpf(10)
    max_acute_lin_err = mp.mpf(0)
    for th in acute_thetas:
        val = mp.quad(
            lambda p: ((2 * p - mp.mpf("0.5")) - 2 * (p - th / (2 * mp.pi))) * rho(p),
            [mp.mpf(1) / 4, mp.mpf(1) / 2],
        )
        lin_err = abs(val - (th - mp.pi / 2))
        if lin_err > max_acute_lin_err:
            max_acute_lin_err = lin_err
        gap = val - mp.log(1 - mp.cos(th))
        if gap < min_acute_gap:
            min_acute_gap = gap
    assert max_acute_lin_err < mp.mpf("1e-40")
    assert min_acute_gap > mp.mpf("0.01")

    # Finite-R exactness spot check via all-cuts LP on S^1 (m=7 regular + m=6 irregular, q=2,3)
    # Using finite R above the explicit Lemma 1 threshold R_0(U).
    lp_checks = []
    configs = [
        ("reg7_q2", [2 * math.pi * k / 7.0 for k in range(7)], 2),
        ("irreg6_q3", [0.0, 0.7, 1.9, 2.8, 4.1, 5.4], 3),
    ]
    for label, angs, q_val in configs:
        m = len(angs)
        n = m + q_val
        U = np.column_stack([np.cos(angs), np.sin(angs)])
        th_min = min(
            math.acos(max(-1.0, min(1.0, float(np.dot(U[i], U[j])))))
            for i in range(m)
            for j in range(i + 1, m)
        )
        delta_max = max(math.log(2.0), -math.log(1.0 - math.cos(th_min)))
        req_log_cosh = float(M_UO - T_exact) + 0.5 * (m - 1) * delta_max
        # Also satisfy acute-angle tanh^2 threshold
        req_tanh2 = 0.0
        for i in range(m):
            for j in range(i + 1, m):
                c = float(np.dot(U[i], U[j]))
                if c > 1e-12:
                    th_ij = math.acos(c)
                    req_tanh2 = max(req_tanh2, (1.0 - math.exp(th_ij - 0.5 * math.pi)) / c)
        R_val = max(req_log_cosh + 2.0, math.atanh(math.sqrt(req_tanh2)) + 1.0 if req_tanh2 > 0 else 2.0)

        # Build exact Lorentz Gram matrix P of X_R(U, O_q)
        X = np.zeros((n, 3))
        for i in range(m):
            X[i, 0] = math.cosh(R_val)
            X[i, 1] = math.sinh(R_val) * U[i, 0]
            X[i, 2] = math.sinh(R_val) * U[i, 1]
        for a in range(q_val):
            X[m + a, 0] = 1.0
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
        E = len(edges)
        c_obj = np.zeros(E)
        for idx, (i, j) in enumerate(edges):
            p_ij = X[i, 0] * X[j, 0] - X[i, 1] * X[j, 1] - X[i, 2] * X[j, 2]
            c_obj[idx] = -math.log(p_ij)
        rows = []
        for mask in range(1, 1 << (n - 1)):
            row = np.zeros(E)
            for idx, (i, j) in enumerate(edges):
                in_i = bool((mask >> i) & 1) if i < n - 1 else False
                in_j = bool((mask >> j) & 1) if j < n - 1 else False
                if in_i != in_j:
                    row[idx] = 1.0
            rows.append(row)
        res = linprog(
            c_obj,
            A_ub=np.array(rows),
            b_ub=np.zeros(len(rows)),
            A_eq=np.ones((1, E)),
            b_eq=np.array([-1.0]),
            bounds=(None, None),
            method="highs",
        )
        assert res.success
        F_lp = float(math.exp(-float(res.fun)))
        assert F_lp <= float(F_exact) + 1e-12
        lp_checks.append(
            {
                "label": label,
                "m": m,
                "q": q_val,
                "R_used": round(float(R_val), 6),
                "F_exact_lp": round(F_lp, 8),
                "strictly_le_catalan_limit": bool(F_lp <= float(F_exact)),
            }
        )

    return {
        "T_exact_50dps": mp.nstr(T_exact, 30),
        "F_bdry_H2_exact_50dps": mp.nstr(F_exact, 30),
        "M_UO_20dps": mp.nstr(M_UO, 20),
        "cost_quad_err_lt_1e40": bool(T_err < mp.mpf("1e-40")),
        "clausen_quad_err_lt_1e40": bool(clausen_err < mp.mpf("1e-40")),
        "obtuse_envelope_err_lt_1e40": bool(max_obtuse_err < mp.mpf("1e-40")),
        "acute_linear_err_lt_1e40": bool(max_acute_lin_err < mp.mpf("1e-40")),
        "min_acute_gap_sample": round(float(min_acute_gap), 8),
        "finite_R_all_cuts_lp_checks": lp_checks,
    }


def verify_theorem2_all_q() -> dict:
    """50-dps verification of Theorem 2:
    - Universal monotonicity lemma g'(s; theta) > 0,
    - Exact F_bdry(q) for even and odd q (q = 2..12, 20, 50, 100),
    - Finite-d separation beating Section 5's F_{9,2} at d = 51 (k = 50),
    - Exact sqrt(q)*(pi/2 - log F_bdry(q)) -> pi^(3/2)/2 asymptotics.
    """
    mp.mp.dps = 40
    gl_nodes = _gauss_legendre_mp(48)

    # 1. Spot-verify Komatsu-Birnbaum Mills bound, Phi bound, and N(s; theta) > 0
    min_kb_gap = mp.mpf(10)
    min_phi_gap = mp.mpf(10)
    for k in range(1, 41):
        z = mp.mpf(k) / 5
        phi_z = mp.exp(-(z * z) / 2) / mp.sqrt(2 * mp.pi)
        h_z = _mp_phi_neg(z) / phi_z
        kb_lb = 2 / (z + mp.sqrt(z * z + 4))
        min_kb_gap = min(min_kb_gap, h_z - kb_lb)
        phi_rhs = (mp.sqrt(z * z + 4) + z) ** 2 / 8
        min_phi_gap = min(min_phi_gap, phi_rhs - _mp_phi(z))
    assert min_kb_gap > 0 and min_phi_gap > 0

    min_N_val = mp.mpf(10)
    for s_num in [1, 2, 3, 4]:
        s = mp.mpf(s_num) / 10
        z = mp.sqrt(2) * mp.erfinv(1 - 2 * s)
        for th_num in [7, 8, 9, 10, 11]:
            th = mp.pi * mp.mpf(th_num) / 12
            t_star = z / mp.tan(th / 2)
            p_star = _mp_phi_neg(t_star)
            phi2_val = _mp_phi2(t_star, th, gl_nodes)
            N_val = (2 * p_star - 1) + ((1 - 2 * s) / (s * s)) * phi2_val
            min_N_val = min(min_N_val, N_val)
    assert min_N_val > 0

    # 2. Exact F_bdry(q) values at 40 dps
    def solve_even_q(q_val: int) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
        m = q_val // 2
        a_q = mp.mpf(m - 1) / mp.mpf(2 * m - 1)
        # Stationary equation: (th - pi*a_q) * cot(th/2) = log(1 - cos(th))
        th_init = mp.pi / 2 + mp.sqrt(mp.pi / mp.mpf(q_val - 1))
        if th_init > mp.mpf("2.8"):
            th_init = mp.mpf("2.67")
        th_star = mp.findroot(
            lambda th: (th - mp.pi * a_q) * mp.cot(th / 2) - mp.log(1 - mp.cos(th)),
            th_init,
        )
        w_star = mp.log(1 - mp.cos(th_star)) / (th_star / mp.pi - a_q)
        T_q = (mp.mpf(m) / mp.mpf(2 * m - 1)) * w_star
        return th_star, T_q, mp.exp(T_q)

    def solve_odd_q(q_val: int) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
        m = (q_val - 1) // 2
        s_m = mp.mpf(m) / mp.mpf(q_val)
        c_qm = mp.mpf(m + 1) / mp.mpf(2 * m + 1)
        z_m = mp.sqrt(2) * mp.erfinv(1 - 2 * s_m)

        def H_at(th: mp.mpf, t_val: mp.mpf) -> mp.mpf:
            p_val = _mp_phi_neg(t_val)
            b_val = (2 * s_m) * (2 * p_val - mp.mpf(m - 1) / mp.mpf(q_val - 1))
            return b_val - 2 * _mp_phi2(t_val, th, gl_nodes)

        # At saddle point (t*, th*), t* = z_m * cot(th*/2), and
        # d/dth [log(1 - cos th) / H(th, t*(th))] = 0.
        # Because dH/dt = 0 at t = t*(th), d/dth H(th, t*(th)) = dH/dth = (1/pi)*exp(-t*^2/(2*cos^2(th/2)))!
        def stat_eq(th: mp.mpf) -> mp.mpf:
            t_val = z_m * mp.cot(th / 2)
            H_val = H_at(th, t_val)
            dH_dth = mp.exp(-(t_val * t_val) / (2 * mp.cos(th / 2) ** 2)) / mp.pi
            return mp.cot(th / 2) * H_val - mp.log(1 - mp.cos(th)) * dH_dth

        th_init = mp.pi / 2 + mp.sqrt(mp.pi / mp.mpf(q_val - 1))
        if q_val == 3:
            th_init = mp.mpf("2.467")
        th_star = mp.findroot(stat_eq, th_init)
        t_star = z_m * mp.cot(th_star / 2)
        H_star = H_at(th_star, t_star)
        w_star = mp.log(1 - mp.cos(th_star)) / H_star
        T_q = c_qm * w_star
        # Verify global inequality w_star * H(th, t_star) >= log(1 - cos th) and Q'(th*) > 0
        # i.e. th* < 2*atan(1/t*)
        assert th_star < 2 * mp.atan(1 / t_star)
        gap_pi = w_star * H_at(mp.pi, t_star) - mp.log(2)
        assert gap_pi > 0
        return th_star, t_star, T_q, mp.exp(T_q), gap_pi

    exact_q_table = []
    F_values: dict[int, mp.mpf] = {}
    T_values: dict[int, mp.mpf] = {}
    odd_gap_pi: dict[str, float] = {}
    for q_val in [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 20, 50, 100]:
        if q_val % 2 == 0:
            th_s, T_q, F_q = solve_even_q(q_val)
            t_s = mp.mpf(0)
            gap_pi = mp.mpf(0)
        else:
            th_s, t_s, T_q, F_q, gap_pi = solve_odd_q(q_val)
            odd_gap_pi[f"q={q_val}"] = round(float(gap_pi), 10)
        F_values[q_val] = F_q
        T_values[q_val] = T_q
        exact_q_table.append(
            {
                "q": q_val,
                "parity": "even" if q_val % 2 == 0 else "odd",
                "theta_star_16dps": mp.nstr(th_s, 16),
                "t_star_16dps": mp.nstr(t_s, 16),
                "log_F_bdry_20dps": mp.nstr(T_q, 20),
                "F_bdry_20dps": mp.nstr(F_q, 20),
                "sqrt_q_gap_to_pi_half": round(float(mp.sqrt(q_val) * (mp.pi / 2 - T_q)), 8),
            }
        )

    # Verify the two global odd-q conditions:
    # (i) z_1 = Phi^{-1}(2/3) < 1 (guarantees theta_q* < 2*atan(1/t_q*) for all odd q >= 3)
    z_1 = mp.sqrt(2) * mp.erfinv(mp.mpf(1) / 3)
    assert z_1 < 1
    # (ii) T_6 * (11 / 14) > log(2) (guarantees D(pi) > 0 for all odd q >= 7)
    t6_times_11_14 = T_values[6] * mp.mpf(11) / mp.mpf(14)
    assert t6_times_11_14 > mp.log(2)

    # Check strict ordering landmarks
    F9_2 = (1 + mp.cos(mp.pi / 7)) ** (mp.mpf(7) / 6)
    F_H2 = mp.exp(8 * mp.catalan / mp.pi - mp.log(4))
    assert F_values[2] > F9_2
    assert F_values[6] < F_H2 < F_values[7]

    # 3. Finite-dimension monotone cap-threshold bound for q = 2 on S^k (k = 50, H^51)
    #    rigorously beating Section 5's F_{9,2} = (1 + cos(pi/7))^(7/6)!
    th0_test = mp.mpf("2.664")
    k_beat = 50
    half_len = (mp.pi - th0_test) / 2
    mid = (mp.pi + th0_test) / 2
    num_50 = mp.mpf(0)
    den_50 = mp.mpf(0)
    for x, w in gl_nodes:
        th = mid + half_len * x
        dens = w * (mp.sin(th) ** (k_beat - 1))
        num_50 += dens * mp.log(1 - mp.cos(th))
        den_50 += dens * (th / mp.pi)
    F_q2_S50 = mp.exp(num_50 / den_50)
    assert F_q2_S50 > F9_2

    # 4. Non-asymptotic sandwich verification for even q >= 52:
    #    pi/2 - pi^(3/2)/(2*sqrt(q-1)) <= T_q <= pi/2 - pi^(3/2)/(2*sqrt(q-1)) + (1 + 11*pi/6) * pi / (2*(q-1))
    C_rem = 1 + mp.mpf(11) * mp.pi / 6
    sandwich_checks = []
    for q_val in [52, 100, 500, 5000]:
        _, T_q, _ = solve_even_q(q_val)
        a_eps = mp.pi / (2 * mp.mpf(q_val - 1))
        T_lb = mp.pi / 2 - (mp.pi ** mp.mpf("1.5")) / (2 * mp.sqrt(q_val - 1))
        T_ub = T_lb + C_rem * a_eps
        assert T_lb <= T_q <= T_ub
        sandwich_checks.append(
            {
                "q": q_val,
                "T_lb_12dps": mp.nstr(T_lb, 12),
                "T_q_12dps": mp.nstr(T_q, 12),
                "T_ub_12dps": mp.nstr(T_ub, 12),
                "sqrt_q_gap": round(float(mp.sqrt(q_val) * (mp.pi / 2 - T_q)), 8),
            }
        )

    return {
        "komatsu_birnbaum_min_gap_positive": bool(min_kb_gap > 0),
        "phi_rhs_min_gap_positive": bool(min_phi_gap > 0),
        "envelope_numerator_min_positive": bool(min_N_val > 0),
        "F_9_2_20dps": mp.nstr(F9_2, 20),
        "F_bdry_2_beats_F_9_2": bool(F_values[2] > F9_2),
        "F_q2_S50_H51_lower_bound_16dps": mp.nstr(F_q2_S50, 16),
        "F_q2_S50_beats_F_9_2": bool(F_q2_S50 > F9_2),
        "q6_lt_F_H2_lt_q7": bool(F_values[6] < F_H2 < F_values[7]),
        "z1_phi_inv_two_thirds_16dps": mp.nstr(z_1, 16),
        "T6_times_11_over_14_16dps": mp.nstr(t6_times_11_14, 16),
        "log2_16dps": mp.nstr(mp.log(2), 16),
        "odd_q_endpoint_gap_pi": odd_gap_pi,
        "asymptotic_constant_pi32_over_2": mp.nstr((mp.pi ** mp.mpf("1.5")) / 2, 20),
        "exact_q_table": exact_q_table,
        "non_asymptotic_sandwich_checks": sandwich_checks,
    }


def _iv_acos(x: mp.iv.mpf) -> mp.iv.mpf:
    return mp.iv.atan2(mp.iv.sqrt(1 - x * x), x)


def _iv_p_S2(af: Fraction) -> mp.iv.mpf:
    a = mp.iv.mpf(af.numerator) / mp.iv.mpf(af.denominator) * mp.iv.pi
    return (1 - mp.iv.cos(a)) / 2


def _iv_phi_S2(af: Fraction, th_iv: mp.iv.mpf) -> mp.iv.mpf:
    a = mp.iv.mpf(af.numerator) / mp.iv.mpf(af.denominator) * mp.iv.pi
    if float(th_iv.a) >= float((2 * a).b):
        return mp.iv.mpf(0)
    ca = mp.iv.cos(a)
    sa = mp.iv.sin(a)
    c_beta = (ca / sa) * mp.iv.tan(th_iv / 2)
    c_psi = (mp.iv.cos(th_iv) - ca * ca) / (sa * sa)
    assert float(c_beta.b) < 1.0 and float(c_psi.a) > -1.0
    beta = _iv_acos(c_beta)
    psi = _iv_acos(c_psi)
    return mp.iv.mpf("0.5") - psi / (2 * mp.iv.pi) - (beta / mp.iv.pi) * ca


def _iv_p_S3(af: Fraction) -> mp.iv.mpf:
    a = mp.iv.mpf(af.numerator) / mp.iv.mpf(af.denominator) * mp.iv.pi
    return (a - mp.iv.sin(a) * mp.iv.cos(a)) / mp.iv.pi


def _iv_phi_S3(af: Fraction, th_iv: mp.iv.mpf) -> mp.iv.mpf:
    a = mp.iv.mpf(af.numerator) / mp.iv.mpf(af.denominator) * mp.iv.pi
    if float(th_iv.a) >= float((2 * a).b):
        return mp.iv.mpf(0)
    return (
        a
        - th_iv / 2
        - mp.iv.sin(a) * mp.iv.cos(a)
        + (mp.iv.cos(a) ** 2) * mp.iv.tan(th_iv / 2)
    ) / mp.iv.pi


def _certify_sphere_continuum(
    name: str,
    raw_atoms: list[tuple[str, str, str]],
    iv_p_fn,
    iv_phi_fn,
) -> dict:
    """Rigorous mpmath.iv continuum certification of F(theta) > log(1 - cos(theta))
    for ALL theta in (0, pi] via pure monotonicity and adaptive dyadic bisection.
    """
    mp.iv.dps = 25
    atoms = [(Fraction(a), Fraction(s), Fraction(w)) for a, s, w in raw_atoms]
    T_exact = Fraction(0)
    prep = []
    F0_iv = mp.iv.mpf(0)
    for af, sf, wf in atoms:
        assert Fraction(0) < af <= Fraction(1, 2)
        assert Fraction(0) < sf <= Fraction(1, 2)
        assert wf > 0
        T_exact += 2 * sf * (1 - sf) * wf
        p_iv = iv_p_fn(af)
        s_iv = mp.iv.mpf(sf.numerator) / mp.iv.mpf(sf.denominator)
        w_iv = mp.iv.mpf(wf.numerator) / mp.iv.mpf(wf.denominator)
        c0_iv = 2 * s_iv * (2 * p_iv - s_iv)
        F0_iv += w_iv * (c0_iv - 2 * p_iv)
        prep.append((af, w_iv, c0_iv))

    # Left tail (0, pi/64]: F(theta) >= F(0) > log(1 - cos(pi/64)) >= log(1 - cos(theta))
    q0 = Fraction(1, 64)
    th0_iv = mp.iv.mpf(q0.numerator) / mp.iv.mpf(q0.denominator) * mp.iv.pi
    left_tail_margin = float((F0_iv - mp.iv.log(1 - mp.iv.cos(th0_iv))).a)
    assert left_tail_margin > 4.0

    cache: dict[Fraction, tuple[float, float]] = {}

    def eval_pt(q_pi: Fraction) -> tuple[float, float]:
        if q_pi in cache:
            return cache[q_pi]
        th_iv = mp.iv.mpf(q_pi.numerator) / mp.iv.mpf(q_pi.denominator) * mp.iv.pi
        s_val = mp.iv.mpf(0)
        for af, w_iv, c0_iv in prep:
            if q_pi >= 2 * af:
                phi_v = mp.iv.mpf(0)
            else:
                phi_v = iv_phi_fn(af, th_iv)
            s_val += w_iv * (c0_iv - 2 * phi_v)
        log_v = mp.iv.log(1 - mp.iv.cos(th_iv))
        res = (float(s_val.a), float(log_v.b))
        cache[q_pi] = res
        return res

    # Adaptive dyadic bisection of [pi/64, pi]
    stack = [(Fraction(k, 64), Fraction(k + 1, 64)) for k in range(1, 64)]
    leaf_intervals = 0
    min_iv_gap = float("inf")
    max_depth = 0
    while stack:
        a, b = stack.pop()
        Fa_lo, _ = eval_pt(a)
        _, Lb_hi = eval_pt(b)
        gap = Fa_lo - Lb_hi
        if gap > 0.0:
            leaf_intervals += 1
            if gap < min_iv_gap:
                min_iv_gap = gap
        else:
            mid = (a + b) / 2
            depth = int(round(math.log2(float(1 / (b - a)))))
            assert depth <= 16, f"{name} failed to certify on [{a}, {b}]"
            if depth > max_depth:
                max_depth = depth
            stack.append((mid, b))
            stack.append((a, mid))

    mp.mp.dps = 50
    T_mp = mp.mpf(T_exact.numerator) / mp.mpf(T_exact.denominator)
    F_mp = mp.exp(T_mp)
    # Round upper bound UP at 8 decimals strictly
    F_ub_8 = math.ceil(float(F_mp) * 1e8) / 1e8

    return {
        "sphere": name,
        "num_atoms": len(atoms),
        "T_exact_rational": f"{T_exact.numerator}/{T_exact.denominator}",
        "T_exact_20dps": mp.nstr(T_mp, 20),
        "F_ub_20dps": mp.nstr(F_mp, 20),
        "F_ub_rounded_up_8dp": F_ub_8,
        "left_tail_margin_lo": round(left_tail_margin, 6),
        "leaf_intervals_certified": leaf_intervals,
        "grid_points_evaluated": len(cache),
        "max_dyadic_depth": max_depth,
        "min_iv_gap_positive": bool(min_iv_gap > 0.0),
        "min_iv_gap_floor_sci": f"{min_iv_gap:.3e}",
        "atoms": [[a, s, w] for a, s, w in raw_atoms],
    }


def verify_theorem3_sphere_separation() -> dict:
    """Theorem 3 & Corollary 3.1:
    - Cross-check 1D integral formula for phi_{k, alpha}(theta) against closed forms on S^2 and S^3,
    - Continuum mpmath.iv certification on S^2 and S^3,
    - Exact Lemma 3.2 hemisphere-cap lower bounds F(S^k) for k = 1..6 and strict separation ladder.
    """
    mp.mp.dps = 40
    gl_nodes = _gauss_legendre_mp(48)

    # 1. Cross-check closed-form S^2 and S^3 overlap against exact 1D integral formula
    max_s2_formula_err = mp.mpf(0)
    max_s3_formula_err = mp.mpf(0)
    for a_str, th_str in [("0.9", "0.6"), ("1.1", "1.4"), ("1.3", "2.1")]:
        a = mp.mpf(a_str)
        th = mp.mpf(th_str)
        # S^2 closed form vs 1D integral (substitute cos(u) = cos(a)/cos(v)? Direct quadrature in mp.quad)
        ca, sa = mp.cos(a), mp.sin(a)
        beta = mp.acos((ca / sa) * mp.tan(th / 2))
        psi = mp.acos((mp.cos(th) - ca * ca) / (sa * sa))
        s2_cf = mp.mpf("0.5") - psi / (2 * mp.pi) - (beta / mp.pi) * ca
        s2_int = (
            mp.quad(lambda u: mp.sqrt(1 - (ca / mp.cos(u)) ** 2), [th / 2, a]) / mp.pi
        )
        max_s2_formula_err = max(max_s2_formula_err, abs(s2_cf - s2_int))

        s3_cf = (a - th / 2 - sa * ca + ca * ca * mp.tan(th / 2)) / mp.pi
        s3_int = mp.quad(lambda u: 1 - (ca / mp.cos(u)) ** 2, [th / 2, a]) / mp.pi
        max_s3_formula_err = max(max_s3_formula_err, abs(s3_cf - s3_int))
    assert max_s2_formula_err < mp.mpf("1e-25")
    assert max_s3_formula_err < mp.mpf("1e-35")

    # 2. Continuum mpmath.iv certification on S^2 and S^3
    cert_s2 = _certify_sphere_continuum("S^2 (H^3)", S2_CERT_ATOMS, _iv_p_S2, _iv_phi_S2)
    cert_s3 = _certify_sphere_continuum("S^3 (H^4)", S3_CERT_ATOMS, _iv_p_S3, _iv_phi_S3)

    # 3. Exact Lemma 3.2 lower bounds F(S^k) at 40 dps
    mp.mp.dps = 40
    lower_bounds: dict[str, dict] = {}
    F_lb_vals: dict[int, mp.mpf] = {}
    for k in [1, 2, 3, 4, 5, 6]:
        half_len = mp.pi / 4
        mid = 3 * mp.pi / 4
        num = mp.mpf(0)
        den = mp.mpf(0)
        for x, w in gl_nodes:
            th = mid + half_len * x
            dens = w * (mp.sin(th) ** (k - 1))
            num += dens * mp.log(1 - mp.cos(th))
            den += dens * (2 * th / mp.pi - 1)
        F_k = mp.exp(num / den)
        F_lb_vals[k] = F_k
        F_lb_8 = math.floor(float(F_k) * 1e8) / 1e8
        lower_bounds[f"S^{k}"] = {
            "dimension_H": k + 1,
            "log_F_lb_20dps": mp.nstr(num / den, 20),
            "F_lb_20dps": mp.nstr(F_k, 20),
            "F_lb_rounded_down_8dp": F_lb_8,
        }

    # 4. Verify strict consecutive-dimension separation ladder (Corollary 3.1):
    #    2 = F_bdry(H^1) < F_bdry(H^2) < F_bdry(H^3) < F_bdry(H^4) < F_bdry(H^6) < exp(pi/2)
    F_H1 = mp.mpf(2)
    F_H2 = mp.exp(8 * mp.catalan / mp.pi - mp.log(4))
    F_H3_lb = F_lb_vals[2]
    F_H3_ub = mp.mpf(cert_s2["F_ub_20dps"])
    F_H4_lb = F_lb_vals[3]
    F_H4_ub = mp.mpf(cert_s3["F_ub_20dps"])
    F_H6_lb = F_lb_vals[5]
    e_pi2 = mp.exp(mp.pi / 2)

    ladder_strict = bool(
        F_H1 < F_H2 < F_H3_lb <= F_H3_ub < mp.mpf(3) < F_H4_lb <= F_H4_ub < F_H6_lb < e_pi2
    )
    assert ladder_strict

    return {
        "s2_formula_vs_integral_lt_1e25": bool(max_s2_formula_err < mp.mpf("1e-25")),
        "s3_formula_vs_integral_lt_1e35": bool(max_s3_formula_err < mp.mpf("1e-35")),
        "S2_continuum_certificate": cert_s2,
        "S3_continuum_certificate": cert_s3,
        "hemisphere_lower_bounds_Sk": lower_bounds,
        "strict_dimension_separation_ladder": ladder_strict,
        "e_pi_over_2_20dps": mp.nstr(e_pi2, 20),
        "S2_gap_percent": round(100.0 * (float(F_H3_ub) - float(F_H3_lb)) / float(F_H3_lb), 4),
        "S3_gap_percent": round(100.0 * (float(F_H4_ub) - float(F_H4_lb)) / float(F_H4_lb), 4),
    }


def run_all() -> dict:
    """Run all verifications deterministically and return pure-Python JSON dict."""
    sympy_res = verify_sympy_identities()
    thm1_res = verify_theorem1_h2()
    thm2_res = verify_theorem2_all_q()
    thm3_res = verify_theorem3_sphere_separation()

    payload = {
        "section_ref": "Section 3.2-3.3 / Theorems 3.4-3.6 / Tables 3-4",
        "track": "#1A",
        "status": "PASS",
        "sphere_inversion_used": False,
        "height_inversion_used": False,
        "sympy_exact_identities": sympy_res,
        "theorem1_exact_H2_boundary_constant": thm1_res,
        "theorem2_exact_all_q_boundary_constants": thm2_res,
        "theorem3_spherical_cap_duality_and_dimension_separation": thm3_res,
        "frontier_diagnostics_not_proved": {
            "note": "Exact zero-gap values of F_bdry(H^{k+1}) for k >= 2 remain open within the certified sandwiches [2.89521184, 2.99760187] (H^3) and [3.10047552, 3.31925062] (H^4); exact fixed-dimension finite-q values F_bdry(H^2, q) (for example whether F_bdry(H^2, 2) equals Section 5's F_{9,2} = 2.11578161...) also remain open."
        },
    }
    return payload


def main() -> None:
    payload = run_all()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"STATUS={payload['status']}")
    print(f"WROTE={OUT_JSON}")


if __name__ == "__main__":
    main()
