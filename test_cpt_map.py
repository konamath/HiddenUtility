"""Tests for cpt_map: the A, B factorization and the map built in V.

The two Corollary 8 property tests required by the project standards
(contexto, section 9) live here:
  * monotonicity: C_theta strictly decreasing in lam under the exact
    condition (at least one strict gain and one strict loss), constant
    in the degenerate cases m = 0 and m = T;
  * the closed form of lam*_{jk} (Eq. 8) matching the numerical crossing
    of V_j - V_k in lam, with the ranking flipping across it.

Plus: Proposition 7 (A - lam B equals the functional), Corollary 8 item
(i) (the map in V equals the map in C_theta), the corrected Definition
10 (delta-dagger as the sup of the reversal set), and consistency of the
semiparametric idiom with the core.
"""

import numpy as np
import pytest
from scipy.optimize import brentq

from cpt_core import Theta, certainty_equivalent, cpt_functional
from cpt_map import (ab_coefficients, ab_grid, ce_on_grid, delta_dagger,
                     lambda_star, v_on_grid, winner_map)

ALPHA, LAM = 0.88, 2.25   # TK92

THETAS = [Theta(0.88, 2.25, 0.61), Theta(0.50, 4.00, 0.40),
          Theta(1.00, 1.00, 1.00), Theta(0.88, 1.00, 0.80)]


def shortvol(T=800, seed=0):
    """Many small gains, rare crashes: negative skew."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0.001, 2e-4, T)
    crash = rng.random(T) < 0.02
    r[crash] = rng.normal(-0.035, 2e-3, int(crash.sum()))
    return r


def trend(T=800, seed=1):
    """Many small losses, rare pops: positive skew."""
    rng = np.random.default_rng(seed)
    r = rng.normal(-0.0005, 2e-4, T)
    pop = rng.random(T) < 0.02
    r[pop] = rng.normal(0.030, 2e-3, int(pop.sum()))
    return r


def noise(T=800, seed=2):
    return np.random.default_rng(seed).standard_t(5, T) * 0.01


# --------------------------------------------------- Prop. 7: V = A - lam B

@pytest.mark.parametrize("r0", [0.0, 0.002])
def test_prop7_ab_equals_functional(r0):
    for r in (shortvol(), trend(), noise()):
        for th in THETAS:
            A, B = ab_coefficients(r, th.alpha, th.delta, r0=r0)
            assert A >= 0.0 and B >= 0.0
            assert A - th.lam * B == pytest.approx(
                cpt_functional(r, th, r0), rel=1e-12, abs=1e-15)


def test_ab_grid_matches_single_calls():
    samples = {"sv": shortvol(), "tr": trend(), "ns": noise()}
    deltas = np.array([0.40, 0.61, 0.80, 1.00])
    ab = ab_grid(samples, deltas, alpha=ALPHA)
    assert ab.names == ("sv", "tr", "ns")
    assert ab.A.shape == ab.B.shape == (3, 4)
    for ki, name in enumerate(ab.names):
        for di, d in enumerate(deltas):
            A, B = ab_coefficients(samples[name], ALPHA, float(d))
            assert ab.A[ki, di] == A and ab.B[ki, di] == B
        assert ab.m[ki] == int(np.sum(samples[name] < 0.0))
        assert ab.T[ki] == samples[name].size
    assert np.all((0.0 < ab.m_over_T) & (ab.m_over_T < 1.0))


def test_input_validation():
    s = {"a": noise()}
    with pytest.raises(ValueError):
        ab_grid(s, np.array([0.8, 0.6]), alpha=ALPHA)    # not increasing
    with pytest.raises(ValueError):
        ab_grid(s, np.array([0.0, 0.5]), alpha=ALPHA)    # delta <= 0
    with pytest.raises(ValueError):
        ab_grid(s, np.array([0.5, 1.0]), alpha=1.2)      # alpha out of (0, 1]
    ab = ab_grid(s, np.array([0.5, 1.0]), alpha=ALPHA)
    with pytest.raises(ValueError):
        v_on_grid(ab, np.array([0.5, 2.0]))              # lam < 1


# ------------------------------ Cor. 8 (i): map in V equals map in C_theta

def test_cor8i_map_in_v_equals_map_in_ce():
    samples = {"sv": shortvol(), "tr": trend(), "ns": noise()}
    deltas = np.linspace(0.35, 1.00, 6)
    lams = np.linspace(1.00, 4.00, 5)
    ab = ab_grid(samples, deltas, alpha=ALPHA)
    W = winner_map(ab, lams)
    CE = ce_on_grid(ab, lams)
    assert W.shape == (lams.size, deltas.size)
    for li, lam in enumerate(lams):
        for di, d in enumerate(deltas):
            th = Theta(ALPHA, float(lam), float(d))
            ces = np.array([certainty_equivalent(samples[n], th)
                            for n in ab.names])
            assert W[li, di] == int(np.argmax(ces))
            assert np.allclose(CE[:, li, di], ces, rtol=1e-10, atol=1e-14)


def test_semiparametric_idiom_consistent_with_core():
    # decision 7: tail adjustment once in ab_grid must equal the core's
    # certainty_equivalent(..., tail_frac=...) path.
    r = noise(T=1000, seed=5)
    tf = 0.05
    ab = ab_grid({"x": r}, np.array([0.61]), alpha=ALPHA, tail_frac=tf)
    ce_map = ce_on_grid(ab, np.array([LAM]))[0, 0, 0]
    direct = certainty_equivalent(r, Theta(ALPHA, LAM, 0.61), tail_frac=tf)
    assert ce_map == pytest.approx(direct, rel=1e-12)


# ------------------- Cor. 8 (iii), property test 1: monotonicity in lam

def test_cor8iii_ce_strictly_decreasing_in_lam():
    # Exact condition: at least one strict gain and one strict loss.
    lams = np.linspace(1.0, 6.0, 61)
    for r in (shortvol(), trend(), noise()):
        assert r.min() < 0.0 < r.max()
        ab = ab_grid({"x": r}, np.array([0.40, 0.61, 1.00]), alpha=ALPHA)
        ce = ce_on_grid(ab, lams)[0]                 # (n_lam, n_delta)
        assert np.all(np.diff(ce, axis=0) < 0.0)


def test_cor8iii_degenerate_cases_constant():
    # m = 0 and m = T: C_theta must not depend on lam at all.
    lams = np.linspace(1.0, 6.0, 25)
    gains = np.abs(noise()) + 1e-4
    losses = -np.abs(noise()) - 1e-4
    for r in (gains, losses):
        ab = ab_grid({"x": r}, np.array([0.40, 0.61, 1.00]), alpha=ALPHA)
        ce = ce_on_grid(ab, lams)[0]
        assert np.ptp(ce, axis=0).max() < 1e-12
        for d in (0.40, 1.00):
            direct = [certainty_equivalent(r, Theta(ALPHA, l, d))
                      for l in (1.0, 2.5, 6.0)]
            assert np.ptp(direct) < 1e-12


# ---------------- Cor. 8 (ii), property test 2: closed-form lam frontier

def test_cor8ii_lambda_star_closed_form_matches_numerical_crossing():
    # Calibrated pair: j has larger gains and larger losses than k, same
    # loss count, so lam* = (A_j - A_k)/(B_j - B_k) lands in (1, 50) at
    # every delta below and the ranking flips across it.
    T, m = 400, 80
    j = np.concatenate([np.full(m, -0.0105), np.full(T - m, 0.002)])
    k = np.concatenate([np.full(m, -0.0100), np.full(T - m, 0.001)])
    deltas = np.array([0.40, 0.61, 0.80, 1.00])
    ab = ab_grid({"j": j, "k": k}, deltas, alpha=ALPHA)
    ls = lambda_star(ab, "j", "k")
    assert np.array_equal(ls, lambda_star(ab, 0, 1), equal_nan=True)
    assert np.all(np.isfinite(ls)) and np.all(ls > 1.0)

    for d, l_closed in zip(deltas, ls):
        def g(lam, d=float(d)):
            return (cpt_functional(j, Theta(ALPHA, lam, d))
                    - cpt_functional(k, Theta(ALPHA, lam, d)))
        l_closed = float(l_closed)
        # exact crossing in V at the closed-form value
        assert abs(g(l_closed)) < 1e-15
        # numerical root reproduces the closed form
        l_num = brentq(g, 1.0, 50.0, xtol=1e-12)
        assert l_num == pytest.approx(l_closed, abs=1e-9)
        # ranking flips across the frontier (here B_j > B_k: j loses above)
        assert g(l_closed * 0.99) > 0.0 > g(l_closed * 1.01)


def test_cor8ii_equal_B_means_no_crossing():
    # Identical loss blocks give B_j = B_k exactly: lam* undefined and the
    # pair's ranking constant along the whole lam axis.
    losses = np.full(80, -0.01)
    j = np.concatenate([losses, np.full(320, 0.002)])
    k = np.concatenate([losses, np.full(320, 0.001)])
    deltas = np.array([0.40, 0.61, 1.00])
    ab = ab_grid({"j": j, "k": k}, deltas, alpha=ALPHA)
    assert np.all(np.isnan(lambda_star(ab, "j", "k")))
    V = v_on_grid(ab, np.linspace(1.0, 8.0, 30))
    assert np.all(V[0] - V[1] > 0.0)


# --------------------------- Definition 10 (corrected): distance to reversal

def test_delta_dagger_reversal_exists_and_brackets():
    sv, tr = shortvol(), trend()
    th1 = Theta(ALPHA, LAM, 1.0)
    # premise: shortvol wins at delta = 1 under TK92 (alpha, lam)
    assert cpt_functional(sv, th1) > cpt_functional(tr, th1)

    res = delta_dagger(sv, tr, alpha=ALPHA, lam=LAM)
    assert 0.0 < res.delta < 1.0

    def D(d):
        return (cpt_functional(sv, Theta(ALPHA, LAM, d))
                - cpt_functional(tr, Theta(ALPHA, LAM, d)))

    eps = 1e-3
    assert D(res.delta + eps) > 0.0          # above the frontier j wins
    if res.connected:
        assert D(res.delta - eps) < 0.0      # below it the ranking reverses

    with pytest.raises(ValueError):          # premise fails when swapped
        delta_dagger(tr, sv, alpha=ALPHA, lam=LAM)


def test_delta_dagger_empty_reversal_set_returns_zero():
    # First-order dominance: x beats x - c at every theta, so the reversal
    # set is empty and delta-dagger is 0 by convention.
    x = noise(seed=3)
    res = delta_dagger(x, x - 0.002, alpha=ALPHA, lam=LAM)
    assert res.delta == 0.0 and res.connected


def test_delta_dagger_semiparametric_runs():
    sv, tr = shortvol(T=1200, seed=10), trend(T=1200, seed=11)
    try:
        res = delta_dagger(sv, tr, alpha=ALPHA, lam=LAM, tail_frac=0.05)
    except ValueError:      # premise can flip under the adjusted tails
        res = delta_dagger(tr, sv, alpha=ALPHA, lam=LAM, tail_frac=0.05)
    assert 0.0 <= res.delta < 1.0
