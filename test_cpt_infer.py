"""Tests for cpt_infer: the resampling engine, the fast A, B path
against the reference implementation, the z statistic on a hand
checkable case, Romano and Wolf on crafted inputs, and end to end
behavior: a planted winner gets decided, a true tie stays gray."""

import numpy as np
import pytest

from cpt_map import _prepare, ab_coefficients
from cpt_infer import (_ab_fast, _weight_increments, _z_statistics,
                       romano_wolf, stationary_bootstrap_indices,
                       undecided_map)

ALPHA = 0.88


# ------------------------------------------------------------- resampling

def test_stationary_indices_shape_range_reproducibility_blocks():
    T, b = 5000, 20.0
    idx1 = stationary_bootstrap_indices(T, b, np.random.default_rng(7))
    idx2 = stationary_bootstrap_indices(T, b, np.random.default_rng(7))
    assert idx1.shape == (T,)
    assert idx1.min() >= 0 and idx1.max() < T
    assert np.array_equal(idx1, idx2)
    breaks = int(np.sum(idx1[1:] != (idx1[:-1] + 1) % T)) + 1
    assert T / b / 2 < breaks < 2 * T / b      # block count around T / b
    with pytest.raises(ValueError):
        stationary_bootstrap_indices(T, 0.5, np.random.default_rng(0))


# ---------------------------------------------------- fast A, B identity

def test_fast_ab_equals_reference_including_degenerate_m():
    deltas = np.array([0.40, 0.61, 1.00])
    rng = np.random.default_rng(0)
    cases = [rng.standard_t(5, 300) * 0.01,
             np.abs(rng.normal(size=200)) * 0.01 + 1e-4,     # m = 0
             -np.abs(rng.normal(size=200)) * 0.01 - 1e-4]    # m = T
    for r in cases:
        U = _weight_increments(r.size, deltas)
        a, m = _prepare(r, ALPHA, 0.0, None)
        A, B = _ab_fast(a, m, U)
        for di, d in enumerate(deltas):
            Aref, Bref = ab_coefficients(r, ALPHA, float(d))
            assert A[di] == pytest.approx(Aref, rel=1e-11, abs=1e-16)
            assert B[di] == pytest.approx(Bref, rel=1e-11, abs=1e-16)


# ------------------------------------------------------- z, hand checked

def test_z_statistic_hand_computed():
    # K = 2, one delta, one lam: z is the observed lead over the
    # bootstrap standard deviation of the lead; zb is centered.
    A0 = np.array([[2.0], [1.0]])
    B0 = np.array([[0.5], [0.5]])
    lams = np.array([2.0])                     # V0 = [1.0, 0.0], winner 0
    Ab = np.array([[[2.1], [1.0]],
                   [[1.9], [1.0]],
                   [[2.0], [1.2]],
                   [[2.0], [0.8]]])
    Bb = np.full((4, 2, 1), 0.5)
    winner = np.zeros((1, 1), dtype=int)
    z, zb = _z_statistics(A0, B0, Ab, Bb, lams, winner)
    leads_b = np.array([1.1, 0.9, 0.8, 1.2])   # V_b(winner) - V_b(rival)
    se = np.std(leads_b, ddof=1)
    assert z[0, 0] == pytest.approx(1.0 / se)
    assert np.allclose(zb[:, 0, 0], (leads_b - 1.0) / se)


def test_z_statistic_identical_strategies_never_decided():
    # se = 0 pairs collapse to t = 0 on both sides: undecidable, no NaN.
    A0 = np.array([[1.0], [1.0]])
    B0 = np.array([[0.2], [0.2]])
    Ab = np.tile(A0, (5, 1, 1))
    Bb = np.tile(B0, (5, 1, 1))
    z, zb = _z_statistics(A0, B0, Ab, Bb, np.array([1.5]),
                          np.zeros((1, 1), dtype=int))
    assert z[0, 0] == 0.0
    assert np.all(zb == 0.0)


# ----------------------------------------------------------- Romano-Wolf

def test_romano_wolf_step_down_on_crafted_inputs():
    rng = np.random.default_rng(1)
    zb = rng.standard_normal((2000, 2))
    decided, crits = romano_wolf(np.array([5.0, 0.1]), zb, level=0.05)
    assert decided.tolist() == [True, False]
    assert len(crits) == 2 and crits[0] > crits[1]

    none_dec, c1 = romano_wolf(np.array([0.1, 0.2]), zb, level=0.05)
    assert not none_dec.any() and len(c1) == 1

    withnan, _ = romano_wolf(np.array([np.nan, 5.0]), zb, level=0.05)
    assert withnan.tolist() == [False, True]


# ------------------------------------------------------------ end to end

def _grid_kwargs(**over):
    kw = dict(deltas=np.array([0.50, 0.75, 1.00]),
              lams=np.array([1.00, 2.25, 4.00]), alpha=ALPHA,
              mean_block_length=10.0, n_boot=200, seed=3)
    kw.update(over)
    return kw


def test_planted_winner_is_decided():
    rng = np.random.default_rng(2)
    T = 600
    base = rng.standard_t(6, T) * 0.01
    samples = {"x": base + 0.004, "y": base - 0.001,
               "z": rng.standard_t(6, T) * 0.01}
    res = undecided_map(samples, **_grid_kwargs())
    assert res.winner.shape == res.decided.shape == (3, 3)
    assert np.all(res.winner == 0)
    assert res.decided[0, 2]                   # lam = 1, delta = 1
    assert res.undecided_share < 0.5
    assert res.n_failed == 0


def test_true_tie_stays_gray():
    rng = np.random.default_rng(4)
    T = 600
    base = rng.standard_t(6, T) * 0.01
    samples = {"a": base + rng.normal(0.0, 2e-4, T),
               "b": base + rng.normal(0.0, 2e-4, T)}
    res = undecided_map(samples, **_grid_kwargs(seed=5))
    assert res.undecided_share > 0.5


def test_level_monotonicity_same_draws():
    rng = np.random.default_rng(12)
    T = 500
    base = rng.standard_t(6, T) * 0.01
    samples = {"x": base + 0.003, "y": rng.standard_t(6, T) * 0.01}
    lo = undecided_map(samples, **_grid_kwargs(n_boot=100, seed=13,
                                               level=0.01))
    hi = undecided_map(samples, **_grid_kwargs(n_boot=100, seed=13,
                                               level=0.32))
    assert np.all(hi.decided | ~lo.decided)    # decided(1%) inside decided(32%)


def test_seed_reproducibility_and_input_checks():
    rng = np.random.default_rng(6)
    samples = {"a": rng.standard_t(5, 300) * 0.01,
               "b": rng.standard_t(5, 300) * 0.01}
    kw = _grid_kwargs(deltas=np.array([0.61, 1.00]),
                      lams=np.array([1.00, 2.25]), n_boot=50, seed=11)
    r1 = undecided_map(samples, **kw)
    r2 = undecided_map(samples, **kw)
    assert np.array_equal(r1.z, r2.z)
    assert np.array_equal(r1.decided, r2.decided)

    with pytest.raises(ValueError):
        undecided_map({"a": samples["a"]}, **kw)            # K < 2
    with pytest.raises(ValueError):
        undecided_map({"a": samples["a"], "b": samples["b"][:200]}, **kw)
    with pytest.raises(ValueError):
        undecided_map(samples, **_grid_kwargs(n_boot=1))    # n_boot < 2


def test_gpd_refit_inside_replicates_runs():
    rng = np.random.default_rng(8)
    samples = {"a": rng.standard_t(4, 800) * 0.01,
               "b": rng.standard_t(4, 800) * 0.01}
    res = undecided_map(samples, **_grid_kwargs(
        deltas=np.array([0.61, 1.00]), lams=np.array([1.00, 2.25]),
        n_boot=12, seed=9, tail_frac=0.05))
    assert np.isfinite(res.z).all()
    assert res.n_failed == 0
