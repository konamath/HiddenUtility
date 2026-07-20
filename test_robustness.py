"""Tests for robustness.py: monthly aggregation compounds (does not sum),
the reference-point shift via deviations is exact against the core's own
r0 handling, each r0 specification runs and reports m/T, and the daily vs
monthly comparison produces two rows with sane shapes.
"""

import numpy as np
import pandas as pd
import pytest

from cpt_core import Theta, certainty_equivalent
from robustness import (frequency_robustness, reference_point_robustness,
                        reference_series, robustness_table, to_monthly,
                        _demean_by_reference)


def _panel(T=1500, seed=0):
    idx = pd.bdate_range("2001-01-02", periods=T)
    rng = np.random.default_rng(seed)
    sv = np.where(rng.random(T) < 0.02,
                  rng.normal(-0.035, 2e-3, T), rng.normal(0.001, 2e-4, T))
    tr = np.where(rng.random(T) < 0.02,
                  rng.normal(0.030, 2e-3, T), rng.normal(-0.0005, 2e-4, T))
    ns = rng.standard_t(5, T) * 0.01
    return pd.DataFrame({"shortvol": sv, "trend": tr, "noise": ns}, index=idx)


# ---------------------------------------------------------- aggregation

def test_monthly_compounds_not_sums():
    # A hand case: two days of +10% compound to +21%, not +20%.
    idx = pd.to_datetime(["2001-01-02", "2001-01-03"])
    p = pd.DataFrame({"x": [0.10, 0.10]}, index=idx)
    m = to_monthly(p)
    assert len(m) == 1
    assert m["x"].iloc[0] == pytest.approx(0.21, abs=1e-12)


def test_monthly_index_is_month_stamped():
    p = _panel(T=500)
    m = to_monthly(p)
    # roughly 500 business days ~ 24 months
    assert 20 <= len(m) <= 26
    assert isinstance(m.index, pd.DatetimeIndex)
    assert m.index.is_monotonic_increasing


def test_monthly_requires_datetime_index():
    p = _panel(T=100).reset_index(drop=True)
    with pytest.raises(ValueError):
        to_monthly(p)


# ------------------------------------------- reference shift is exact

def test_deviation_shift_matches_core_r0():
    # Evaluating deviations (r - r0) at reference 0 equals evaluating levels
    # at reference r0, because CPT depends on r and r0 only through r - r0.
    # In the certainty equivalent this holds up to the reference re-added by
    # the inverse value function: C(levels; r0) = C(deviations; 0) + r0. The
    # map uses V (and argmax/frontier are r0-shift invariant), so this is
    # exactly the identity the robustness path relies on.
    p = _panel(T=800)
    r0 = 0.0005
    dev = _demean_by_reference(p, r0)
    th = Theta(0.88, 2.25, 0.61)
    for c in p.columns:
        ce_dev = certainty_equivalent(dev[c].to_numpy(), th, r0=0.0)
        ce_lvl = certainty_equivalent(p[c].to_numpy(), th, r0=r0)
        assert ce_dev + r0 == pytest.approx(ce_lvl, abs=1e-12)


def test_habit_reference_is_causal_and_burns_in():
    p = _panel(T=600)
    r0 = reference_series(p, "habit", habit_window=252)
    # first 252 rows have no full trailing window -> NaN -> dropped by demean
    dev = _demean_by_reference(p, r0)
    assert len(dev) == len(p) - 252
    # perturbing a future return must not change an earlier deviation
    p2 = p.copy()
    p2.iloc[400:] += 0.05
    r0b = reference_series(p2, "habit", habit_window=252)
    dev_b = _demean_by_reference(p2, r0b)
    common = dev.index.intersection(dev_b.index)
    early = common[common < p.index[400]]
    assert np.allclose(dev.loc[early, "shortvol"].to_numpy(),
                       dev_b.loc[early, "shortvol"].to_numpy(),
                       atol=0.0, rtol=0.0)


def test_benchmark_reference_zeroes_the_benchmark():
    p = _panel(T=500)
    r0 = reference_series(p, "benchmark", benchmark="noise")
    dev = _demean_by_reference(p, r0)
    # the benchmark minus itself is identically zero
    assert np.allclose(dev["noise"].to_numpy(), 0.0, atol=1e-15)


def test_reference_series_validation():
    p = _panel(T=200)
    with pytest.raises(ValueError):
        reference_series(p, "rf")                     # no rf provided
    with pytest.raises(ValueError):
        reference_series(p, "benchmark", benchmark="nope")
    with pytest.raises(ValueError):
        reference_series(p, "unknown")


# ---------------------------------------------- end-to-end robustness

def test_reference_point_robustness_runs_all_specs():
    p = _panel(T=1200)
    rf = pd.Series(np.full(len(p), 0.0002), index=p.index)
    rows = reference_point_robustness(
        p, rf=rf, benchmark="noise",
        deltas=np.linspace(0.4, 1.0, 20), lams=np.linspace(1.0, 3.0, 20),
        n_boot=30, seed=0)
    specs = {r.spec for r in rows}
    assert specs == {"r0=zero", "r0=rf", "r0=habit", "r0=benchmark"}
    for r in rows:
        assert 0.0 <= r.delta_dagger <= 1.0
        assert 0.0 <= r.undecided_share <= 1.0
        assert set(r.m_over_T) == {"shortvol", "trend", "noise"}


def test_reference_robustness_skips_unavailable_specs():
    p = _panel(T=800)
    rows = reference_point_robustness(
        p, deltas=np.linspace(0.4, 1.0, 15), lams=np.linspace(1.0, 3.0, 15),
        n_boot=20, seed=1)                            # no rf, no benchmark
    specs = {r.spec for r in rows}
    assert "r0=zero" in specs and "r0=habit" in specs
    assert "r0=rf" not in specs and "r0=benchmark" not in specs


def test_frequency_robustness_daily_and_monthly():
    p = _panel(T=2000)
    rows = frequency_robustness(
        p, deltas=np.linspace(0.4, 1.0, 20), lams=np.linspace(1.0, 3.0, 20),
        n_boot=30, seed=0)
    assert [r.spec for r in rows] == ["freq=daily", "freq=monthly"]
    daily, monthly = rows
    assert daily.n > monthly.n                        # fewer months than days
    assert 0.0 <= monthly.delta_dagger <= 1.0


def test_robustness_table_is_tidy():
    p = _panel(T=900)
    rows = reference_point_robustness(
        p, deltas=np.linspace(0.4, 1.0, 15), lams=np.linspace(1.0, 3.0, 15),
        n_boot=20, seed=2)
    tab = robustness_table(rows)
    assert "Specification" in tab.columns
    assert r"$\delta^\dagger$" in tab.columns
    assert len(tab) == len(rows)
