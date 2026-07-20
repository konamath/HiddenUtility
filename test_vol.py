"""Tests for vol.py. The one that matters is causality: the scaled return
at date t must not move when the raw series at t or later is perturbed.
If it does, the volatility target is peeking at the present or future and
the whole map is invalid (trap 5.1). The rest check that the target is
actually hit, that alignment is a clean intersection, and that the
degenerate guards behave.
"""

import numpy as np
import pandas as pd
import pytest

from vol import (align_panel, ex_ante_vol, target_vol, target_vol_panel,
                 TRADING_DAYS)


def _series(n=800, seed=0, mu=0.0003, sigma=0.011):
    idx = pd.bdate_range("2001-01-02", periods=n)
    r = np.random.default_rng(seed).normal(mu, sigma, n)
    return pd.Series(r, index=idx)


# ----------------------------------------------------- causality (core)

def test_scaling_is_strictly_causal():
    # Perturb the raw return at position t and everything after; the scaled
    # series at and before t must be byte-identical up to t-1, and at t it
    # must be unchanged too (scale_t uses vol_{t-1}, which sees only < t).
    r = _series()
    window = 63
    base = target_vol(r, window=window, clip_quantile=None)

    t = 400
    r2 = r.copy()
    r2.iloc[t:] += 0.05                       # shock the present and future

    s1 = target_vol(r, window=window, clip_quantile=None)
    s2 = target_vol(r2, window=window, clip_quantile=None)

    common = s1.index.intersection(s2.index)
    upto = common[common <= r.index[t - 1]]
    # scaled values dated <= t-1 cannot have changed
    assert np.allclose(s1.loc[upto].to_numpy(), s2.loc[upto].to_numpy(),
                       atol=0.0, rtol=0.0)

    # the scale applied AT t depends only on vol_{t-1}; the scaled value at t
    # equals (perturbed raw at t) * (unchanged scale at t). Check the scale
    # is identical by dividing out the raw.
    date_t = r.index[t]
    if date_t in s1.index and date_t in s2.index:
        scale1 = s1.loc[date_t] / r.loc[date_t]
        scale2 = s2.loc[date_t] / r2.loc[date_t]
        assert scale1 == pytest.approx(scale2, rel=0, abs=1e-15)


def test_ex_ante_vol_sees_only_the_past():
    r = _series(n=300)
    v = ex_ante_vol(r, window=63)
    # vol at position i must equal the plain rolling std ending at i-1
    plain = r.rolling(63).std(ddof=1)
    assert np.allclose(v.iloc[64:].to_numpy(),
                       plain.shift(1).iloc[64:].to_numpy(), equal_nan=False)
    # the first `window` entries are NaN (no full trailing window, plus the
    # one-step shift)
    assert v.iloc[:63].isna().all()


# ------------------------------------------------------- target is hit

def test_realized_vol_matches_target():
    # After ex ante targeting, realized annualized vol should be near the
    # target. Not exact: the scale uses lagged vol, so realized differs by
    # the vol-of-vol, but it should be in the right neighborhood.
    r = _series(n=4000, sigma=0.02)
    target = 0.10
    s = target_vol(r, target_ann=target, window=63, clip_quantile=None)
    realized = s.std(ddof=1) * np.sqrt(TRADING_DAYS)
    assert realized == pytest.approx(target, rel=0.15)


def test_target_scales_linearly_out():
    # Doubling the target doubles every scaled return (same dates).
    r = _series()
    a = target_vol(r, target_ann=0.10, window=63, clip_quantile=None)
    b = target_vol(r, target_ann=0.20, window=63, clip_quantile=None)
    common = a.index.intersection(b.index)
    assert np.allclose(b.loc[common].to_numpy(),
                       2.0 * a.loc[common].to_numpy(), rtol=1e-12)


# ------------------------------------------------------------ alignment

def test_align_panel_is_intersection_in_order():
    a = _series(n=300, seed=1)
    b = _series(n=300, seed=2).iloc[10:]          # starts 10 days later
    c = _series(n=300, seed=3).iloc[:-5]          # ends 5 days earlier
    panel = align_panel({"a": a, "b": b, "c": c})
    assert list(panel.columns) == ["a", "b", "c"]
    expected = a.index.intersection(b.index).intersection(c.index)
    assert panel.index.equals(expected)
    assert not panel.isna().any().any()


def test_align_rejects_duplicate_dates():
    a = _series(n=100)
    bad = pd.concat([a, a.iloc[[50]]]).sort_index()   # one duplicated date
    with pytest.raises(ValueError):
        align_panel({"a": bad})


def test_align_rejects_disjoint():
    a = _series(n=100)
    b = _series(n=100)
    b.index = pd.bdate_range("2050-01-03", periods=100)  # no overlap
    with pytest.raises(ValueError):
        align_panel({"a": a, "b": b})


# ------------------------------------------------------- panel targeting

def test_target_vol_panel_stays_aligned():
    panel = align_panel({"x": _series(seed=1), "y": _series(seed=2),
                         "z": _series(seed=3)})
    scaled = target_vol_panel(panel, target_ann=0.10, window=63,
                              clip_quantile=None)
    assert list(scaled.columns) == ["x", "y", "z"]
    assert not scaled.isna().any().any()
    assert scaled.index.is_monotonic_increasing
    # burn-in trimmed equally: all columns start on the same date
    assert len(scaled) == len(panel) - 63


def test_panel_requires_prior_alignment():
    panel = align_panel({"x": _series(seed=1), "y": _series(seed=2)})
    panel.iloc[3, 0] = np.nan
    with pytest.raises(ValueError):
        target_vol_panel(panel)


def test_clip_quantile_tames_flat_patch():
    # Inject a flat patch (zero vol) and confirm the scale stays finite
    # with clipping on, and would blow up without it.
    r = _series(n=600).copy()
    r.iloc[100:180] = 0.0                         # dead window -> vol -> 0
    with_clip = target_vol(r, window=63, clip_quantile=0.05)
    assert np.isfinite(with_clip.to_numpy()).all()
    no_clip = target_vol(r, window=63, clip_quantile=None)
    # without clipping, some scaled values explode (vol ~ 0 in denominator)
    assert np.nanmax(np.abs(no_clip.to_numpy())) > \
        10 * np.nanmax(np.abs(with_clip.to_numpy()))
