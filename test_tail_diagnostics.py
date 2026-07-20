"""Tests for tail_diagnostics. The theory anchors: the mean excess plot is
flat for an exponential (xi = 0) and linear with slope xi/(1-xi) for a
GPD, so the implied xi recovered from the slope must match the true xi.
Plus: the two-sided curves separate a skewed series' tails, the suggested
tail_frac lands in the requested band, and the figure is written.
"""

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import genpareto

from tail_diagnostics import (mean_excess_two_sided, save_mean_excess_plot,
                              suggest_tail_frac)


# --------------------------------------------------- theory anchors

def test_implied_xi_recovers_gpd_shape():
    # A genuine GPD upper tail: the mean-excess slope must imply the true
    # xi via xi = slope/(1+slope). Use a positive series so the upper tail
    # is the GPD and pick a generous max_frac to include the fitted region.
    true_xi = 0.30
    x = genpareto.rvs(c=true_xi, scale=1.0, size=20000,
                      random_state=np.random.default_rng(0))
    up, _, _ = suggest_tail_frac(x, min_frac=0.05, max_frac=0.40)
    assert up.implied_xi == pytest.approx(true_xi, abs=0.10)
    assert up.r2 > 0.9                         # genuinely linear


def test_exponential_gives_flat_mean_excess():
    # Exponential: e(u) constant, so the fitted slope ~ 0 and implied xi ~ 0.
    x = np.random.default_rng(1).exponential(scale=2.0, size=20000)
    up, _, _ = suggest_tail_frac(x, min_frac=0.05, max_frac=0.40)
    assert abs(up.slope) < 0.15
    assert abs(up.implied_xi) < 0.15


# --------------------------------------------------- two-sided behavior

def test_two_sided_separates_tails_of_skewed_series():
    # Negatively skewed: rare large negative moves, small positive ones.
    rng = np.random.default_rng(2)
    r = rng.normal(0.001, 0.002, 5000)
    crash = rng.random(5000) < 0.02
    r[crash] = rng.normal(-0.05, 0.005, int(crash.sum()))
    (u_up, e_up), (u_lo, e_lo) = mean_excess_two_sided(r)
    # left tail reaches more extreme (more negative) levels than the right
    assert u_lo.min() < 0.0 < u_up.max()
    assert abs(u_lo.min()) > u_up.max()        # heavier on the left


def test_suggested_tail_frac_in_band():
    r = np.random.default_rng(3).standard_t(4, 6000) * 0.01
    up, lo, rec = suggest_tail_frac(r, min_frac=0.02, max_frac=0.15)
    for s in (up, lo):
        assert 0.02 <= s.tail_frac <= 0.15 + 1e-9
    assert rec == pytest.approx(max(up.tail_frac, lo.tail_frac))
    assert up.side == "upper" and lo.side == "lower"


def test_recommended_is_max_of_two_sides():
    # The map uses one symmetric tail_frac; the recommendation must cover
    # the thicker-fraction side so both tails keep enough GPD points.
    r = np.random.default_rng(4).standard_t(3, 8000) * 0.01
    up, lo, rec = suggest_tail_frac(r)
    assert rec >= up.tail_frac - 1e-12
    assert rec >= lo.tail_frac - 1e-12


# ------------------------------------------------------------- figure

def test_save_mean_excess_plot_writes_file_and_reports(tmp_path):
    rng = np.random.default_rng(5)
    samples = {
        "shortvol": np.where(rng.random(3000) < 0.02,
                             rng.normal(-0.035, 2e-3, 3000),
                             rng.normal(0.001, 2e-4, 3000)),
        "noise": rng.standard_t(5, 3000) * 0.01,
    }
    out = save_mean_excess_plot(samples, tmp_path / "mean_excess.pdf")
    assert (tmp_path / "mean_excess.pdf").exists()
    assert set(out) == {"shortvol", "noise"}
    for name, (up, lo, rec) in out.items():
        assert 0.0 < rec < 0.2
        assert up.threshold > lo.threshold     # upper level above lower
