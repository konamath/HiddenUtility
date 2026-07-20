"""Robustness exercises (Section 7), in the order the context ranks them:
the reference point first (most consequential, least discussed), then
temporal aggregation. Each exercise reruns the headline objects under a
specification change and reports how they move, which is exactly what the
Section 7 [Results] placeholders in the paper need.

What is reported per specification:
  * delta-dagger for the headline pair (distance to reversal), and
  * the undecided share of the map (familywise-error-controlled),
both against the baseline (r0 = 0, daily). A result that survives is one
where delta-dagger stays on the same side of the elicited range and the
gray share does not collapse or explode.

Design notes tied to the math:
  * Reference point enters only through m (the loss count) and the
    magnitudes |r - r0|; the A,B factorization and the whole map still
    hold, so each r0 is just a different pair of A,B tables (Remark after
    Corollary 8). We therefore report m/T under each r0, because loss
    aversion is identified only where gains and losses coexist.
  * Monthly aggregation compounds daily returns within calendar months
    (not a sum: (1+r) product - 1), because CPT is applied to realized
    returns and the realized monthly return is the compounded one. CPT is
    not invariant to this aggregation (the tails at the two frequencies
    are different objects), which is the honest point of the exercise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cpt_infer import undecided_map
from cpt_map import delta_dagger
from pipeline import ALPHA_TK, LAM_TK, _pick_headline_pair


# ---------------------------------------------------------- aggregation

def to_monthly(panel: pd.DataFrame) -> pd.DataFrame:
    """Compound an aligned daily-returns panel to monthly returns:
    within each calendar month, (1 + r) product minus 1, per column. The
    index must be a DatetimeIndex. Months with no observations drop out.
    """
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise ValueError("panel must have a DatetimeIndex to aggregate")
    grp = (1.0 + panel).groupby(panel.index.to_period("M"))
    monthly = grp.prod() - 1.0
    monthly.index = monthly.index.to_timestamp()
    return monthly


# ------------------------------------------------- reference-point series

def reference_series(panel: pd.DataFrame, kind: str, *,
                     rf: pd.Series | None = None,
                     benchmark: str | None = None,
                     habit_window: int = 252) -> pd.DataFrame | float:
    """Return the r0 specification to pass downstream.

    kind='zero'      : r0 = 0 (baseline); returns the float 0.0.
    kind='rf'        : r0 = risk-free rate, aligned to the panel index.
    kind='habit'     : r0 = trailing rolling mean of each strategy's own
                       return (a per-column, time-varying r0), strictly
                       causal (shifted one step).
    kind='benchmark' : r0 = the named column's return (active shapes).

    For 'zero' the caller uses the scalar path; the other three return a
    frame aligned to ``panel`` (per-date, and for 'habit' per-column).
    """
    if kind == "zero":
        return 0.0
    if kind == "rf":
        if rf is None:
            raise ValueError("kind='rf' needs a risk-free series")
        rf = rf.reindex(panel.index)
        if rf.isna().any():
            raise ValueError("risk-free series does not cover the panel dates")
        return pd.DataFrame({c: rf.to_numpy() for c in panel.columns},
                            index=panel.index)
    if kind == "habit":
        r0 = panel.rolling(habit_window, min_periods=habit_window).mean().shift(1)
        return r0
    if kind == "benchmark":
        if benchmark is None or benchmark not in panel.columns:
            raise ValueError("kind='benchmark' needs a valid column name")
        b = panel[benchmark]
        return pd.DataFrame({c: b.to_numpy() for c in panel.columns},
                            index=panel.index)
    raise ValueError(f"unknown reference kind {kind!r}")


def _demean_by_reference(panel: pd.DataFrame, r0) -> pd.DataFrame:
    """Fold a (possibly time-varying, per-column) r0 into the returns as
    deviations r - r0, so the downstream map can run at r0 = 0 on the
    deviations. This is exact: the CPT value function depends on r and r0
    only through r - r0 (Eq. 1), so evaluating deviations at reference 0
    equals evaluating levels at reference r0.

    A scalar r0 (the 'zero' or a constant case) broadcasts. A frame r0
    must match the panel's shape and index; rows without a defined r0
    (habit burn-in) are dropped.
    """
    if np.isscalar(r0):
        return panel - float(r0)
    r0 = r0.reindex(panel.index)
    dev = panel - r0
    return dev.dropna(how="any")


# --------------------------------------------------------------- results

@dataclass(frozen=True)
class RobustnessRow:
    """One specification's outcome."""

    spec: str
    delta_dagger: float
    dd_connected: bool
    undecided_share: float
    headline_pair: tuple[str, str]
    n: int
    m_over_T: dict[str, float]


def _run_one(panel_dev: pd.DataFrame, spec: str, *, deltas, lams,
             mean_block_length, n_boot, level, tail_frac, seed
             ) -> RobustnessRow:
    """Run the map + delta-dagger on a deviation panel (already at r0 = 0)."""
    samples = {c: panel_dev[c].to_numpy() for c in panel_dev.columns}
    inf = undecided_map(samples, deltas=deltas, lams=lams, alpha=ALPHA_TK,
                        mean_block_length=mean_block_length, n_boot=n_boot,
                        level=level, tail_frac=tail_frac, seed=seed)
    j, k = _pick_headline_pair(panel_dev)
    rj, rk = panel_dev[j].to_numpy(), panel_dev[k].to_numpy()
    try:
        dd = delta_dagger(rj, rk, alpha=ALPHA_TK, lam=LAM_TK, tail_frac=tail_frac)
        pair = (j, k)
    except ValueError:
        dd = delta_dagger(rk, rj, alpha=ALPHA_TK, lam=LAM_TK, tail_frac=tail_frac)
        pair = (k, j)
    m_over_T = {c: float(np.mean(panel_dev[c].to_numpy() < 0.0))
                for c in panel_dev.columns}
    return RobustnessRow(spec=spec, delta_dagger=dd.delta,
                         dd_connected=dd.connected,
                         undecided_share=inf.undecided_share,
                         headline_pair=pair, n=len(panel_dev),
                         m_over_T=m_over_T)


def reference_point_robustness(panel: pd.DataFrame, *, rf=None,
                               benchmark=None, deltas=None, lams=None,
                               mean_block_length=10.0, n_boot=200, level=0.05,
                               tail_frac=None, seed=0,
                               kinds=("zero", "rf", "habit", "benchmark")
                               ) -> list[RobustnessRow]:
    """Rerun the headline objects under each reference-point specification
    available given the inputs (rf and/or benchmark may be omitted). The
    panel is the vol-targeted, aligned panel from the pipeline."""
    deltas = np.linspace(0.30, 1.00, 60) if deltas is None else np.asarray(deltas)
    lams = np.linspace(1.00, 4.00, 60) if lams is None else np.asarray(lams)
    rows: list[RobustnessRow] = []
    for kind in kinds:
        if kind == "rf" and rf is None:
            continue
        if kind == "benchmark" and (benchmark is None
                                    or benchmark not in panel.columns):
            continue
        r0 = reference_series(panel, kind, rf=rf, benchmark=benchmark)
        dev = _demean_by_reference(panel, r0)
        rows.append(_run_one(dev, f"r0={kind}", deltas=deltas, lams=lams,
                             mean_block_length=mean_block_length,
                             n_boot=n_boot, level=level, tail_frac=tail_frac,
                             seed=seed))
    return rows


def frequency_robustness(panel: pd.DataFrame, *, deltas=None, lams=None,
                         mean_block_length_daily=10.0,
                         mean_block_length_monthly=3.0, n_boot=200,
                         level=0.05, tail_frac=None, seed=0
                         ) -> list[RobustnessRow]:
    """Compare the map at daily vs monthly frequency (r0 = 0). Monthly
    compounds within calendar months. The block length is smaller at
    monthly frequency because there are far fewer, less autocorrelated
    observations; both are reported. tail_frac is passed through, but note
    a short monthly sample may not support a GPD fit, in which case pass
    tail_frac=None for the monthly leg (the caller decides)."""
    deltas = np.linspace(0.30, 1.00, 60) if deltas is None else np.asarray(deltas)
    lams = np.linspace(1.00, 4.00, 60) if lams is None else np.asarray(lams)

    daily_dev = _demean_by_reference(panel, 0.0)
    rows = [_run_one(daily_dev, "freq=daily", deltas=deltas, lams=lams,
                     mean_block_length=mean_block_length_daily, n_boot=n_boot,
                     level=level, tail_frac=tail_frac, seed=seed)]

    monthly = to_monthly(panel)
    monthly_dev = _demean_by_reference(monthly, 0.0)
    # A GPD tail needs >= 30 exceedances; a monthly sample rarely does, so
    # default the monthly leg to the empirical measure unless the caller
    # explicitly kept tail_frac and the sample is long enough.
    tf_month = tail_frac
    if tail_frac is not None and len(monthly_dev) * tail_frac < 30:
        tf_month = None
    rows.append(_run_one(monthly_dev, "freq=monthly", deltas=deltas, lams=lams,
                         mean_block_length=mean_block_length_monthly,
                         n_boot=n_boot, level=level, tail_frac=tf_month,
                         seed=seed))
    return rows


def robustness_table(rows: list[RobustnessRow]) -> pd.DataFrame:
    """Tidy the robustness rows into a frame for reporting / to_latex."""
    return pd.DataFrame([{
        "Specification": r.spec,
        r"$\delta^\dagger$": round(r.delta_dagger, 3),
        "Connected": r.dd_connected,
        "Gray share": round(r.undecided_share, 3),
        "Headline pair": " vs ".join(r.headline_pair),
        "$N$": r.n,
    } for r in rows])
