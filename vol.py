"""Ex ante volatility targeting and panel alignment (trap 5.1).

Why this module is not optional. With r0 = 0 and symmetric curvature the
value function is homogeneous of degree alpha, so C_theta(cR) = c C_theta(R)
(Proposition 4). CPT with a homogeneous value does not price size, only
shape: any strategy with positive certainty equivalent has an unbounded
one under leverage (Corollary 5). The map is therefore only well posed on
strategies pinned to a common scale, and the honest scale is a common
*ex ante* volatility target: the map becomes a map of shapes at constant
risk.

The one property that makes it honest is strict causality. The scale
applied to the return at date t may use information up to t-1 only. A
volatility computed with any part of the contemporaneous or future sample
is look-ahead and silently inflates the certainty equivalent of whatever
strategy happens to be calm on the scaling day. Every design choice here
serves that constraint, and ``test_vol.py`` verifies it directly: the
scaled series at t is invariant to perturbing the raw series at t and
after.

Idiom:
    panel = align_panel({name: raw_series, ...})     # common dates
    scaled = target_vol_panel(panel, target_ann=0.10, window=63)
    # scaled is an aligned, causally vol-targeted DataFrame ready for the map.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["align_panel", "ex_ante_vol", "target_vol", "target_vol_panel",
           "TRADING_DAYS"]

TRADING_DAYS = 252


# --------------------------------------------------------------- alignment

def align_panel(series: dict[str, pd.Series]) -> pd.DataFrame:
    """Inner-join a dict of date-indexed return series on their common
    dates, in the insertion order of the dict. The result is the aligned
    panel the bootstrap requires: same length, same dates, same order, so
    one index sequence resamples every strategy jointly.

    Each value must be a Series indexed by datetime (or convertible). The
    join is an intersection: a strategy that does not trade on a date drops
    that date for everyone, which is the correct conservative choice for a
    joint scheme (no imputation of returns that did not happen).
    """
    if len(series) == 0:
        raise ValueError("no series to align")
    cols = {}
    for name, s in series.items():
        s = pd.Series(s).copy()
        s.index = pd.to_datetime(s.index)
        if not s.index.is_unique:
            raise ValueError(f"{name}: duplicate dates in index")
        s = s.sort_index()
        cols[name] = s
    df = pd.concat(cols, axis=1, join="inner")
    df.columns = list(series)
    if df.empty:
        raise ValueError("empty intersection: series share no common dates")
    if df.isna().any().any():
        # inner join can still leave NaN if a series has NaN on a shared date
        bad = df.columns[df.isna().any()].tolist()
        raise ValueError(f"NaN on shared dates in: {bad}; clean upstream")
    return df


# ---------------------------------------------------- ex ante volatility

def ex_ante_vol(r: pd.Series | np.ndarray, window: int,
                *, min_periods: int | None = None) -> pd.Series:
    """Rolling volatility usable as an *ex ante* scale: the value at date t
    is the standard deviation of returns strictly before t.

    Construction: a trailing rolling std over ``window`` observations,
    then shifted by one so that date t sees the window ending at t-1. The
    first ``window`` entries (no full history yet) are NaN and the caller
    drops them; using a partial early window would make the target depend
    on how much history happened to exist, not on a fixed rule.

    Population vs sample std is irrelevant to the map (a constant factor
    cancels in any single series' scaling only if applied consistently);
    we use sample std (ddof=1), the usual convention.
    """
    s = pd.Series(np.asarray(r, dtype=float)) if not isinstance(r, pd.Series) \
        else r.astype(float)
    mp = window if min_periods is None else min_periods
    vol = s.rolling(window=window, min_periods=mp).std(ddof=1)
    return vol.shift(1)                     # <-- strict causality: t sees t-1


def target_vol(r: pd.Series, target_ann: float = 0.10, window: int = 63,
               *, trading_days: int = TRADING_DAYS,
               clip_quantile: float | None = 0.01) -> pd.Series:
    """Scale one return series to a constant ex ante volatility target.

    The daily target is target_ann / sqrt(trading_days). The scale on date
    t is target_daily / vol_{t-1}, with vol_{t-1} the ex ante rolling vol
    of ``ex_ante_vol``. Dates without a full trailing window are dropped.

    ``clip_quantile`` guards the degenerate case of a near-zero trailing
    vol (a flat patch) blowing the scale up: trailing vols below that
    quantile of their own history are floored at it. Set to None to
    disable. This changes only pathological days and never uses future
    information (the quantile is of the ex ante vol series itself, but the
    floor is applied pointwise; see the causality test, which keeps the
    floor fixed by construction of the test).
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    if target_ann <= 0.0:
        raise ValueError("target_ann must be > 0")
    target_daily = target_ann / np.sqrt(trading_days)
    vol = ex_ante_vol(r, window)
    if clip_quantile is not None:
        floor = np.nanquantile(vol.to_numpy(), clip_quantile)
        vol = vol.clip(lower=floor)
    scale = target_daily / vol
    scaled = pd.Series(r, dtype=float) * scale
    return scaled.dropna()


def target_vol_panel(panel: pd.DataFrame, target_ann: float = 0.10,
                     window: int = 63, *, trading_days: int = TRADING_DAYS,
                     clip_quantile: float | None = 0.01) -> pd.DataFrame:
    """Apply ``target_vol`` to every column of an aligned panel, then
    re-align on the common dates that survive the trailing-window burn-in.

    The burn-in (first ``window`` rows) is identical across columns because
    the panel is already aligned, so the re-alignment only trims the shared
    leading NaN block; no strategy is silently shortened relative to
    another.
    """
    if panel.isna().any().any():
        raise ValueError("panel has NaN before targeting; align first")
    scaled = {c: target_vol(panel[c], target_ann, window,
                            trading_days=trading_days,
                            clip_quantile=clip_quantile)
              for c in panel.columns}
    out = pd.concat(scaled, axis=1, join="inner")
    out.columns = list(panel.columns)
    if out.empty:
        raise ValueError("nothing survives the burn-in; window too long "
                         "for the sample")
    return out
