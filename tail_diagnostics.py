"""Threshold choice for the GPD tails, made defensible rather than
guessed (checklist: "GPD threshold justified with a mean excess plot
saved in the repository").

The mean excess function e(u) = E[X - u | X > u] is the standard
peaks-over-threshold diagnostic. Above a threshold where the GPD holds,
e(u) is linear in u with slope xi / (1 - xi); below it, the plot bends.
So the honest threshold is where the plot becomes straight, and the
honest ``tail_frac`` is the fraction of the sample beyond it.

This module does three things:
  * compute the two-sided mean excess curves for a return series (the
    lower tail is handled by reflecting to -X, so both tails read as
    "exceedances above a threshold");
  * turn the eye-balled "where it goes straight" into a number, by
    scanning candidate thresholds and picking the one past which the
    curve is most linear (highest R^2 of e(u) on u), which yields a
    suggested ``tail_frac`` per side;
  * save the diagnostic figure with the chosen thresholds marked, so the
    repository carries the justification, not just the choice.

Everything here is a diagnostic that *informs* ``tail_frac``; it does not
run inside the map. The map still receives a single ``tail_frac`` the
author sets (and reports), now backed by this plot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cpt_core import mean_excess


__all__ = ["TailSuggestion", "mean_excess_two_sided", "suggest_tail_frac",
           "save_mean_excess_plot"]


# ---------------------------------------------------- two-sided curves

def mean_excess_two_sided(r, n_thresholds: int = 40, q_lo: float = 0.50,
                          q_hi: float = 0.98):
    """Mean excess curves for both tails of a return series.

    Returns ``(upper, lower)``, each a pair ``(u, e)`` of threshold levels
    and mean-excess values. The upper tail is the exceedances of X; the
    lower tail is the exceedances of -X (so a fat left tail shows up as an
    upward-sloping curve in the reflected variable), with thresholds
    reported back on the original return scale (negative side).
    """
    r = np.asarray(r, dtype=float)
    qs = np.linspace(q_lo, q_hi, n_thresholds)

    u_up = np.quantile(r, qs)
    _, e_up = mean_excess(r, thresholds=u_up)

    u_lo_refl = np.quantile(-r, qs)
    _, e_lo = mean_excess(-r, thresholds=u_lo_refl)
    u_lo = -u_lo_refl                      # back to the original (left) scale

    return (u_up, e_up), (u_lo, e_lo)


# ------------------------------------------------- linearity-based choice

def _r2_linear(x: np.ndarray, y: np.ndarray) -> float:
    """R^2 of an ordinary least-squares line y ~ a + b x. Returns 0 for
    degenerate inputs (constant x or fewer than 3 points)."""
    if x.size < 3 or np.ptp(x) == 0.0:
        return 0.0
    b, a = np.polyfit(x, y, 1)
    yhat = a + b * x
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0.0:
        return 0.0
    return 1.0 - ss_res / ss_tot


@dataclass(frozen=True)
class TailSuggestion:
    """Suggested tail treatment for one series. ``tail_frac`` is the
    fraction of the sample beyond the chosen threshold (the value to pass
    to the map); ``threshold`` is the level; ``r2`` is the linearity of
    the mean-excess curve past it; ``slope`` maps to the GPD shape via
    xi = slope / (1 + slope). ``side`` is 'upper' or 'lower'."""

    side: str
    threshold: float
    tail_frac: float
    r2: float
    slope: float

    @property
    def implied_xi(self) -> float:
        """xi implied by the mean-excess slope: slope = xi/(1-xi)."""
        s = self.slope
        return s / (1.0 + s)


def _suggest_one_side(u: np.ndarray, e: np.ndarray, sample_size: int,
                      exceed_counts: np.ndarray, *, min_frac: float,
                      max_frac: float, min_points: int) -> TailSuggestion:
    """Pick the threshold past which the mean-excess curve is most linear,
    among candidates whose tail fraction lies in [min_frac, max_frac].

    Scans each candidate start index, fits a line to the curve from there
    to the end, and scores it by R^2 with a mild penalty that prefers more
    tail data (fewer, noisier points inflate R^2 spuriously). ``side`` is
    filled in by the caller.
    """
    n = u.size
    best = None
    for i in range(n):
        frac = exceed_counts[i] / sample_size
        if frac > max_frac or frac < min_frac:
            continue
        seg_u, seg_e = u[i:], e[i:]
        if seg_u.size < min_points:
            continue
        r2 = _r2_linear(seg_u, seg_e)
        # prefer linear AND data-rich: small shrinkage toward larger frac
        score = r2 - 0.05 * (1.0 - frac / max_frac)
        if best is None or score > best[0]:
            slope = float(np.polyfit(seg_u, seg_e, 1)[0])
            best = (score, float(u[i]), float(frac), float(r2), slope)

    if best is None:                        # nothing in range: fall back
        i = int(np.argmax([_r2_linear(u[j:], e[j:]) for j in range(n)]))
        frac = exceed_counts[i] / sample_size
        slope = float(np.polyfit(u[i:], e[i:], 1)[0]) if n - i >= 2 else 0.0
        best = (0.0, float(u[i]), float(frac), _r2_linear(u[i:], e[i:]), slope)

    _, thr, frac, r2, slope = best
    return TailSuggestion(side="", threshold=thr, tail_frac=frac, r2=r2,
                          slope=slope)


def suggest_tail_frac(r, *, min_frac: float = 0.02, max_frac: float = 0.15,
                      min_points: int = 6, n_thresholds: int = 60):
    """Suggest a ``tail_frac`` for a return series from its mean-excess
    plot, one value per tail plus a single pooled recommendation.

    Returns ``(upper, lower, recommended)`` where the first two are
    ``TailSuggestion`` and ``recommended`` is a float: the larger of the
    two tail fractions, so both tails have at least ``min_points`` GPD
    observations (the map uses one symmetric ``tail_frac``).
    """
    r = np.asarray(r, dtype=float)
    n = r.size
    (u_up, e_up), (u_lo, e_lo) = mean_excess_two_sided(r, n_thresholds)

    # exceedance counts at each threshold, per side
    cnt_up = np.array([int(np.sum(r > u)) for u in u_up])
    cnt_lo = np.array([int(np.sum(r < u)) for u in u_lo])

    up = _suggest_one_side(u_up, e_up, n, cnt_up, min_frac=min_frac,
                           max_frac=max_frac, min_points=min_points)
    up = TailSuggestion("upper", up.threshold, up.tail_frac, up.r2, up.slope)

    # lower tail curve is indexed from least to most extreme in the
    # reflected variable; align counts by the same ordering
    lo = _suggest_one_side(u_lo[::-1], e_lo[::-1], n, cnt_lo[::-1],
                           min_frac=min_frac, max_frac=max_frac,
                           min_points=min_points)
    lo = TailSuggestion("lower", lo.threshold, lo.tail_frac, lo.r2, lo.slope)

    recommended = float(max(up.tail_frac, lo.tail_frac))
    return up, lo, recommended


# ------------------------------------------------------------- figure

def save_mean_excess_plot(samples: dict, outpath, *, min_frac: float = 0.02,
                          max_frac: float = 0.15, n_thresholds: int = 60):
    """Save the mean excess plot for a dict of return series, both tails,
    with the suggested thresholds marked. Returns a dict name ->
    (upper, lower, recommended) so the caller can report and pass the
    numbers on. This is the figure the checklist wants in the repository.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(samples)
    K = len(names)
    fig, axes = plt.subplots(K, 2, figsize=(9.0, 2.6 * K), squeeze=False)

    out = {}
    for row, name in enumerate(names):
        r = np.asarray(samples[name], dtype=float)
        (u_up, e_up), (u_lo, e_lo) = mean_excess_two_sided(r, n_thresholds)
        up, lo, rec = suggest_tail_frac(r, min_frac=min_frac,
                                        max_frac=max_frac,
                                        n_thresholds=n_thresholds)
        out[name] = (up, lo, rec)

        ax = axes[row][0]
        ax.plot(u_up, e_up, lw=1.3)
        ax.axvline(up.threshold, color="C3", ls="--", lw=1.0)
        ax.set_title(f"{name}: upper tail "
                     rf"($\hat\xi\approx{up.implied_xi:.2f}$, "
                     rf"frac$={up.tail_frac:.3f}$)")
        ax.set_xlabel("threshold $u$")
        ax.set_ylabel(r"mean excess $e(u)$")

        ax = axes[row][1]
        # plot the left tail in the reflected variable so "up and to the
        # right" reads as heavier tail, matching the upper-tail panel
        ax.plot(-u_lo, e_lo, lw=1.3, color="C1")
        ax.axvline(-lo.threshold, color="C3", ls="--", lw=1.0)
        ax.set_title(f"{name}: lower tail "
                     rf"($\hat\xi\approx{lo.implied_xi:.2f}$, "
                     rf"frac$={lo.tail_frac:.3f}$)")
        ax.set_xlabel("threshold $-u$ (reflected)")
        ax.set_ylabel(r"mean excess $e(u)$")

    fig.suptitle("Mean excess plots and suggested GPD thresholds", y=1.0)
    fig.tight_layout()
    from pathlib import Path
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath)
    plt.close(fig)
    return out
