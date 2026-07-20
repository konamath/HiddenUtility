"""Computational core of the Atlas of the Preference Space.

Equation references point to the paper (atlas.tex):
  Eq. (1) value function - Eq. (2) Prelec - Eq. (3) decision weights
  Eq. (4) CPT functional - Eq. (5) certainty equivalent - Eq. (6) amplification

The two parts almost everyone gets wrong, and how they are handled here:

  1. Eq. (3) - direction of accumulation. Losses (i <= m) accumulate from
     BELOW in w-: pi_i = w-(i/T) - w-((i-1)/T). Gains (i > m) accumulate
     from ABOVE (decumulative) in w+: pi_i = w+((T-i+1)/T) - w+((T-i)/T).
     Each block telescopes to w-(m/T) and w+(1-m/T); the sum differs from
     1 (subcertainty, Prop. 2). If both blocks accumulate from the same
     side, the best observation stops being overweighted and the map
     changes silently. Invariant that kills the bug: pi_T = w+(1/T) exactly.

  2. Sec. 3.2 - the empirical measure is replaced by a semiparametric one:
     empirical in the interior, GPD via peaks-over-threshold in both tails.
     The tail weights then apply to estimated quantiles (with standard
     errors), not to a single realization. Threshold justified by
     mean_excess(), not by guesswork.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import genpareto


# ---------------------------------------------------------------- preferences

@dataclass(frozen=True)
class Theta:
    """theta = (alpha, lam, delta). Optional `delta_minus` allows w- != w+
    (default: equal, one-parameter Prelec on both sides)."""

    alpha: float          # curvature of the value function, alpha in (0, 1]
    lam: float            # loss aversion, lam >= 1
    delta: float          # Prelec on gains (w+), delta > 0
    delta_minus: float | None = None   # Prelec on losses (w-)

    def __post_init__(self):
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if self.lam < 1.0:
            raise ValueError("lam must be >= 1")
        if self.delta <= 0.0 or (self.delta_minus is not None and self.delta_minus <= 0.0):
            raise ValueError("delta must be > 0")

    @property
    def dminus(self) -> float:
        return self.delta if self.delta_minus is None else self.delta_minus


# ------------------------------------------------------- elementary blocks

def prelec(p, delta: float):
    """w_delta(p) = exp{-(-ln p)^delta}, w(0) = 0.  [Eq. (2)]"""
    if delta <= 0.0:
        raise ValueError("delta must be > 0")
    arr = np.atleast_1d(np.asarray(p, dtype=float))
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("p must be in [0, 1]")
    out = np.zeros_like(arr)
    pos = arr > 0.0
    out[pos] = np.exp(-((-np.log(arr[pos])) ** delta))
    return float(out[0]) if np.ndim(p) == 0 else out


def value(x, theta: Theta, r0: float = 0.0):
    """v_theta of Eq. (1): power with a kink at r0, symmetric curvature."""
    d = np.asarray(x, dtype=float) - r0
    a = np.abs(d) ** theta.alpha
    return np.where(d >= 0.0, a, -theta.lam * a)


def value_inv(y, theta: Theta, r0: float = 0.0):
    """v_theta^{-1} of Eq. (5)."""
    y = np.asarray(y, dtype=float)
    mag = np.abs(y)
    return np.where(y >= 0.0,
                    r0 + mag ** (1.0 / theta.alpha),
                    r0 - (mag / theta.lam) ** (1.0 / theta.alpha))


def decision_weights(T: int, m: int, theta: Theta) -> np.ndarray:
    """pi_i of Eq. (3) over the ordered sample r_(1) <= ... <= r_(T).

    Losses (i <= m): cumulative from below in w-.
    Gains (i > m): decumulative from above in w+.
    The sum equals w-(m/T) + w+(1-m/T), in general != 1 (Prop. 2).
    """
    i = np.arange(1, T + 1)
    pi = np.empty(T, dtype=float)
    lo = i <= m
    pi[lo] = prelec(i[lo] / T, theta.dminus) - prelec((i[lo] - 1) / T, theta.dminus)
    hi = ~lo
    pi[hi] = prelec((T - i[hi] + 1) / T, theta.delta) - prelec((T - i[hi]) / T, theta.delta)
    return pi


# ------------------------------------------------------------ functional and CE

def cpt_functional(r, theta: Theta, r0: float = 0.0) -> float:
    """V_theta of Eq. (4) over the sample (sorts internally).
    m = #{t : r_t < r0}; a tie at r0 counts as a gain (cf. Eq. 1)."""
    q = np.sort(np.asarray(r, dtype=float))
    m = int(np.sum(q < r0))
    pi = decision_weights(q.size, m, theta)
    return float(pi @ value(q, theta, r0))


def certainty_equivalent(r, theta: Theta, r0: float = 0.0,
                         tail_frac: float | None = None) -> float:
    """C_theta of Eq. (5), in units of return.

    tail_frac=None : evaluation over the empirical measure.
    tail_frac=q    : semiparametric evaluation (Sec. 3.2) - the floor(q*T)
                     observations of each tail are replaced by GPD quantiles.
    """
    q = np.sort(np.asarray(r, dtype=float))
    if tail_frac is not None:
        q = semiparametric_quantiles(q, tail_frac)
    V = cpt_functional(q, theta, r0)
    return float(value_inv(V, theta, r0))


# -------------------------------------------------- semiparametric GPD tail

@dataclass(frozen=True)
class GPDFit:
    """POT fit of one tail. Asymptotic SEs valid for xi > -1/2."""

    threshold: float
    xi: float             # shape
    sigma: float          # scale
    n_exceed: int
    n_total: int

    @property
    def se_xi(self) -> float:
        return (1.0 + self.xi) / np.sqrt(self.n_exceed)

    @property
    def se_sigma(self) -> float:
        return self.sigma * np.sqrt(2.0 * (1.0 + self.xi) / self.n_exceed)


def fit_gpd_tail(x, threshold: float) -> GPDFit:
    """MLE of the GPD on the exceedances above `threshold` (upper tail).
    For the lower tail, pass -x and -threshold (Balkema-de Haan; Pickands)."""
    x = np.asarray(x, dtype=float)
    exc = x[x > threshold] - threshold
    if exc.size < 30:
        raise ValueError(f"{exc.size} exceedances (< 30): threshold too high")
    xi, _, sigma = genpareto.fit(exc, floc=0)
    return GPDFit(float(threshold), float(xi), float(sigma), int(exc.size), int(x.size))


def _gpd_quantile(fit: GPDFit, p_tail):
    """Tail quantile: solves P(X > q) = p_tail under POT (p_tail < k/T)."""
    s = np.asarray(p_tail, dtype=float) * fit.n_total / fit.n_exceed
    if abs(fit.xi) < 1e-9:                       # limit xi -> 0: exponential
        return fit.threshold - fit.sigma * np.log(s)
    return fit.threshold + (fit.sigma / fit.xi) * (s ** (-fit.xi) - 1.0)


def semiparametric_quantiles(r, tail_frac: float = 0.10) -> np.ndarray:
    """Adjusted order statistics (Sec. 3.2): empirical in the interior,
    GPD in both tails, evaluated at the plotting positions p_i = (i - 1/2)/T.

    Threshold = order statistic at the tail boundary, so the splice is
    continuous by construction (at s = 1 the GPD quantile is the threshold
    itself). Justify tail_frac with mean_excess(), not by guesswork.
    """
    q = np.sort(np.asarray(r, dtype=float))
    T = q.size
    k = int(np.floor(tail_frac * T))
    if k < 30:
        raise ValueError("tail with fewer than 30 points; raise T or tail_frac")
    p = (np.arange(T) + 0.5) / T
    lower = fit_gpd_tail(-q, threshold=-q[k])          # lower tail via -X
    upper = fit_gpd_tail(q, threshold=q[T - k - 1])
    out = q.copy()
    out[:k] = -_gpd_quantile(lower, p[:k])             # P(X <= q) = p  <=>  P(-X > -q) = p
    out[T - k:] = _gpd_quantile(upper, 1.0 - p[T - k:])
    return out


def mean_excess(x, thresholds=None):
    """e(u) = E[X - u | X > u], for the mean excess plot (threshold choice).
    GPD implies e(u) linear in u with slope xi/(1-xi); exponential: constant."""
    x = np.asarray(x, dtype=float)
    if thresholds is None:
        thresholds = np.quantile(x, np.linspace(0.50, 0.98, 40))
    e = np.array([np.mean(x[x > u] - u) for u in thresholds])
    return np.asarray(thresholds, dtype=float), e


# ------------------------------------------------------------------ Table 2

def amplification(T: int, delta: float) -> float:
    """A(T, delta) = T * exp{-(ln T)^delta}: ratio between the decision weight
    on the worst observation, pi_1 = w-(1/T), and its empirical probability
    1/T. [Eq. (6)]"""
    return float(T * np.exp(-np.log(T) ** delta))


if __name__ == "__main__":
    # Regenerates Table 2 of the paper - never type a number by hand (Sec. 9).
    import pandas as pd

    Ts = [250, 1250, 5000, 25000]
    deltas = [0.40, 0.61, 0.80]
    tab = pd.DataFrame({f"$\\delta={d:.2f}$": [amplification(T, d) for T in Ts]
                        for d in deltas}, index=pd.Index(Ts, name="$T$"))
    print(tab.to_latex(escape=False, float_format="%.1f"))
