"""Preference-space map on the A, B factorization (decision 6).

The map theta -> k*(theta) is built in V, not in C_theta: by Corollary 8
item (i), argmax_k V_theta(R_k) = argmax_k C_theta(R_k) at every theta,
so the certainty equivalent enters only at reporting time. With the
sample and (alpha, delta) fixed, Proposition 7 gives

    V(alpha, lam, delta) = A(delta) - lam * B(delta),
    A = sum_{i > m} pi_i a_i,    B = sum_{i <= m} pi_i a_i,
    a_i = |r_(i) - r0|^alpha,

so the delta axis costs two inner products per value of delta and the
lam axis is analytic: each column of the map is a straight line, the
pairwise frontiers are the closed-form graphs lam*_{jk}(delta) of
Eq. (8), and only delta-dagger (Definition 10) needs a root search, one
dimensional and in V.

Cost: O(K n_delta T) for the A, B tables plus O(K n_lam n_delta) for
the map itself, against O(K n_lam n_delta T) for naive evaluation of
the functional at every grid point.

Semiparametric idiom (decision 7): pass ``tail_frac`` once and the GPD
adjustment of Section 3.2 is applied once per strategy; everything
downstream runs on the adjusted order statistics. Inside a bootstrap
replicate, call ``ab_grid`` again on the resampled series with the same
``tail_frac``, so the tail fit is re-estimated within each replicate
and its uncertainty is part of the certainty equivalent's uncertainty.

Baseline weighting is the one-parameter Prelec on both sides (w- = w+),
matching the paper's baseline; Section 7.3 relaxes that elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from cpt_core import (Theta, decision_weights, semiparametric_quantiles,
                      value_inv)

__all__ = ["ABGrid", "DeltaDaggerResult", "ab_coefficients", "ab_grid",
           "ce_on_grid", "delta_dagger", "lambda_star", "v_on_grid",
           "winner_map"]


# ------------------------------------------------------------- preparation

def _prepare(r, alpha: float, r0: float,
             tail_frac: float | None) -> tuple[np.ndarray, int]:
    """Sorted, optionally GPD-adjusted sample -> (a, m), with
    a_i = |r_(i) - r0|^alpha and m = #{i : r_(i) < r0}."""
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    q = np.sort(np.asarray(r, dtype=float))
    if q.size == 0:
        raise ValueError("empty sample")
    if tail_frac is not None:
        q = semiparametric_quantiles(q, tail_frac)
    m = int(np.sum(q < r0))
    a = np.abs(q - r0) ** alpha
    return a, m


def _ab(a: np.ndarray, m: int, delta: float) -> tuple[float, float]:
    """A, B of Eq. (7) from prepared magnitudes. The weights ignore
    (alpha, lam), so the Theta below carries dummies in those slots."""
    pi = decision_weights(a.size, m, Theta(alpha=1.0, lam=1.0, delta=delta))
    return float(pi[m:] @ a[m:]), float(pi[:m] @ a[:m])


def ab_coefficients(r, alpha: float, delta: float, r0: float = 0.0,
                    tail_frac: float | None = None) -> tuple[float, float]:
    """A, B of Eq. (7) for one sample and one delta (Proposition 7):
    V(lam) = A - lam * B for every lam >= 1."""
    a, m = _prepare(r, alpha, r0, tail_frac)
    return _ab(a, m, delta)


# ------------------------------------------------------------- A, B tables

@dataclass(frozen=True)
class ABGrid:
    """A and B per strategy per delta; each column of the map in lam is
    the straight line V = A - lam * B. Index order of ``names`` follows
    the insertion order of the input dict and is the coding of
    ``winner_map``. Arrays are not defensive copies; do not mutate."""

    names: tuple[str, ...]
    deltas: np.ndarray        # (n_delta,), strictly increasing
    A: np.ndarray             # (K, n_delta)
    B: np.ndarray             # (K, n_delta)
    alpha: float
    r0: float
    m: np.ndarray             # (K,) number of losses per strategy
    T: np.ndarray             # (K,) sample sizes

    @property
    def m_over_T(self) -> np.ndarray:
        """Loss share per strategy. Reported in Table 3: lam is identified
        only where gains and losses coexist (Remark after Corollary 8)."""
        return self.m / self.T


def ab_grid(samples: dict[str, np.ndarray], deltas, alpha: float,
            r0: float = 0.0, tail_frac: float | None = None) -> ABGrid:
    """Build the A, B tables for a dict of samples over a delta grid.

    This is the O(K n_delta T) stage; everything after it is free of T.
    With ``tail_frac`` set, the semiparametric adjustment happens here,
    once per strategy (decision 7).
    """
    if len(samples) == 0:
        raise ValueError("samples is empty")
    deltas = np.asarray(deltas, dtype=float)
    if deltas.ndim != 1 or deltas.size == 0:
        raise ValueError("deltas must be a nonempty 1-d array")
    if np.any(deltas <= 0.0):
        raise ValueError("deltas must be > 0")
    if deltas.size > 1 and np.any(np.diff(deltas) <= 0.0):
        raise ValueError("deltas must be strictly increasing")

    names = tuple(samples)
    K, nd = len(names), deltas.size
    A = np.empty((K, nd))
    B = np.empty((K, nd))
    m = np.empty(K, dtype=int)
    T = np.empty(K, dtype=int)
    for ki, name in enumerate(names):
        a, mk = _prepare(samples[name], alpha, r0, tail_frac)
        m[ki], T[ki] = mk, a.size
        for di, d in enumerate(deltas):
            A[ki, di], B[ki, di] = _ab(a, mk, float(d))
    return ABGrid(names, deltas, A, B, float(alpha), float(r0), m, T)


# ------------------------------------------------------------------ the map

def _check_lams(lams) -> np.ndarray:
    lams = np.asarray(lams, dtype=float)
    if lams.ndim != 1 or lams.size == 0:
        raise ValueError("lams must be a nonempty 1-d array")
    if np.any(lams < 1.0):
        raise ValueError("lams must be >= 1")
    return lams


def v_on_grid(ab: ABGrid, lams) -> np.ndarray:
    """V_theta on the (lam, delta) grid, shape (K, n_lam, n_delta):
    V = A - lam * B (Proposition 7)."""
    lams = _check_lams(lams)
    return ab.A[:, None, :] - lams[None, :, None] * ab.B[:, None, :]


def winner_map(ab: ABGrid, lams) -> np.ndarray:
    """k*(theta) over the grid, computed in V (Corollary 8, item i).
    Returns integer indices into ``ab.names``, shape (n_lam, n_delta):
    axis 0 runs over lam, axis 1 over delta. Exact ties resolve to the
    lowest index, the same rule the direct argmax in C_theta uses."""
    return np.argmax(v_on_grid(ab, lams), axis=0)


def ce_on_grid(ab: ABGrid, lams) -> np.ndarray:
    """C_theta on the grid, shape (K, n_lam, n_delta). Reporting only:
    build in V, report in C (decision 6). Inverts through the core's
    ``value_inv`` so the two paths cannot drift apart."""
    lams = _check_lams(lams)
    V = v_on_grid(ab, lams)
    ce = np.empty_like(V)
    for li, lam in enumerate(lams):
        th = Theta(alpha=ab.alpha, lam=float(lam), delta=1.0)  # delta unused
        ce[:, li, :] = value_inv(V[:, li, :], th, ab.r0)
    return ce


# ------------------------------------------------- closed-form lam frontier

def _index(ab: ABGrid, key) -> int:
    if isinstance(key, str):
        return ab.names.index(key)
    k = int(key)
    if not 0 <= k < len(ab.names):
        raise IndexError(f"strategy index {k} out of range")
    return k


def lambda_star(ab: ABGrid, j, k) -> np.ndarray:
    """Closed-form reversal frontier lam*_{jk}(delta) of Eq. (8),
    Corollary 8 item (ii): lam* = (A_j - A_k) / (B_j - B_k), one value
    per delta in ``ab.deltas``.

    NaN where B_j = B_k (the pair's ranking does not change along lam).
    The frontier is admissible where finite and >= 1; as lam grows past
    it, the strategy with the larger B loses. ``j`` and ``k`` may be
    names or integer indices.
    """
    j, k = _index(ab, j), _index(ab, k)
    num = ab.A[j] - ab.A[k]
    den = ab.B[j] - ab.B[k]
    with np.errstate(divide="ignore", invalid="ignore"):
        ls = num / den
    ls[den == 0.0] = np.nan
    return ls


# ------------------------------------------------------- distance to reversal

@dataclass(frozen=True)
class DeltaDaggerResult:
    """``delta`` is the sup of the reversal set on [delta_lo, 1], 0.0 if
    the set is empty at grid resolution. ``connected`` is True when the
    reversal set is the full interval [delta_lo, delta] on the grid."""

    delta: float
    connected: bool


def delta_dagger(r_j, r_k, alpha: float, lam: float, r0: float = 0.0, *,
                 tail_frac: float | None = None, delta_lo: float = 0.05,
                 n_grid: int = 513, xtol: float = 1e-10) -> DeltaDaggerResult:
    """Distance to reversal (Definition 10, corrected form):

        delta_dagger = sup{ delta in (0, 1] : V_j(delta) <= V_k(delta) },

    at fixed (alpha, lam), with delta_dagger = 0 if the set is empty on
    the search interval [delta_lo, 1]. Computed in V, which is the same
    frontier as in C_theta by Corollary 8 item (i).

    Requires V_j > V_k at delta = 1, the premise of the definition;
    raises ValueError otherwise (swap j and k). The search evaluates
    D = V_j - V_k on ``n_grid`` points and refines the last sign change
    with Brent's method; reversal structure finer than the grid step is
    the caller's responsibility (raise ``n_grid``).
    """
    if not 0.0 < delta_lo < 1.0:
        raise ValueError("delta_lo must be in (0, 1)")
    if lam < 1.0:
        raise ValueError("lam must be >= 1")
    aj, mj = _prepare(r_j, alpha, r0, tail_frac)
    ak, mk = _prepare(r_k, alpha, r0, tail_frac)

    def D(d: float) -> float:
        Aj, Bj = _ab(aj, mj, d)
        Ak, Bk = _ab(ak, mk, d)
        return (Aj - lam * Bj) - (Ak - lam * Bk)

    grid = np.linspace(delta_lo, 1.0, n_grid)
    Dg = np.array([D(float(d)) for d in grid])
    if Dg[-1] <= 0.0:
        raise ValueError("V_j <= V_k at delta = 1: the premise of "
                         "Definition 10 fails; swap j and k")
    rev = Dg <= 0.0
    if not rev.any():
        return DeltaDaggerResult(0.0, True)
    i = int(np.flatnonzero(rev)[-1])   # last grid point inside the set
    if Dg[i] == 0.0:
        root = float(grid[i])
    else:
        root = float(brentq(D, grid[i], grid[i + 1], xtol=xtol))
    connected = bool(rev[: i + 1].all())
    return DeltaDaggerResult(root, connected)


# ---------------------------------------------------------------- smoke demo

if __name__ == "__main__":
    # Cost claim of the paper's Remark (map in milliseconds) on synthetic
    # data: two skewed shapes plus noise, 200 x 200 grid.
    import time

    rng = np.random.default_rng(0)
    T = 2500
    sv = np.where(rng.random(T) < 0.02,
                  rng.normal(-0.035, 0.002, T), rng.normal(0.001, 2e-4, T))
    tr = np.where(rng.random(T) < 0.02,
                  rng.normal(0.030, 0.002, T), rng.normal(-0.0005, 2e-4, T))
    ns = rng.standard_t(5, T) * 0.01
    samples = {"shortvol": sv, "trend": tr, "noise": ns}

    deltas = np.linspace(0.30, 1.00, 200)
    lams = np.linspace(1.00, 4.00, 200)

    t0 = time.perf_counter()
    ab = ab_grid(samples, deltas, alpha=0.88)
    t1 = time.perf_counter()
    W = winner_map(ab, lams)
    t2 = time.perf_counter()

    shares = {n: round(float(np.mean(W == i)), 3)
              for i, n in enumerate(ab.names)}
    print(f"A,B tables (T={T}): {(t1 - t0) * 1e3:.1f} ms; "
          f"200x200 map: {(t2 - t1) * 1e3:.1f} ms")
    print("winner shares:", shares)
    print("delta_dagger(shortvol, trend, TK92):",
          delta_dagger(sv, tr, alpha=0.88, lam=2.25))
