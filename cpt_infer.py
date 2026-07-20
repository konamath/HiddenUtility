"""Inference for the map: stationary bootstrap plus Romano and Wolf.

Implements decision 7 and Definition 9. A grid point theta is *decided*
when the sample winner k*(theta) has a certainty equivalent
significantly larger than every rival's under familywise error control.
The undecided region Theta_ind is the complement, and its share
|Theta_ind| / |Theta| is the paper's first-line statistic.

Test statistic, and why this one and not the alternatives:

* Per grid point, z(theta) = min over rivals k of
  t_k(theta) = [V(winner) - V(k)] / se_k(theta): the winner's weakest
  pairwise victory, on a t scale. This is Definition 9 verbatim: "some
  strategy significantly larger than ALL others" holds exactly when the
  weakest victory is significant. Testing all K(K-1)/2 pairs as
  separate hypotheses (plain pairwise Romano-Wolf) answers a larger
  question and pays for it in power; a benchmark-centric max statistic
  (Hansen's SPA) answers "does anything beat k", which is not the
  question either.
* In V, not in C_theta: by Corollary 8 (i) the sign of every lead is
  the same in both, and V is affine in lam (Proposition 7), so a
  replicate is fully described by its A, B tables, of size K x n_delta.
  The bootstrap stores n_boot x K x n_delta numbers instead of
  n_boot x (K-1) x n_lam x n_delta leads: for K = 10 strategies on a
  200 x 200 grid with 1,000 replicates, 16 MB instead of 2.9 GB, and
  the O(n_delta T) collapse of the map runs inside every replicate.
* Studentized: the scale of a lead varies enormously over the grid
  (lam multiplies B, delta reshapes the weights), and the Romano-Wolf
  max over grid points is balanced only if every point sits on a
  common scale. Unstudentized, the high-variance corners of the grid
  set the critical value and the test loses power everywhere else.
* Winner fixed at the sample winner, bootstrap centered: the null
  distribution uses (lead_b - lead_hat) / se, exact under the least
  favorable configuration (all rivals tied with the winner) and
  conservative when rivals are strictly worse. Recomputing the winner
  inside each replicate would test a different object
  (model-confidence-set style elimination), which no longer maps to
  Definition 9. An MCS per grid point remains a sensible robustness
  exercise, not the baseline.
* Joint resampling: one index sequence per replicate, applied to every
  strategy. Factor returns are cross-correlated, the variance of a
  lead depends on that covariance, and independent resampling destroys
  it (for positively correlated strategies it inflates se and paints
  the map gray by construction).

The stationary bootstrap of Politis and Romano (1994) draws circular
blocks of geometric length with the given mean. ``mean_block_length``
must be chosen and reported in the paper; for automatic selection see
Politis and White (2004) as corrected by Patton, Politis and White
(2009), use one length for the whole panel (for example the largest
per-series suggestion), and note that the joint scheme requires a
single length. When ``tail_frac`` is set, the GPD tails are refit
inside every replicate (decision 7): the uncertainty of the tail fit
is part of the uncertainty of the certainty equivalent.

Memory note: the bootstrap null matrix zb has shape
(n_boot, n_lam, n_delta); at 1,000 x 200 x 200 in float64 that is
320 MB, the largest object this module allocates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cpt_core import prelec
from cpt_map import ABGrid, winner_map, _check_lams, _prepare

__all__ = ["InferenceResult", "romano_wolf", "stationary_bootstrap_indices",
           "undecided_map"]


# ------------------------------------------------------------- resampling

def stationary_bootstrap_indices(T: int, mean_block_length: float,
                                 rng: np.random.Generator) -> np.ndarray:
    """One index sequence of the Politis and Romano (1994) stationary
    bootstrap: circular blocks with geometric length of the given mean.
    Apply the same sequence to every strategy (joint resampling)."""
    if mean_block_length < 1.0:
        raise ValueError("mean_block_length must be >= 1")
    p = 1.0 / float(mean_block_length)
    idx = np.empty(T, dtype=np.intp)
    t = 0
    while t < T:
        start = int(rng.integers(T))
        length = min(int(rng.geometric(p)), T - t)
        idx[t:t + length] = (start + np.arange(length)) % T
        t += length
    return idx


# ------------------------------------------------- fast A, B inside a rep

def _weight_increments(T: int, deltas: np.ndarray) -> np.ndarray:
    """U[d, j] = w_delta((j+1)/T) - w_delta(j/T), j = 0..T-1.

    With tied weighting (w- = w+, the paper's baseline) this single
    table serves both blocks of Eq. (3): losses read it directly,
    gains read the reversed prefix (see _ab_fast). Cost: one Prelec
    evaluation of length T+1 per delta, once for the whole bootstrap.
    """
    grid = np.arange(T + 1) / T
    U = np.empty((deltas.size, T))
    for di, d in enumerate(deltas):
        U[di] = np.diff(prelec(grid, float(d)))
    return U


def _ab_fast(a: np.ndarray, m: int, U: np.ndarray) -> tuple[np.ndarray,
                                                            np.ndarray]:
    """A(delta), B(delta) of Eq. (7) for one prepared sample against the
    increment table, all deltas at once.

    Identity: pi_i = U[i-1] for i <= m (cumulative from below) and
    pi_i = U[T-i] for i > m (decumulative from above), so
    B = U[:, :m] @ a[:m] and A = U[:, :T-m] @ reversed(a)[:T-m].
    Equal to cpt_map.ab_coefficients to floating precision (tested).
    """
    T = a.size
    ar = a[::-1]
    A = U[:, :T - m] @ ar[:T - m]
    B = U[:, :m] @ a[:m]
    return A, B


# ------------------------------------------------------------ statistics

def _z_statistics(A0: np.ndarray, B0: np.ndarray, Ab: np.ndarray,
                  Bb: np.ndarray, lams: np.ndarray,
                  winner: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Observed and bootstrap-null z over the grid.

    A0, B0: (K, n_delta) observed tables. Ab, Bb: (n_boot, K, n_delta)
    replicate tables. winner: (n_lam, n_delta) integer indices from the
    observed map. Returns (z, zb) with shapes (n_lam, n_delta) and
    (n_boot, n_lam, n_delta).

    z is the winner's weakest studentized lead; zb is the same
    functional of the centered replicate leads, the null distribution
    under the least favorable configuration. Pairs with zero bootstrap
    standard error (identical strategies) get t = 0 on both sides and
    can never be decided.
    """
    K, nd = A0.shape
    nb = Ab.shape[0]
    cols = np.arange(nd)
    z = np.empty((lams.size, nd))
    zb = np.empty((nb, lams.size, nd))
    for li, lam in enumerate(lams):
        V0 = A0 - lam * B0                          # (K, nd)
        Vb = Ab - lam * Bb                          # (nb, K, nd)
        w = winner[li]                              # (nd,)
        lead0 = V0[w, cols][None, :] - V0           # (K, nd), winner row 0
        leadb = Vb[:, w, cols][:, None, :] - Vb     # (nb, K, nd)
        se = np.std(leadb, axis=0, ddof=1)          # (K, nd)
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = np.where(se > 0.0, lead0 / se, 0.0)
            tb = np.where(se > 0.0, (leadb - lead0[None]) / se, 0.0)
        t0[w, cols] = np.inf                        # exclude the winner row
        tb[:, w, cols] = np.inf
        z[li] = t0.min(axis=0)
        zb[:, li] = tb.min(axis=1)
    return z, zb


def romano_wolf(z, zb, level: float) -> tuple[np.ndarray, tuple[float, ...]]:
    """Step-down familywise error control (Romano and Wolf, 2005).

    z: observed statistics, any shape. zb: centered bootstrap null,
    shape (n_boot, *z.shape). Rejects (decides) the points whose z
    exceeds the (1 - level) quantile of the bootstrap max over the
    remaining points, then shrinks the set and iterates. Returns the
    boolean decided mask, same shape as z, and the critical value path
    (the last entry is the binding threshold). Non-finite z entries are
    never decided.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    zf = np.asarray(z, dtype=float).ravel()
    zbf = np.asarray(zb, dtype=float)
    zbf = zbf.reshape(zbf.shape[0], -1)
    if zbf.shape[1] != zf.size:
        raise ValueError("z and zb shapes do not match")
    remaining = np.isfinite(zf)
    decided = np.zeros(zf.size, dtype=bool)
    crits: list[float] = []
    while remaining.any():
        crit = float(np.quantile(zbf[:, remaining].max(axis=1), 1.0 - level))
        crits.append(crit)
        new = remaining & (zf > crit)
        if not new.any():
            break
        decided |= new
        remaining &= ~new
    return decided.reshape(np.shape(z)), tuple(crits)


# ---------------------------------------------------------------- driver

@dataclass(frozen=True)
class InferenceResult:
    """Output of ``undecided_map``. ``winner`` indexes ``names``; a grid
    point is gray on the map where ``decided`` is False. ``crit`` is the
    step-down path of critical values (the last one binds)."""

    names: tuple[str, ...]
    lams: np.ndarray
    deltas: np.ndarray
    alpha: float
    r0: float
    level: float
    mean_block_length: float
    n_boot: int
    n_failed: int
    winner: np.ndarray          # (n_lam, n_delta) int
    z: np.ndarray               # (n_lam, n_delta)
    decided: np.ndarray         # (n_lam, n_delta) bool
    crit: tuple[float, ...]

    @property
    def undecided_share(self) -> float:
        """|Theta_ind| / |Theta|, the paper's first-line statistic."""
        return float(1.0 - np.mean(self.decided))


def undecided_map(samples: dict[str, np.ndarray], deltas, lams, alpha: float,
                  r0: float = 0.0, *, mean_block_length: float,
                  n_boot: int = 1000, level: float = 0.05,
                  tail_frac: float | None = None, seed=None,
                  max_failed: int = 0) -> InferenceResult:
    """Definition 9 over the (lam, delta) grid: joint stationary
    bootstrap, weakest-lead statistic in V, Romano and Wolf step-down.

    ``samples`` must be an aligned panel: same length, same dates, in
    the same order, because each replicate applies one index sequence
    to every strategy. ``mean_block_length`` is a required, reportable
    choice (see the module docstring). With ``tail_frac`` set, the GPD
    tails are refit inside every replicate; a failed refit discards the
    replicate, up to ``max_failed`` times (default 0: fail loudly).
    """
    names = tuple(samples)
    if len(names) < 2:
        raise ValueError("need at least two strategies")
    arrs = [np.asarray(samples[n], dtype=float) for n in names]
    T = arrs[0].size
    if any(x.ndim != 1 or x.size != T for x in arrs):
        raise ValueError("strategies must be 1-d and share the same length "
                         "(aligned panel: joint resampling)")
    X = np.vstack(arrs)
    K = len(names)

    deltas = np.asarray(deltas, dtype=float)
    if deltas.ndim != 1 or deltas.size == 0 or np.any(deltas <= 0.0):
        raise ValueError("deltas must be a nonempty 1-d array of positives")
    if deltas.size > 1 and np.any(np.diff(deltas) <= 0.0):
        raise ValueError("deltas must be strictly increasing")
    lams = _check_lams(lams)
    if n_boot < 2:
        raise ValueError("n_boot must be >= 2")

    U = _weight_increments(T, deltas)

    # Observed tables and the sample winner: literally the map's winner.
    A0 = np.empty((K, deltas.size))
    B0 = np.empty_like(A0)
    m0 = np.empty(K, dtype=int)
    for ki in range(K):
        a, m = _prepare(X[ki], alpha, r0, tail_frac)
        m0[ki] = m
        A0[ki], B0[ki] = _ab_fast(a, m, U)
    ab0 = ABGrid(names, deltas, A0, B0, float(alpha), float(r0), m0,
                 np.full(K, T, dtype=int))
    winner = winner_map(ab0, lams)

    rng = np.random.default_rng(seed)
    Ab = np.empty((n_boot, K, deltas.size))
    Bb = np.empty_like(Ab)
    filled = 0
    n_failed = 0
    while filled < n_boot:
        idx = stationary_bootstrap_indices(T, mean_block_length, rng)
        try:
            for ki in range(K):
                a, m = _prepare(X[ki, idx], alpha, r0, tail_frac)
                Ab[filled, ki], Bb[filled, ki] = _ab_fast(a, m, U)
        except Exception as err:
            n_failed += 1
            if n_failed > max_failed:
                raise RuntimeError(
                    f"bootstrap replicate failed ({n_failed} failures, "
                    f"max_failed={max_failed}); typical cause: GPD refit on "
                    "a degenerate resample") from err
            continue
        filled += 1

    z, zb = _z_statistics(A0, B0, Ab, Bb, lams, winner)
    decided, crits = romano_wolf(z, zb, level)
    return InferenceResult(names=names, lams=lams, deltas=deltas,
                           alpha=float(alpha), r0=float(r0),
                           level=float(level),
                           mean_block_length=float(mean_block_length),
                           n_boot=int(n_boot), n_failed=int(n_failed),
                           winner=winner, z=z, decided=decided, crit=crits)


# ---------------------------------------------------------------- smoke demo

if __name__ == "__main__":
    import time

    rng = np.random.default_rng(0)
    T = 2500
    sv = np.where(rng.random(T) < 0.02,
                  rng.normal(-0.035, 2e-3, T), rng.normal(0.001, 2e-4, T))
    tr = np.where(rng.random(T) < 0.02,
                  rng.normal(0.030, 2e-3, T), rng.normal(-0.0005, 2e-4, T))
    ns = rng.standard_t(5, T) * 0.01
    samples = {"shortvol": sv, "trend": tr, "noise": ns}

    t0 = time.perf_counter()
    res = undecided_map(samples, deltas=np.linspace(0.30, 1.00, 60),
                        lams=np.linspace(1.00, 4.00, 60), alpha=0.88,
                        mean_block_length=10.0, n_boot=200, seed=0)
    dt = time.perf_counter() - t0
    print(f"60x60 grid, K=3, T={T}, B=200: {dt:.1f} s; "
          f"undecided share = {res.undecided_share:.3f}; "
          f"crit path = {tuple(round(c, 2) for c in res.crit)}")
