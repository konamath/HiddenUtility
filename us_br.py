"""United States versus Brazil (Section 6.3).

The paper's cross-market claim is empirical and specific: the same
investor faces different maps in the two markets, so the shape of the
return distribution, not the identity of the factor, is what the
preference space prices. This module measures that. It runs the map on
each market separately, over the factor *types* the two markets share
(market, size, value, momentum), and reports, per market, the decided
winner regions and the undecided share, plus a direct comparison.

Fair comparison: only the common factor types enter, because a market
carrying an extra factor (US short-vol, BR illiquidity) would otherwise
mechanically differ. Short volatility does not exist off the shelf for
Brazil, so it is excluded from the cross-market run and belongs only to
the US-only headline. Brazilian momentum is WML (winners minus losers),
the direct analogue of US MOM.

The output feeds the Section 6.3 prose: if the decided winner differs
between markets, or the same factor type wins in one market and is
undecided in the other, the cross-market claim holds and can be stated
with the numbers this module returns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cpt_infer import undecided_map
from pipeline import ALPHA_TK

# Common factor types, US column -> BR column. WML is the Brazilian
# momentum analogue of US MOM.
COMMON_TYPES = {
    "market": ("US_Mkt-RF", "BR_Rm_minus_Rf"),
    "size": ("US_SMB", "BR_SMB"),
    "value": ("US_HML", "BR_HML"),
    "momentum": ("US_MOM", "BR_WML"),
}


@dataclass(frozen=True)
class MarketMap:
    """One market's map over the common factor types."""

    market: str                       # "US" or "BR"
    types: tuple[str, ...]            # factor-type labels, in panel order
    undecided_share: float
    # per factor type: share of the grid where that type is the decided winner
    decided_share_by_type: dict[str, float]
    dominant_type: str | None        # type with the largest decided share, or None


def _market_map(panel_scaled: pd.DataFrame, market: str,
                type_to_col: dict[str, str], *, deltas, lams,
                mean_block_length, n_boot, level, tail_frac, seed) -> MarketMap:
    """Run the map for one market on its common-type columns."""
    samples = {t: panel_scaled[col].to_numpy()
               for t, col in type_to_col.items() if col in panel_scaled.columns}
    types = tuple(samples)
    inf = undecided_map(samples, deltas=deltas, lams=lams, alpha=ALPHA_TK,
                        mean_block_length=mean_block_length, n_boot=n_boot,
                        level=level, tail_frac=tail_frac, seed=seed)
    # decided winner share per type
    shares = {}
    for i, t in enumerate(inf.names):
        shares[t] = float(np.mean((inf.winner == i) & inf.decided))
    dominant = max(shares, key=shares.get) if shares else None
    if dominant is not None and shares[dominant] == 0.0:
        dominant = None
    return MarketMap(market=market, types=types,
                     undecided_share=inf.undecided_share,
                     decided_share_by_type=shares, dominant_type=dominant)


def us_br_comparison(panel_scaled: pd.DataFrame, *, deltas=None, lams=None,
                     mean_block_length=10.0, n_boot=1000, level=0.05,
                     tail_frac=0.05, seed=0) -> dict:
    """Run both markets' maps over the common factor types and return a
    comparison dict for the Section 6.3 prose.

    ``panel_scaled`` is the full vol-targeted panel from the pipeline (it
    must contain the US_* and BR_* columns of ``COMMON_TYPES``). Returns
    the two ``MarketMap`` objects plus a summary of whether the markets
    differ (different dominant winner, or different undecided share).
    """
    deltas = np.linspace(0.30, 1.00, 200) if deltas is None else np.asarray(deltas)
    lams = np.linspace(1.00, 4.00, 200) if lams is None else np.asarray(lams)

    us_cols = {t: us for t, (us, br) in COMMON_TYPES.items()}
    br_cols = {t: br for t, (us, br) in COMMON_TYPES.items()}

    us = _market_map(panel_scaled, "US", us_cols, deltas=deltas, lams=lams,
                     mean_block_length=mean_block_length, n_boot=n_boot,
                     level=level, tail_frac=tail_frac, seed=seed)
    br = _market_map(panel_scaled, "BR", br_cols, deltas=deltas, lams=lams,
                     mean_block_length=mean_block_length, n_boot=n_boot,
                     level=level, tail_frac=tail_frac, seed=seed)

    differ_dominant = us.dominant_type != br.dominant_type
    gray_gap = abs(us.undecided_share - br.undecided_share)

    return {
        "us": us, "br": br,
        "differ_dominant": differ_dominant,
        "gray_gap": gray_gap,
        "summary": _summarize(us, br, differ_dominant, gray_gap),
    }


def _summarize(us: MarketMap, br: MarketMap, differ_dominant: bool,
               gray_gap: float) -> str:
    """One-line human summary of whether the cross-market claim holds."""
    parts = []
    parts.append(f"US dominant winner: {us.dominant_type or 'none (all gray)'} "
                 f"(gray {us.undecided_share:.2f}); "
                 f"BR dominant winner: {br.dominant_type or 'none (all gray)'} "
                 f"(gray {br.undecided_share:.2f}).")
    if differ_dominant:
        parts.append("The decided winner differs between markets: the "
                     "cross-market claim holds.")
    else:
        parts.append("Same dominant winner in both markets; the difference, "
                     "if any, is in the undecided share and the frontier "
                     "location.")
    return " ".join(parts)


def comparison_table(comp: dict) -> pd.DataFrame:
    """Tidy the per-market decided shares into a frame for reporting."""
    us, br = comp["us"], comp["br"]
    types = list(COMMON_TYPES)
    rows = []
    for t in types:
        rows.append({
            "Factor type": t,
            "US decided share": round(us.decided_share_by_type.get(t, 0.0), 3),
            "BR decided share": round(br.decided_share_by_type.get(t, 0.0), 3),
        })
    rows.append({"Factor type": "undecided",
                 "US decided share": round(us.undecided_share, 3),
                 "BR decided share": round(br.undecided_share, 3)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Smoke demo on synthetic US/BR panels with deliberately different
    # shapes, to show the comparison mechanics.
    idx = pd.bdate_range("2001-01-02", periods=3000)
    rng = np.random.default_rng(0)

    cols = {
        "US_Mkt-RF": rng.normal(0.0004, 0.007, 3000),
        "US_SMB": rng.normal(0.0, 0.007, 3000),
        "US_HML": rng.normal(0.0001, 0.007, 3000),
        "US_MOM": rng.normal(0.0003, 0.007, 3000),
        "BR_Rm_minus_Rf": rng.normal(0.0002, 0.008, 3000),
        "BR_SMB": rng.normal(0.0, 0.008, 3000),
        "BR_HML": rng.normal(0.0003, 0.008, 3000),
        "BR_WML": rng.normal(0.0006, 0.008, 3000),
    }
    panel = pd.DataFrame(cols, index=idx)
    comp = us_br_comparison(panel, deltas=np.linspace(0.4, 1.0, 40),
                            lams=np.linspace(1.0, 3.0, 40), n_boot=100)
    print(comparison_table(comp).to_string(index=False))
    print()
    print(comp["summary"])
