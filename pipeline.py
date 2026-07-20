"""End-to-end pipeline: raw data -> ex ante vol target -> aligned panel
-> map under familywise error control -> figures + numbers.tex.

This is the module the checklist's "reproduce the headline number in
under 15 minutes" refers to. It is thin glue over tested pieces:

    collect (fetch + validate + manifest)   data/
    parse to tidy decimal returns           data/sources.py
    align + ex ante vol target              vol.py
    A,B map + Romano-Wolf undecided share   cpt_map.py, cpt_infer.py
    distance to reversal (delta-dagger)     cpt_map.py
    emit every prose number as a macro      numbers.tex (here)
    figures: value function, the map        here

Every number that appears in the paper's prose is written to numbers.tex
as a \newcommand, so "never type a number by hand" holds for the abstract
and introduction too. Figures are matplotlib PDFs saved next to the paper.

Two entry points:
  * run_pipeline(...)     : real run from a raw data directory + manifest.
  * run_demo(...)         : synthetic, offline, deterministic; used by the
                            end-to-end test and by `make demo`. Same code
                            path from the aligned panel onward.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cpt_infer import undecided_map
from cpt_map import delta_dagger
from vol import align_panel, target_vol_panel

# TK92 anchors used throughout the paper.
ALPHA_TK, LAM_TK, DELTA_TK = 0.88, 2.25, 0.61


# --------------------------------------------------------------- results

@dataclass(frozen=True)
class PipelineResult:
    """Everything the paper's prose and figures need. ``numbers`` is the
    dict serialized to numbers.tex; ``inference`` is the full map object."""

    panel_scaled: pd.DataFrame
    inference: "object"                 # cpt_infer.InferenceResult
    delta_dagger: float
    dd_connected: bool
    headline_pair: tuple[str, str]
    numbers: dict[str, str]


# ------------------------------------------------------ number formatting

# Human-readable labels for the strategy columns, used in numbers.tex so
# the prose reads "short volatility" instead of the raw column key.
_LABELS = {
    "US_SHORTVOL": "short volatility", "US_MOM": "momentum",
    "US_Mkt-RF": "the US market factor", "US_SMB": "US size",
    "US_HML": "US value", "US_RMW": "US profitability", "US_CMA": "US investment",
    "BR_Rm_minus_Rf": "the Brazilian market factor", "BR_SMB": "Brazilian size",
    "BR_HML": "Brazilian value", "BR_WML": "Brazilian momentum",
    "BR_IML": "Brazilian illiquidity",
}


def _pretty_label(name: str) -> str:
    """Readable label for a strategy column, for numbers.tex prose."""
    return _LABELS.get(name, name.replace("_", " "))


def _pct(x: float, dp: int = 0) -> str:
    return f"{100 * x:.{dp}f}\\%"


def _num(x: float, dp: int = 2) -> str:
    return f"{x:.{dp}f}"


def moments_row(name: str, r: np.ndarray) -> dict[str, float]:
    """Sample moments reported in Table 3, including m/T (loss share),
    which identifies loss aversion (Remark after Corollary 8). A constant
    series (e.g. a benchmark netted against itself) has zero dispersion, so
    skew/kurt/Sharpe are reported as NaN rather than dividing by zero."""
    r = np.asarray(r, dtype=float)
    mu, sd = r.mean(), r.std(ddof=1)
    if sd == 0.0 or not np.isfinite(sd):
        return {"mean": float(mu), "sd": float(sd), "skew": float("nan"),
                "kurt": float("nan"), "m_over_T": float(np.mean(r < 0.0)),
                "sharpe": float("nan")}
    sk = float(((r - mu) ** 3).mean() / sd ** 3)
    ku = float(((r - mu) ** 4).mean() / sd ** 4)          # raw (not excess)
    m_over_T = float(np.mean(r < 0.0))
    sharpe = float(mu / sd * np.sqrt(252))
    return {"mean": float(mu), "sd": float(sd), "skew": sk, "kurt": ku,
            "m_over_T": m_over_T, "sharpe": sharpe}


# --------------------------------------------------------- core assembly

def quantile_skew(x, p: float = 0.10) -> float:
    """Bowley/Hinkley quantile skewness using the p, 0.5, 1-p quantiles:
    ((q_{1-p} - q_{0.5}) - (q_{0.5} - q_p)) / (q_{1-p} - q_p).

    Unlike the third-moment skewness, this looks only at the central shape
    of the distribution and is immune to a handful of extreme days. It is
    the right criterion for picking the headline pair, because third-moment
    skewness is dominated by tail outliers (a size factor with six anomalous
    days can post a sample skew of +4 while its central shape is symmetric),
    which is exactly the tail-dominance problem of Section 3.2 leaking into
    strategy selection.
    """
    x = np.asarray(x, dtype=float)
    ql, qm, qh = np.quantile(x, [p, 0.5, 1.0 - p])
    denom = qh - ql
    if denom == 0.0:
        return 0.0
    return float(((qh - qm) - (qm - ql)) / denom)


def _pick_headline_pair(panel: pd.DataFrame,
                        fixed: tuple[str, str] | None = None
                        ) -> tuple[str, str]:
    """Headline pair for the distance-to-reversal number.

    If ``fixed`` is given (two column names), that economically motivated
    pair is used directly: the paper's story is short-volatility versus a
    trend/momentum strategy, and fixing it by argument is more defensible
    than letting an automatic rule pick whatever is most extreme. When
    ``fixed`` is None, the pair is chosen by *robust* skewness (quantile
    skewness), not third-moment skewness, so the choice is not hijacked by
    tail outliers (see ``quantile_skew``). The most negatively skewed
    strategy (short-vol-like) is paired with the most positively skewed one
    (trend-like).
    """
    if fixed is not None:
        j, k = fixed
        missing = [c for c in fixed if c not in panel.columns]
        if missing:
            raise ValueError(f"fixed headline pair not in panel: {missing}; "
                             f"available: {list(panel.columns)}")
        return j, k
    skew = {c: quantile_skew(panel[c].to_numpy()) for c in panel.columns}
    j = min(skew, key=skew.get)          # most negative central skew
    k = max(skew, key=skew.get)          # most positive central skew
    if j == k:
        cols = list(panel.columns)
        j, k = cols[0], cols[-1]
    return j, k


def _headline_delta_dagger(panel: pd.DataFrame, j: str, k: str, *,
                           tail_frac: float | None):
    """delta-dagger for the headline pair at TK92 (alpha, lam), orienting
    the pair so the premise (j wins at delta = 1) holds."""
    rj, rk = panel[j].to_numpy(), panel[k].to_numpy()
    try:
        res = delta_dagger(rj, rk, alpha=ALPHA_TK, lam=LAM_TK,
                           tail_frac=tail_frac)
        return res, (j, k)
    except ValueError:
        res = delta_dagger(rk, rj, alpha=ALPHA_TK, lam=LAM_TK,
                           tail_frac=tail_frac)
        return res, (k, j)


def _assemble(panel_scaled: pd.DataFrame, *, deltas, lams,
              mean_block_length: float, n_boot: int, level: float,
              tail_frac: float | None, seed,
              headline_pair: tuple[str, str] | None = None) -> PipelineResult:
    """Shared path from an aligned, vol-targeted panel to the result.
    ``headline_pair``, if given, fixes the distance-to-reversal pair by
    economic argument; otherwise it is chosen by robust skewness."""
    samples = {c: panel_scaled[c].to_numpy() for c in panel_scaled.columns}

    inf = undecided_map(samples, deltas=deltas, lams=lams, alpha=ALPHA_TK,
                        mean_block_length=mean_block_length, n_boot=n_boot,
                        level=level, tail_frac=tail_frac, seed=seed)

    j, k = _pick_headline_pair(panel_scaled, fixed=headline_pair)
    dd, (jo, ko) = _headline_delta_dagger(panel_scaled, j, k,
                                          tail_frac=tail_frac)

    numbers = {
        "DeltaDaggerMain": _num(dd.delta, 2),
        "GrayShare": _pct(inf.undecided_share, 0),
        "StratJ": _pretty_label(jo),
        "StratK": _pretty_label(ko),
        "DeltaTK": _num(DELTA_TK, 2),
        "NBoot": str(n_boot),
        "Level": _num(level, 2),
        "SampleN": str(len(panel_scaled)),
        "SampleStart": panel_scaled.index[0].strftime("%Y")
        if isinstance(panel_scaled.index, pd.DatetimeIndex) else "NA",
        "SampleEnd": panel_scaled.index[-1].strftime("%Y")
        if isinstance(panel_scaled.index, pd.DatetimeIndex) else "NA",
    }
    return PipelineResult(panel_scaled=panel_scaled, inference=inf,
                          delta_dagger=dd.delta, dd_connected=dd.connected,
                          headline_pair=(jo, ko), numbers=numbers)


# ------------------------------------------------------------ emitters

def write_numbers_tex(result: PipelineResult, path) -> None:
    r"""Emit numbers.tex: one \newcommand per prose number. \input{numbers}
    in the preamble and the abstract/intro reference only macros."""
    lines = ["% numbers.tex: generated by pipeline.py; do not edit by hand"]
    for key, val in result.numbers.items():
        lines.append(f"\\newcommand{{\\{key}}}{{{val}}}")
    Path(path).write_text("\n".join(lines) + "\n")


def write_moments_table(panel_scaled: pd.DataFrame, path) -> None:
    """Emit Table 3 (sample moments incl. m/T and Sharpe) via to_latex, so
    no number in the table is typed by hand. Reports both third-moment
    skewness (Skew.) and robust quantile skewness (R.Skew.): where the two
    disagree sharply, the raw skew is tail-driven, which is the point of the
    GPD correction in Section 3.2."""
    rows = {}
    for c in panel_scaled.columns:
        m = moments_row(c, panel_scaled[c].to_numpy())
        m["rskew"] = quantile_skew(panel_scaled[c].to_numpy())
        rows[c] = m
    df = pd.DataFrame(rows).T
    df = df[["mean", "sd", "skew", "rskew", "kurt", "m_over_T", "sharpe"]]
    df.columns = ["Mean", "S.D.", "Skew.", "R.Skew.", "Kurt.", "$m/T$",
                  "Sharpe"]
    latex = df.to_latex(escape=False, float_format="%.4f")
    Path(path).write_text(latex)


def save_figures(result: PipelineResult, outdir, *, lams, deltas) -> list[str]:
    """Save the paper's figures as PDFs. Returns the paths written.
    Figure: the map (winning strategy over the (lam, delta) grid with the
    undecided region grayed and the TK92 marker)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []

    inf = result.inference
    winner = inf.winner.astype(float).copy()          # (n_lam, n_delta)
    winner[~inf.decided] = np.nan                     # undecided -> gray
    K = len(inf.names)

    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    # A distinct, high-contrast color per strategy. tab10/tab20 either run
    # out of colors (11+ strategies) or pair near-identical hues, so we use
    # an explicit categorical palette chosen so no two colors are easily
    # confused, even for 12 strategies. Colors cycle only past 12.
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
        "#bcbd22", "#17becf", "#000000", "#ff1493",
    ]
    base_colors = [palette[i % len(palette)] for i in range(K)]
    cmap = ListedColormap(base_colors)
    cmap.set_bad(color="0.85")                        # gray for NaN (undecided)

    extent = [deltas[0], deltas[-1], lams[0], lams[-1]]
    ax.imshow(winner, origin="lower", aspect="auto", extent=extent,
              cmap=cmap, vmin=-0.5, vmax=K - 0.5)
    ax.scatter([DELTA_TK], [LAM_TK], marker="*", s=180, c="black",
               edgecolor="white", zorder=5, label="TK92")
    ax.set_xlabel(r"$\delta$ (probability weighting curvature)")
    ax.set_ylabel(r"$\lambda$ (loss aversion)")
    ax.set_title("Winning strategy over the preference space "
                 rf"($\alpha={ALPHA_TK}$)")

    from matplotlib.patches import Patch
    handles = [Patch(color=cmap(i), label=n) for i, n in enumerate(inf.names)]
    handles.append(Patch(color="0.85", label="undecided"))
    ax.legend(handles=handles, loc="upper right", framealpha=0.9, fontsize=8)

    p = outdir / "map.pdf"
    fig.tight_layout()
    fig.savefig(p)
    plt.close(fig)
    paths.append(str(p))
    return paths


# --------------------------------------------------------------- runners

def run_pipeline(raw_dir, manifest, outdir, *, target_ann=0.10, window=63,
                 deltas=None, lams=None, mean_block_length=10.0,
                 n_boot=1000, level=0.05, tail_frac=0.05, seed=0,
                 verify=True, headline_pair=None) -> PipelineResult:
    """Real run. Verifies raw bytes against the manifest, parses each
    source to tidy returns, aligns, vol-targets, builds the map, and emits
    numbers.tex, the moments table, and figures into ``outdir``.

    Data loading is intentionally explicit rather than clever: the caller
    has already fetched via ``python -m data.collect fetch``. This reads
    the validated files and assembles the strategy panel. The exact set of
    strategies depends on which files are present (US always; Brazil and
    short-vol when supplied), so the panel is built from what parses.

    ``headline_pair`` fixes the distance-to-reversal pair by economic
    argument. If None, a sensible default is chosen: when short-vol is in
    the panel, it is paired with the trend/momentum strategy that best
    embodies the opposite-tail contrast the paper is about (US_MOM if
    present, else BR_WML), because that comparison is the one the theory
    motivates. If neither is present, the pair falls back to robust
    quantile skewness inside ``_assemble``.
    """
    from data.integrity import verify_against_manifest
    from data.sources import (parse_french, parse_nefin, parse_aqr,
                              parse_cboe_put, FRENCH_FILES)

    raw_dir = Path(raw_dir)
    if verify:
        problems = verify_against_manifest(manifest, raw_dir)
        if problems:
            raise RuntimeError("raw data does not match manifest:\n  - "
                               + "\n  - ".join(problems))

    series: dict[str, pd.Series] = {}

    # US factors from Ken French (always present).
    ff5 = parse_french(raw_dir / FRENCH_FILES["ff5_daily"])
    ff5 = ff5.set_index("date")
    for col in ("Mkt-RF", "SMB", "HML", "RMW", "CMA"):
        if col in ff5.columns:
            series[f"US_{col}"] = ff5[col]
    mom = parse_french(raw_dir / FRENCH_FILES["mom_daily"]).set_index("date")
    mcol = next((c for c in ("Mom", "UMD", "MOM") if c in mom.columns), None)
    if mcol:
        series["US_MOM"] = mom[mcol]

    # Optional supplied files (short-vol, AQR daily, Brazil).
    cboe = raw_dir / "cboe_put.csv"
    if cboe.exists():
        series["US_SHORTVOL"] = parse_cboe_put(cboe).set_index("date")["PUT"]
    for aqr_name, xlsx in (("BAB", "bab_daily.xlsx"), ("QMJ", "qmj_daily.xlsx")):
        p = raw_dir / xlsx
        if p.exists():
            series[f"US_{aqr_name}"] = parse_aqr(p, country="USA"
                                                 ).set_index("date")["USA"]
    nefin = raw_dir / "nefin_factors.csv"
    if nefin.exists():
        nf = parse_nefin(nefin).set_index("date")
        for col in ("Rm_minus_Rf", "SMB", "HML", "WML", "IML"):
            if col in nf.columns:
                series[f"BR_{col}"] = nf[col]

    panel = align_panel(series)
    scaled = target_vol_panel(panel, target_ann=target_ann, window=window)

    # Economic default for the headline pair: short-vol vs a momentum-style
    # trend factor (opposite-tail contrast), only if both sides exist.
    if headline_pair is None and "US_SHORTVOL" in scaled.columns:
        trend = next((c for c in ("US_MOM", "BR_WML") if c in scaled.columns),
                     None)
        if trend is not None:
            headline_pair = ("US_SHORTVOL", trend)

    deltas = np.linspace(0.30, 1.00, 200) if deltas is None else np.asarray(deltas)
    lams = np.linspace(1.00, 4.00, 200) if lams is None else np.asarray(lams)

    result = _assemble(scaled, deltas=deltas, lams=lams,
                       mean_block_length=mean_block_length, n_boot=n_boot,
                       level=level, tail_frac=tail_frac, seed=seed,
                       headline_pair=headline_pair)

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    write_numbers_tex(result, outdir / "numbers.tex")
    write_moments_table(scaled, outdir / "moments.tex")
    save_figures(result, outdir, lams=lams, deltas=deltas)
    _save_tail_diagnostics(scaled, outdir)
    return result


def _demo_panel(T=2500, seed=0) -> pd.DataFrame:
    """Synthetic aligned panel with the two shapes the sanity check needs:
    a negatively skewed short-vol-like series and a positively skewed
    trend-like one, plus noise. Deterministic."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2001-01-02", periods=T)
    sv = np.where(rng.random(T) < 0.02,
                  rng.normal(-0.035, 2e-3, T), rng.normal(0.001, 2e-4, T))
    tr = np.where(rng.random(T) < 0.02,
                  rng.normal(0.030, 2e-3, T), rng.normal(-0.0005, 2e-4, T))
    ns = rng.standard_t(5, T) * 0.01
    return pd.DataFrame({"shortvol": sv, "trend": tr, "noise": ns}, index=idx)


def run_demo(outdir=None, *, T=2500, n_boot=200, seed=0,
             deltas=None, lams=None, tail_frac=None) -> PipelineResult:
    """Offline synthetic run over the same code path from the aligned panel
    onward. Used by the end-to-end test and `make demo`. Emits artifacts
    only if ``outdir`` is given."""
    panel = _demo_panel(T=T, seed=seed)
    scaled = target_vol_panel(panel, target_ann=0.10, window=63)
    deltas = np.linspace(0.30, 1.00, 60) if deltas is None else np.asarray(deltas)
    lams = np.linspace(1.00, 4.00, 60) if lams is None else np.asarray(lams)
    result = _assemble(scaled, deltas=deltas, lams=lams,
                       mean_block_length=10.0, n_boot=n_boot, level=0.05,
                       tail_frac=tail_frac, seed=seed)
    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        write_numbers_tex(result, outdir / "numbers.tex")
        write_moments_table(scaled, outdir / "moments.tex")
        save_figures(result, outdir, lams=lams, deltas=deltas)
        _save_tail_diagnostics(scaled, outdir)
    return result


def _save_tail_diagnostics(panel_scaled: pd.DataFrame, outdir) -> dict:
    """Emit the mean excess plot (GPD threshold justification, checklist)
    and return the suggested tail_frac per strategy. Kept out of the map
    itself: it informs the single tail_frac the author sets and reports."""
    from tail_diagnostics import save_mean_excess_plot
    samples = {c: panel_scaled[c].to_numpy() for c in panel_scaled.columns}
    return save_mean_excess_plot(samples, Path(outdir) / "mean_excess.pdf")


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    res = run_demo(outdir="_demo_out")
    dt = time.perf_counter() - t0
    print(f"demo pipeline: {dt:.1f} s")
    print("headline pair:", res.headline_pair)
    print("delta_dagger:", round(res.delta_dagger, 3),
          "(connected)" if res.dd_connected else "(disconnected)")
    print("undecided share:", round(res.inference.undecided_share, 3))
    print("numbers.tex:", res.numbers)
