# Every Backtest Hides a Utility Function

**An Atlas of the Preference Space for Factor Premia**

<!-- Depois de criar o repositorio, troque USUARIO/REPO abaixo pelo seu, e o
     badge fica verde automaticamente quando o CI passar. -->
[![tests](https://github.com/USUARIO/REPO/actions/workflows/tests.yml/badge.svg)](https://github.com/USUARIO/REPO/actions/workflows/tests.yml)

A Sharpe ratio ranks strategies only if you accept quadratic utility or
Gaussian returns. Drop both and a performance table stops being a fact and
becomes a *statement of preference*. This project ranks factor strategies by
their certainty equivalent under Cumulative Prospect Theory and maps which
strategy wins at each point of the preference space. The question stops being
"which strategy is best" and becomes "who do you have to be for this one to
be best."

## The headline

Holding curvature and loss aversion at the Tversky–Kahneman (1992) estimates,
the ranking between the short-volatility and trend strategies reverses at a
probability-weighting curvature of **δ† = [emitted by the pipeline]**, against
elicited values concentrated near 0.61. Under familywise error control,
**[gray share]** of the map is statistically undecided. The Sharpe world is
one point on that map, and most of the map is gray: that is the honest result,
not a hidden one.

![The preference-space map](out/map.pdf)

## Reproduce it (three lines)

```bash
pip install -r requirements.txt
make all        # fetch automatable data, verify manifest, build the map + numbers
make paper      # compile atlas.tex with the emitted numbers.tex
```

`make all` downloads the automatable sources (Ken French, NEFIN), verifies
every byte against `data/manifest.json`, normalizes each series to a common
**ex ante** volatility target, builds the map on the closed-form A,B
factorization, controls the familywise error rate with a stationary bootstrap
and the Romano–Wolf step-down, and writes `numbers.tex` plus the figures.

For a fast offline check that needs no network:

```bash
make demo       # synthetic, deterministic, same code path from the panel on
make test       # the full test suite
```

## What the method does not do

- **It does not choose position size.** With a homogeneous value function the
  certainty equivalent is linear in leverage, so the map ranks *shapes at a
  common risk level*, nothing more.
- **It does not promise alpha.** It takes return distributions as given and
  asks only how their ranking moves over the preference space.
- **It carries a frequency subscript.** CPT is not invariant to temporal
  aggregation; the baseline is daily, and monthly is a robustness exercise.

## Data

Raw data never enters the repository; scripts fetch it and a manifest freezes
which bytes produced the paper.

| Source | Series | Automatable |
|---|---|---|
| Ken French | Mkt-RF, SMB, HML, RMW, CMA, MOM (daily) | yes |
| NEFIN (USP) | Rm-Rf, SMB, HML, WML, IML (daily, Brazil) | yes |
| AQR | BAB, QMJ (daily); TSMOM (monthly) | manual (Excel, terms of use) |
| CBOE | PUT index (short volatility) | manual (licensed vendor) |

Short volatility exists only in the US sample; the US–Brazil comparison runs
on the common factor types. TSMOM is monthly and enters only the
monthly-frequency robustness, not the daily panel.

## Layout

```
cpt_core.py     value function, Prelec weighting, decision weights, GPD tails
cpt_map.py      the A,B factorization; the map built in V; closed-form frontiers
cpt_infer.py    stationary bootstrap + Romano–Wolf; the undecided share
vol.py          ex ante volatility targeting (strictly causal) + panel alignment
pipeline.py     data -> vol target -> map -> figures + numbers.tex
data/           fetchers, schema validation, SHA256 manifest, orchestrator
make_golden.py  emits the canonical worked example (golden test anchor)
test_*.py       the suite (97 tests)
```

## License

MIT for the code. Please cite the paper if you use the method.
