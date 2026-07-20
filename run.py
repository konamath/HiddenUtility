"""One-command runner: fetch data, build the map, emit the artifacts.

This is the make-free path for Windows (or anyone without `make`). From
the project folder:

    python run.py                 # fetch + map with production defaults
    python run.py --demo          # offline synthetic run, no network
    python run.py --no-fetch      # skip download, use data already in data/raw
    python run.py --nboot 2000    # more bootstrap replicates

It writes numbers.tex, moments.tex, map.pdf and mean_excess.pdf into the
output directory (default: out/). The automatable sources (Ken French,
NEFIN) download automatically; the manual ones (AQR Excel, CBOE PUT) are
printed as instructions by the fetch step, and once you drop those files
in data/raw a re-run folds them in.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _fetch(raw_dir: str, manifest: str) -> None:
    from data.collect import fetch_all
    print("=" * 60)
    print("STEP 1/2  fetching automatable data (Ken French, NEFIN)")
    print("=" * 60)
    fetch_all(raw_dir, manifest)


def _map(raw_dir: str, manifest: str, outdir: str, *, n_boot: int, seed: int,
         verify: bool) -> None:
    import numpy as np
    from pipeline import run_pipeline
    print("\n" + "=" * 60)
    print("STEP 2/2  building the map and emitting numbers.tex")
    print("=" * 60)
    res = run_pipeline(raw_dir, manifest, outdir,
                       deltas=np.linspace(0.30, 1.00, 200),
                       lams=np.linspace(1.00, 4.00, 200),
                       n_boot=n_boot, tail_frac=0.05, seed=seed, verify=verify)
    _report(res, outdir)


def _demo(outdir: str, *, n_boot: int, seed: int) -> None:
    from pipeline import run_demo
    print("=" * 60)
    print("DEMO  offline synthetic run (no network)")
    print("=" * 60)
    res = run_demo(outdir, n_boot=n_boot, seed=seed)
    _report(res, outdir)
    print("\nNOTE: demo numbers come from synthetic data and are NOT the "
          "paper's results.")


def _report(res, outdir: str) -> None:
    print("\nStrategies in the aligned panel:")
    for c in res.panel_scaled.columns:
        print("   ", c)
    print(f"\nSample: N = {len(res.panel_scaled)} obs, "
          f"{res.numbers.get('SampleStart')} to {res.numbers.get('SampleEnd')}")
    print(f"Headline pair: {res.headline_pair}")
    print(f"delta-dagger = {res.delta_dagger:.3f} "
          f"({'connected' if res.dd_connected else 'disconnected'})")
    print(f"Gray share |Theta_ind|/|Theta| = "
          f"{res.inference.undecided_share:.3f}")
    print(f"\nArtifacts written to {outdir}/:")
    for p in sorted(Path(outdir).iterdir()):
        print(f"   {p.name}")
    if "SHORTVOL" not in "".join(res.panel_scaled.columns):
        print("\nHeads-up: no short-volatility series in the panel. Add the "
              "CBOE PUT file (see the manual steps printed above) and re-run "
              "for the paper's intended headline pair.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Atlas one-command runner.")
    ap.add_argument("--demo", action="store_true",
                    help="offline synthetic run, no network")
    ap.add_argument("--no-fetch", action="store_true",
                    help="skip download; use data already in --raw-dir")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--manifest", default="data/manifest.json")
    ap.add_argument("--out", default="out")
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if args.demo:
        _demo(args.out, n_boot=max(args.nboot, 200), seed=args.seed)
        return 0

    if not args.no_fetch:
        _fetch(args.raw_dir, args.manifest)
    # When we just fetched, the manifest matches by construction; when
    # using --no-fetch, still verify against whatever manifest exists.
    _map(args.raw_dir, args.manifest, args.out, n_boot=args.nboot,
         seed=args.seed, verify=args.no_fetch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
