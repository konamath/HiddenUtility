"""Collect, validate, freeze. One entry point that runs the automatable
fetchers (Ken French, NEFIN), validates every file against its schema,
writes the SHA256 manifest, and prints the manual steps for the sources
that cannot be scraped (AQR, CBOE). A separate ``verify`` path re-hashes
whatever is in the raw directory against a committed manifest, which is
what the "reproduce from scratch" check and CI use.

This module is deliberately thin: all the real logic (fetch, parse,
validate, hash) lives in tested functions in ``sources`` and
``integrity``. Raw data never enters the repository; the manifest does.

Usage:
    python -m data.collect fetch  --raw-dir data/raw --manifest data/manifest.json
    python -m data.collect verify --raw-dir data/raw --manifest data/manifest.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from data.integrity import ManifestEntry, verify_against_manifest, write_manifest
from data.sources import (aqr_instructions, aqr_schema, cboe_instructions,
                          cboe_schema, fetch_french, fetch_nefin,
                          french_schema, nefin_schema, parse_aqr,
                          parse_cboe_put, parse_french, parse_nefin,
                          AQR_DATASETS, FRENCH_FILES)
from data.integrity import validate_frame


# Which French daily files the paper consumes, and the factor columns each
# one must expose after parsing (decimal units).
FRENCH_VALIDATE = {
    "ff5_daily": ("Mkt-RF", "SMB", "HML", "RMW", "CMA"),
    "mom_daily": ("Mom",),   # the file's momentum column; alias handled below
}

# The momentum file labels its column "Mom" or "UMD" depending on vintage;
# accept either at validation time.
MOM_ALIASES = ("Mom", "UMD", "MOM")


def _validate_french(name: str, path) -> None:
    df = parse_french(path)
    if name == "mom_daily":
        col = next((c for c in MOM_ALIASES if c in df.columns), None)
        if col is None:
            raise SystemExit(f"French momentum file: none of {MOM_ALIASES} "
                             f"present; got {list(df.columns)}")
        validate_frame(df, french_schema((col,)))
    else:
        validate_frame(df, french_schema(FRENCH_VALIDATE[name]))


def fetch_all(raw_dir, manifest_path, *, session=None) -> list[ManifestEntry]:
    """Fetch and validate the automatable sources, freeze the manifest,
    and print instructions for the manual ones. Returns the manifest
    entries actually written (French + NEFIN)."""
    raw_dir = Path(raw_dir)
    entries: list[ManifestEntry] = []

    # --- Ken French (automatable) ---
    for name in FRENCH_FILES:
        entry = fetch_french(name, raw_dir, session=session)
        _validate_french(name, raw_dir / FRENCH_FILES[name])
        entries.append(entry)
        print(f"[ok] french/{name}: {entry.filename} "
              f"({entry.n_bytes} bytes, sha {entry.sha256[:12]}...)")

    # --- NEFIN (automatable) ---
    entry = fetch_nefin(raw_dir, session=session)
    validate_frame(parse_nefin(raw_dir / "nefin_factors.csv"), nefin_schema())
    entries.append(entry)
    print(f"[ok] nefin: {entry.filename} "
          f"({entry.n_bytes} bytes, sha {entry.sha256[:12]}...)")

    write_manifest(entries, manifest_path)
    print(f"[manifest] wrote {len(entries)} entries to {manifest_path}")

    # --- manual sources: instructions, not fabricated downloads ---
    print("\n--- manual steps (licensed / gated sources) ---")
    for name in AQR_DATASETS:
        print("  * " + aqr_instructions(name))
    print("  * " + cboe_instructions())
    print("\nAfter placing the manual files, re-run with 'verify' to fold "
          "them into the manifest via their own parse+validate, then "
          "commit the manifest (never the raw data).")
    return entries


def verify_all(raw_dir, manifest_path) -> int:
    """Re-hash the raw directory against the committed manifest. Returns a
    process exit code: 0 if every frozen file matches, 1 otherwise."""
    problems = verify_against_manifest(manifest_path, raw_dir)
    if not problems:
        print(f"[verify] all files match {manifest_path}")
        return 0
    print(f"[verify] {len(problems)} problem(s) against {manifest_path}:")
    for p in problems:
        print("   - " + p)
    return 1


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Atlas data collection.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("fetch", "verify"):
        s = sub.add_parser(cmd)
        s.add_argument("--raw-dir", required=True)
        s.add_argument("--manifest", required=True)
    return ap


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "fetch":
        fetch_all(args.raw_dir, args.manifest)
        return 0
    return verify_all(args.raw_dir, args.manifest)


if __name__ == "__main__":
    sys.exit(main())
