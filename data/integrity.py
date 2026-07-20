"""Integrity core shared by every data-collection script.

Design, from the project context: raw data never enters the repository,
so what the repo ships is scripts plus a *manifest* that freezes exactly
which bytes produced the paper. Two problems drive the design.

1. The sources refresh. Ken French, AQR and NEFIN all overwrite their
   files as new months arrive, so a fixed checksum baked into the repo
   would break on the next update and prove nothing about *our* run.
   The manifest instead records the SHA256 of whatever was actually
   downloaded, together with the date and the byte size, so the paper's
   numbers stay reproducible against a named snapshot even though the
   live file has moved on.

2. A silent format change is worse than a download error. A renamed
   column or a shifted date convention does not raise; it produces a
   plausible-looking wrong number. So every series is validated against
   an explicit schema (expected columns, strictly increasing dates,
   values inside a plausible range) *before* it is allowed to become an
   input, and a schema violation is a hard failure.

Nothing here touches the network. Fetchers live in the per-source
modules; this module validates bytes already on disk and writes the
manifest. That keeps the testable logic offline and deterministic.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ schema

@dataclass(frozen=True)
class Schema:
    """What a returns table must look like to be accepted as an input.

    ``columns``      : names that must all be present (extra columns are
                       allowed and ignored, so a source adding a factor
                       does not break older runs).
    ``min_rows``     : reject a suspiciously short series (a truncated
                       download).
    ``value_lo/hi``  : plausible per-period *return* bounds. Defaults suit
                       daily factor returns in decimal units: a move beyond
                       [-50%, +50%] in one day is a unit error (percent vs
                       decimal) or a corrupt row, not a real observation.
    ``allow_missing``: if False, any NaN in the required columns is fatal.
    """

    columns: tuple[str, ...]
    min_rows: int = 250
    value_lo: float = -0.50
    value_hi: float = 0.50
    allow_missing: bool = False


class SchemaError(ValueError):
    """Raised when a downloaded table violates its declared schema. A
    schema violation is always a hard failure: a plausible wrong number
    is worse than a missing file."""


def validate_frame(df: pd.DataFrame, schema: Schema, *,
                    date_col: str = "date") -> None:
    """Validate a returns table in place; raise ``SchemaError`` on any
    violation. Checks, in order: required columns present; a usable date
    index; strictly increasing, unique, non-null dates; enough rows; no
    disallowed missing values; all values inside the plausible range.
    """
    missing_cols = [c for c in schema.columns if c not in df.columns]
    if missing_cols:
        raise SchemaError(f"missing required columns: {missing_cols}; "
                          f"present: {list(df.columns)}")

    if date_col in df.columns:
        dates = pd.to_datetime(df[date_col], errors="coerce")
    elif isinstance(df.index, pd.DatetimeIndex):
        dates = pd.Series(df.index, index=df.index)
    else:
        raise SchemaError(f"no '{date_col}' column and index is not datetime")

    if dates.isna().any():
        n = int(dates.isna().sum())
        raise SchemaError(f"{n} unparseable dates")
    if not dates.is_monotonic_increasing:
        raise SchemaError("dates are not increasing (unsorted or reversed)")
    if dates.duplicated().any():
        n = int(dates.duplicated().sum())
        raise SchemaError(f"{n} duplicate dates")

    if len(df) < schema.min_rows:
        raise SchemaError(f"{len(df)} rows < min_rows={schema.min_rows}: "
                          "download likely truncated")

    block = df[list(schema.columns)]
    if not schema.allow_missing and block.isna().any().any():
        bad = block.columns[block.isna().any()].tolist()
        raise SchemaError(f"missing values in required columns: {bad}")

    finite = block.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size:
        lo, hi = float(finite.min()), float(finite.max())
        if lo < schema.value_lo or hi > schema.value_hi:
            raise SchemaError(
                f"values outside plausible range "
                f"[{schema.value_lo}, {schema.value_hi}]: observed "
                f"[{lo:.4g}, {hi:.4g}]. Likely a percent/decimal unit "
                "mismatch or corrupt rows.")


# ---------------------------------------------------------------- manifest

def sha256_file(path: str | Path, _chunk: int = 1 << 20) -> str:
    """Streaming SHA256 of a file (chunked, so arbitrarily large raw
    downloads never load into memory)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_chunk), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class ManifestEntry:
    """One frozen raw file: which source, the local filename, its SHA256,
    byte size, and when it was fetched. This is what makes a paper run
    reproducible against a moving upstream file."""

    source: str
    filename: str
    sha256: str
    n_bytes: int
    fetched_utc: str

    @classmethod
    def from_file(cls, source: str, path: str | Path) -> "ManifestEntry":
        p = Path(path)
        return cls(source=source, filename=p.name, sha256=sha256_file(p),
                   n_bytes=p.stat().st_size,
                   fetched_utc=datetime.now(timezone.utc).isoformat(
                       timespec="seconds"))


def write_manifest(entries: list[ManifestEntry], path: str | Path) -> None:
    """Write the manifest as sorted, human-diffable JSON. Committing this
    file (never the raw data) is what pins the snapshot used in the paper."""
    payload = {
        "schema": "atlas-data-manifest/1",
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": [asdict(e) for e in sorted(entries,
                                            key=lambda e: (e.source, e.filename))],
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def verify_against_manifest(path: str | Path,
                            raw_dir: str | Path) -> list[str]:
    """Re-hash the files named in a manifest and return the list of
    mismatches (empty means the local raw data matches the frozen
    snapshot). Used by CI and by the 'reproduce from scratch' path to
    prove the bytes are the ones the paper was built on.
    """
    manifest = json.loads(Path(path).read_text())
    raw_dir = Path(raw_dir)
    problems: list[str] = []
    for entry in manifest["files"]:
        fp = raw_dir / entry["filename"]
        if not fp.exists():
            problems.append(f"missing: {entry['filename']}")
            continue
        actual = sha256_file(fp)
        if actual != entry["sha256"]:
            problems.append(
                f"sha256 mismatch: {entry['filename']} "
                f"(manifest {entry['sha256'][:12]}..., "
                f"actual {actual[:12]}...)")
    return problems
