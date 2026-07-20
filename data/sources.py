"""Per-source collectors. URLs and formats verified against each provider
in July 2026; see the note on each fetcher for what is and is not
automatable, stated honestly rather than faked.

Division of labor with integrity.py: a *fetch* downloads raw bytes to
``raw_dir`` and records a manifest entry; a *parse* turns a raw file on
disk into a validated, tidy returns frame (date column plus one column
per factor, decimal units, strictly increasing dates). Parsing is pure
and offline, so it is unit-tested against synthetic bytes in each
provider's exact format. The network lives only in the fetchers.

What is automatable:
  * Ken French  - stable public zip URLs, parsed from the CSV inside.
  * NEFIN       - a single public CSV at a stable URL, fixed columns.

What is not fully automatable, and why:
  * AQR         - factor sets are served as Excel workbooks behind an
                  institutional page with terms of use; there is no
                  stable flat-CSV endpoint. The fetcher documents the
                  dataset URL and the workbook/sheet to pull; the parser
                  handles the sheet once the file is in ``raw_dir``.
                  Note TSMOM is monthly (from 1985), so it does not enter
                  the daily panel; it belongs to the monthly-frequency
                  robustness of Section 7.4. BAB and QMJ exist daily.
  * CBOE PUT    - CBOE no longer publishes a free stable historical CSV
                  for the PUT index; the daily series comes via a vendor
                  (Barchart, Investing) or the paid DataShop. The fetcher
                  refuses to invent a URL and instead tells the user which
                  file to place in ``raw_dir``; the parser validates
                  whatever standard OHLC/level CSV is supplied and turns a
                  level series into returns.

Every accepted file goes through validate_frame against a source schema,
so a renamed column or a percent/decimal slip fails loudly instead of
poisoning a downstream number.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from data.integrity import ManifestEntry, Schema, SchemaError, validate_frame


# ============================================================ Ken French

FRENCH_BASE = ("https://mba.tuck.dartmouth.edu/pages/faculty/"
               "ken.french/ftp/")

# The daily files this project uses. Names verified against the library
# index; the 5-factor set carries Mkt-RF, SMB, HML, RMW, CMA and RF, and
# the momentum file carries UMD/Mom.
FRENCH_FILES = {
    "ff5_daily": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "mom_daily": "F-F_Momentum_Factor_daily_CSV.zip",
}

# French daily returns are in PERCENT; we divide by 100 on parse.
FRENCH_SCALE = 0.01


def fetch_french(name: str, raw_dir, *, session=None) -> ManifestEntry:
    """Download one Ken French daily zip to ``raw_dir`` and return its
    manifest entry. ``name`` is a key of FRENCH_FILES. ``session`` is any
    object with a ``get(url) -> bytes-like`` (injected in tests / to keep
    this module import-time network-free)."""
    if name not in FRENCH_FILES:
        raise KeyError(f"unknown French file {name!r}; "
                       f"choices: {list(FRENCH_FILES)}")
    url = FRENCH_BASE + FRENCH_FILES[name]
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / FRENCH_FILES[name]
    _download_to(url, dest, session)
    return ManifestEntry.from_file("french", dest)


def parse_french(path, *, scale: float = FRENCH_SCALE) -> pd.DataFrame:
    """Parse a Ken French daily factor zip (or the unzipped CSV) into a
    tidy decimal-returns frame. French CSVs carry a preamble, then a
    daily block of YYYYMMDD rows, then an annual block; we keep the daily
    block only, detected by the 8-digit date key."""
    raw = _read_french_bytes(path)
    text = raw.decode("latin-1")

    rows = []
    header = None
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if header is None:
            # header row: first cell empty, remaining cells are factor names
            if parts[0] == "" and len(parts) > 1 and any(parts[1:]):
                header = [c for c in parts[1:] if c]
            continue
        key = parts[0]
        if len(key) == 8 and key.isdigit():          # daily YYYYMMDD row
            vals = parts[1:1 + len(header)]
            if len(vals) == len(header) and all(v not in ("", None) for v in vals):
                rows.append((key, *vals))

    if header is None or not rows:
        raise SchemaError(f"{Path(path).name}: no daily block found "
                          "(unexpected French layout)")

    df = pd.DataFrame(rows, columns=["date", *header])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for c in header:
        df[c] = pd.to_numeric(df[c], errors="coerce") * scale
    return df.reset_index(drop=True)


def french_schema(columns: tuple[str, ...]) -> Schema:
    """French daily factors, decimal units after scaling."""
    return Schema(columns=columns, min_rows=1000)


# ================================================================= NEFIN

# Verified single public CSV; columns fixed as of July 2026. Returns are
# already in DECIMAL units (no scaling), dates YYYY-MM-DD, series from
# 2001-01-02. The unnamed first column is a row index.
NEFIN_URL = "https://nefin.com.br/resources/risk_factors/nefin_factors.csv"

NEFIN_COLUMNS = ("Rm_minus_Rf", "SMB", "HML", "WML", "IML")


def fetch_nefin(raw_dir, *, session=None) -> ManifestEntry:
    """Download the NEFIN factor CSV. Because the file is overwritten as
    new months arrive, integrity is a per-run SHA256 (recorded here) plus
    the schema check on parse, not a fixed checksum."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "nefin_factors.csv"
    _download_to(NEFIN_URL, dest, session)
    return ManifestEntry.from_file("nefin", dest)


def parse_nefin(path) -> pd.DataFrame:
    """Parse the NEFIN factor CSV into a tidy decimal-returns frame with a
    ``date`` column and the five factors. Rename ``Date`` -> ``date`` and
    drop the unnamed row-index column."""
    df = pd.read_csv(path)
    df = df.rename(columns={"Date": "date"})
    if "date" not in df.columns:
        raise SchemaError(f"{Path(path).name}: no 'Date' column "
                          "(unexpected NEFIN layout)")
    keep = ["date", *[c for c in NEFIN_COLUMNS if c in df.columns]]
    df = df[keep].copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    for c in NEFIN_COLUMNS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.reset_index(drop=True)


def nefin_schema() -> Schema:
    return Schema(columns=NEFIN_COLUMNS, min_rows=1000)


# =================================================================== AQR

# AQR serves Excel workbooks behind an institutional page with terms of
# use; there is no stable flat-CSV endpoint, so this is semi-manual by
# necessity. Dataset landing pages (verified July 2026):
AQR_DATASETS = {
    "bab_daily": ("https://www.aqr.com/Insights/Datasets/"
                  "Betting-Against-Beta-Equity-Factors-Daily"),
    "qmj_daily": ("https://www.aqr.com/Insights/Datasets/"
                  "Quality-Minus-Junk-Factors-Daily"),
    # TSMOM is MONTHLY only (from 1985); kept here for the Section 7.4
    # monthly robustness, NOT the daily panel.
    "tsmom_monthly": ("https://www.aqr.com/Insights/Datasets/"
                      "Time-Series-Momentum-Factors-Monthly"),
}


def aqr_instructions(name: str) -> str:
    """Return a human instruction for obtaining an AQR workbook. We do not
    scrape behind the terms-of-use gate; the user downloads the .xlsx from
    the dataset page and drops it in raw_dir under the given filename."""
    if name not in AQR_DATASETS:
        raise KeyError(f"unknown AQR set {name!r}; choices: {list(AQR_DATASETS)}")
    return (f"AQR {name}: open {AQR_DATASETS[name]}, download the Excel "
            f"workbook, review the terms of use, and save it as "
            f"'{name}.xlsx' in the raw data directory. Then run "
            f"parse_aqr(raw_dir / '{name}.xlsx', country='USA').")


def parse_aqr(path, *, country: str = "USA", sheet: str | None = None,
              date_col: str = "DATE") -> pd.DataFrame:
    """Parse one AQR factor workbook into a tidy decimal-returns frame
    with columns ``date`` and ``<country>``. AQR sheets carry a preamble
    before the header; we locate the header row by the date-column name
    and read a single country column (the factor value for that market).

    AQR equity factor returns are in DECIMAL units, so no scaling.
    """
    xls = pd.ExcelFile(path)
    sheet = sheet or _aqr_pick_sheet(xls)
    raw = xls.parse(sheet, header=None)

    hdr = _find_header_row(raw, date_col)
    if hdr is None:
        raise SchemaError(f"{Path(path).name}[{sheet}]: header row with "
                          f"'{date_col}' not found (unexpected AQR layout)")
    block = xls.parse(sheet, header=hdr)
    block = block.rename(columns={c: str(c).strip() for c in block.columns})
    if date_col not in block.columns:
        raise SchemaError(f"{Path(path).name}: no '{date_col}' after header")
    if country not in block.columns:
        raise SchemaError(f"{Path(path).name}: no '{country}' column; "
                          f"available: {[c for c in block.columns][:12]}")

    out = block[[date_col, country]].copy()
    out.columns = ["date", country]
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"]).reset_index(drop=True)
    out[country] = pd.to_numeric(out[country], errors="coerce")
    return out


def aqr_schema(country: str = "USA") -> Schema:
    return Schema(columns=(country,), min_rows=250)


# ================================================================== CBOE

CBOE_PUT_DASHBOARD = "https://www.cboe.com/us/indices/dashboard/put/"


def cboe_instructions() -> str:
    """CBOE stopped publishing a free stable historical CSV for the PUT
    index; the daily level series must be licensed (Barchart, Investing,
    or CBOE DataShop). We refuse to fabricate a URL and tell the user what
    file to supply."""
    return (
        "CBOE PUT index: no free stable historical CSV is published. "
        f"Obtain the daily PUT level series (dashboard: {CBOE_PUT_DASHBOARD}) "
        "from a licensed vendor (Barchart $PUT, Investing.com, or CBOE "
        "DataShop), save it as 'cboe_put.csv' with a date column and a "
        "level/close column in the raw data directory, and run "
        "parse_cboe_put(raw_dir / 'cboe_put.csv').")


def parse_cboe_put(path, *, date_col: str | None = None,
                   level_col: str | None = None) -> pd.DataFrame:
    """Parse a CBOE PUT *level* CSV and return daily *returns* in a frame
    with columns ``date`` and ``PUT``. Column names vary by vendor, so we
    autodetect a date-like and a level-like column unless told. The PUT
    index is a total-return level, so the short-volatility strategy return
    is its simple daily change."""
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    dcol = date_col or _guess_col(df, ("date", "time", "trade date"))
    lcol = level_col or _guess_col(df, ("close", "last", "level", "price",
                                        "put", "value"))
    if dcol is None or lcol is None:
        raise SchemaError(f"{Path(path).name}: could not locate date/level "
                          f"columns in {list(df.columns)}; pass them "
                          "explicitly")

    out = pd.DataFrame({"date": pd.to_datetime(df[dcol], errors="coerce"),
                        "_level": pd.to_numeric(df[lcol], errors="coerce")})
    out = out.dropna().sort_values("date").reset_index(drop=True)
    out["PUT"] = out["_level"].pct_change()
    out = out.dropna(subset=["PUT"]).drop(columns="_level").reset_index(drop=True)
    return out


def cboe_schema() -> Schema:
    return Schema(columns=("PUT",), min_rows=1000)


# =========================================================== small helpers

def _download_to(url: str, dest: Path, session) -> None:
    """Fetch ``url`` into ``dest`` using an injected ``session`` (with a
    ``get(url) -> bytes|obj`` method) or urllib as a fallback. Kept tiny so
    the network path is trivially swappable and the module imports without
    touching the network."""
    if session is not None:
        payload = session.get(url)
        data = getattr(payload, "content", payload)
        Path(dest).write_bytes(data if isinstance(data, (bytes, bytearray))
                               else bytes(data))
        return
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "atlas-data/1"})
    with urllib.request.urlopen(req) as resp:      # noqa: S310 (known host)
        Path(dest).write_bytes(resp.read())


def _read_french_bytes(path) -> bytes:
    """Return the CSV bytes from a French download. Accepts a path to a
    .zip or unzipped .csv/.txt, raw bytes, or a binary buffer (so the
    parser works in memory and under test, not only from disk)."""
    if isinstance(path, (bytes, bytearray)):
        data = bytes(path)
        if zipfile.is_zipfile(io.BytesIO(data)):
            return _csv_from_zip_bytes(data)
        return data
    if hasattr(path, "read"):                        # binary buffer
        data = path.read()
        if zipfile.is_zipfile(io.BytesIO(data)):
            return _csv_from_zip_bytes(data)
        return data
    p = Path(path)
    if p.suffix.lower() == ".zip" or zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            return _csv_from_zip(z)
    return p.read_bytes()


def _csv_from_zip(z: zipfile.ZipFile) -> bytes:
    inner = next((n for n in z.namelist()
                  if n.lower().endswith((".csv", ".txt"))), None)
    if inner is None:
        raise SchemaError("no CSV inside the French zip")
    return z.read(inner)


def _csv_from_zip_bytes(data: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return _csv_from_zip(z)


def _aqr_pick_sheet(xls: "pd.ExcelFile") -> str:
    """Choose the returns sheet of an AQR workbook: skip obvious metadata
    tabs, else fall back to the first sheet."""
    for s in xls.sheet_names:
        low = s.lower()
        if any(k in low for k in ("return", "factor", "daily", "monthly",
                                  "series")):
            return s
    for s in xls.sheet_names:
        if not any(k in s.lower() for k in ("read", "note", "disclaimer",
                                            "description", "terms")):
            return s
    return xls.sheet_names[0]


def _find_header_row(raw: pd.DataFrame, key: str, max_scan: int = 40):
    """Row index whose cells contain ``key`` (the date column name), used
    to skip AQR's preamble. None if not found in the first ``max_scan``."""
    key = key.lower()
    for i in range(min(max_scan, len(raw))):
        cells = [str(v).strip().lower() for v in raw.iloc[i].tolist()]
        if key in cells:
            return i
    return None


def _guess_col(df: pd.DataFrame, needles) -> str | None:
    """First column whose lowercased name contains any needle."""
    for c in df.columns:
        low = str(c).lower()
        if any(n in low for n in needles):
            return c
    return None
