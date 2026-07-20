"""Tests for the per-source collectors. Each parser is exercised against
synthetic bytes in that provider's exact on-disk format, so the logic is
verified without any network. Fetchers are tested with an injected fake
session (a .get returning bytes), so the download path is covered offline
too.
"""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.integrity import validate_frame, SchemaError
from data.sources import (aqr_instructions, aqr_schema, cboe_instructions,
                          cboe_schema, fetch_french, fetch_nefin,
                          french_schema, nefin_schema, parse_aqr,
                          parse_cboe_put, parse_french, parse_nefin,
                          FRENCH_FILES)


class FakeSession:
    """Minimal stand-in for requests.Session: serves canned bytes by URL,
    records the URLs requested. Keeps the download path offline."""

    def __init__(self, payloads: dict[str, bytes]):
        self.payloads = payloads
        self.requested: list[str] = []

    def get(self, url):
        self.requested.append(url)
        for key, data in self.payloads.items():
            if key in url:
                return data
        raise AssertionError(f"unexpected URL {url}")


# ------------------------------------------------------------ Ken French

def _french_zip_bytes(scale_percent=True):
    """A French-style daily CSV (preamble, daily block, annual block)
    zipped, values in percent as the real files are."""
    lines = [
        "This file was created ... (preamble line)",
        "",
        ",Mkt-RF,SMB,HML,RMW,CMA,RF",
        "19630701,  0.10, -0.20,  0.30,  0.05, -0.15, 0.012",
        "19630702, -0.40,  0.25, -0.10,  0.00,  0.20, 0.012",
        "20250101,  1.50, -0.75,  0.60, -0.30,  0.10, 0.020",
        "",
        "Annual Factors: January-December",
        ",Mkt-RF,SMB,HML,RMW,CMA,RF",
        "1963, 10.0, -5.0, 6.0, 1.0, -2.0, 3.0",
    ]
    csv = "\n".join(lines).encode("latin-1")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("F-F_Research_Data_5_Factors_2x3_daily.CSV", csv)
    return buf.getvalue()


def test_parse_french_keeps_daily_block_and_scales():
    df = parse_french(io.BytesIO(_french_zip_bytes()))
    # only the three daily rows survive, annual block dropped
    assert list(df["date"].dt.strftime("%Y%m%d")) == ["19630701", "19630702",
                                                      "20250101"]
    # percent -> decimal
    assert df.loc[0, "Mkt-RF"] == pytest.approx(0.0010)
    assert df.loc[2, "SMB"] == pytest.approx(-0.0075)
    sch = french_schema(("Mkt-RF", "SMB", "HML", "RMW", "CMA"))
    sch = type(sch)(sch.columns, min_rows=1)         # relax rows for the toy
    validate_frame(df, sch)


def test_french_schema_rejects_percent_if_unscaled():
    # If someone forgets to scale, values land in percent and must fail.
    raw = parse_french(io.BytesIO(_french_zip_bytes()), scale=1.0)
    sch = french_schema(("Mkt-RF", "SMB", "HML", "RMW", "CMA"))
    sch = type(sch)(sch.columns, min_rows=1)         # relax rows for the toy
    with pytest.raises(SchemaError):
        validate_frame(raw, sch)


def test_fetch_french_writes_file_and_manifest(tmp_path):
    sess = FakeSession({FRENCH_FILES["ff5_daily"]: _french_zip_bytes()})
    entry = fetch_french("ff5_daily", tmp_path, session=sess)
    assert (tmp_path / FRENCH_FILES["ff5_daily"]).exists()
    assert entry.source == "french" and entry.n_bytes > 0
    assert len(entry.sha256) == 64
    assert sess.requested and FRENCH_FILES["ff5_daily"] in sess.requested[0]


def test_fetch_french_unknown_key():
    with pytest.raises(KeyError):
        fetch_french("nope", "/tmp", session=FakeSession({}))


# ----------------------------------------------------------------- NEFIN

def _nefin_csv_bytes(n=1200, percent=False):
    """NEFIN's exact format: unnamed index col, Date, RM, Risk_Free,
    Rm_minus_Rf, SMB, HML, WML, IML; decimal; YYYY-MM-DD."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2001-01-02", periods=n)
    scale = 100.0 if percent else 1.0
    cols = {
        "RM": rng.normal(0, 0.01, n) * scale,
        "Risk_Free": np.full(n, 0.0005) * scale,
        "Rm_minus_Rf": rng.normal(0, 0.01, n) * scale,
        "SMB": rng.normal(0, 0.01, n) * scale,
        "HML": rng.normal(0, 0.01, n) * scale,
        "WML": rng.normal(0, 0.01, n) * scale,
        "IML": rng.normal(0, 0.01, n) * scale,
    }
    df = pd.DataFrame(cols)
    df.insert(0, "Date", dates.strftime("%Y-%m-%d"))
    buf = io.StringIO()
    df.to_csv(buf, index=True)                       # unnamed index column
    return buf.getvalue().encode("utf-8")


def test_parse_nefin_shape_and_units(tmp_path):
    p = tmp_path / "nefin_factors.csv"
    p.write_bytes(_nefin_csv_bytes())
    df = parse_nefin(p)
    assert list(df.columns) == ["date", "Rm_minus_Rf", "SMB", "HML",
                                "WML", "IML"]
    assert df["date"].is_monotonic_increasing
    validate_frame(df, nefin_schema())


def test_parse_nefin_detects_percent_scale(tmp_path):
    p = tmp_path / "nefin_pct.csv"
    p.write_bytes(_nefin_csv_bytes(percent=True))
    df = parse_nefin(p)                               # parses fine...
    with pytest.raises(SchemaError):                 # ...schema catches units
        validate_frame(df, nefin_schema())


def test_fetch_nefin_offline(tmp_path):
    sess = FakeSession({"nefin_factors.csv": _nefin_csv_bytes(n=300)})
    entry = fetch_nefin(tmp_path, session=sess)
    assert (tmp_path / "nefin_factors.csv").exists()
    assert entry.source == "nefin"
    df = parse_nefin(tmp_path / "nefin_factors.csv")
    validate_frame(df, type(nefin_schema())(nefin_schema().columns,
                                             min_rows=250))


# ------------------------------------------------------------------- AQR

def _aqr_workbook(tmp_path, name="bab_daily.xlsx", country="USA",
                  n=400, preamble=6):
    """An AQR-style workbook: several preamble rows, then a header row
    with DATE and country columns, then daily decimal returns."""
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2001-01-02", periods=n)
    header = ["DATE", "USA", "Global"]
    data = [["AQR Capital Management", None, None],
            ["Betting Against Beta - daily", None, None],
            ["Returns are in decimal", None, None],
            [None, None, None],
            ["(c) terms of use apply", None, None],
            [None, None, None]][:preamble]
    rows = data + [header]
    for i in range(n):
        rows.append([dates[i], float(rng.normal(0, 0.01)),
                     float(rng.normal(0, 0.01))])
    p = tmp_path / name
    pd.DataFrame(rows).to_excel(p, header=False, index=False, sheet_name="Returns")
    return p


def test_parse_aqr_skips_preamble_and_reads_country(tmp_path):
    p = _aqr_workbook(tmp_path)
    df = parse_aqr(p, country="USA")
    assert list(df.columns) == ["date", "USA"]
    assert len(df) == 400 and df["date"].is_monotonic_increasing
    validate_frame(df, aqr_schema("USA"))


def test_parse_aqr_missing_country_fails(tmp_path):
    p = _aqr_workbook(tmp_path)
    with pytest.raises(SchemaError):
        parse_aqr(p, country="Brazil")


def test_aqr_instructions_mention_file_and_terms():
    msg = aqr_instructions("bab_daily")
    assert "bab_daily.xlsx" in msg and "terms of use" in msg.lower()
    with pytest.raises(KeyError):
        aqr_instructions("unknown_set")


# ------------------------------------------------------------------ CBOE

def _cboe_level_csv(n=1200, col_date="Date", col_level="Close"):
    """A vendor-style PUT level CSV (levels, not returns)."""
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2001-01-02", periods=n)
    level = 100.0 * np.cumprod(1 + rng.normal(0.0002, 0.008, n))
    df = pd.DataFrame({col_date: dates.strftime("%Y-%m-%d"),
                       col_level: level})
    return df.to_csv(index=False).encode("utf-8")


def test_parse_cboe_levels_to_returns(tmp_path):
    p = tmp_path / "cboe_put.csv"
    p.write_bytes(_cboe_level_csv())
    df = parse_cboe_put(p)
    assert list(df.columns) == ["date", "PUT"]
    # returns, so one fewer row than levels and within daily bounds
    assert len(df) == 1199
    validate_frame(df, cboe_schema())


def test_parse_cboe_autodetects_vendor_columns(tmp_path):
    p = tmp_path / "put_alt.csv"
    p.write_bytes(_cboe_level_csv(col_date="Trade Date", col_level="Last"))
    df = parse_cboe_put(p)                            # different headers
    assert list(df.columns) == ["date", "PUT"]


def test_parse_cboe_unlocatable_columns(tmp_path):
    p = tmp_path / "weird.csv"
    p.write_bytes(b"a,b\n1,2\n3,4\n")
    with pytest.raises(SchemaError):
        parse_cboe_put(p)


def test_cboe_instructions_refuse_to_fake_url():
    msg = cboe_instructions()
    assert "cboe_put.csv" in msg
    assert "DataShop" in msg or "vendor" in msg.lower()
