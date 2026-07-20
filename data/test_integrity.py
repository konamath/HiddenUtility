"""Tests for the integrity core: schema validation catches each failure
mode a real download can produce, and the SHA256 manifest detects any
byte-level drift from the frozen snapshot. All offline and deterministic.
"""

import json

import numpy as np
import pandas as pd
import pytest

from data.integrity import (ManifestEntry, Schema, SchemaError, sha256_file,
                            validate_frame, verify_against_manifest,
                            write_manifest)

COLS = ("Mkt_RF", "SMB", "HML")


def good_frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2001-01-02", periods=n)
    data = {c: rng.normal(0.0, 0.01, n) for c in COLS}
    return pd.DataFrame({"date": dates, **data})


# ---------------------------------------------------------- schema: accept

def test_valid_frame_passes():
    validate_frame(good_frame(), Schema(COLS))          # must not raise


def test_extra_columns_are_allowed():
    df = good_frame()
    df["RMW"] = 0.001                                   # source added a factor
    validate_frame(df, Schema(COLS))                    # still valid


def test_datetime_index_instead_of_column():
    df = good_frame().set_index("date")
    validate_frame(df, Schema(COLS))                    # index form accepted


# ---------------------------------------------------------- schema: reject

def test_missing_column_fails():
    df = good_frame().drop(columns=["SMB"])
    with pytest.raises(SchemaError):
        validate_frame(df, Schema(COLS))


def test_unsorted_dates_fail():
    df = good_frame()
    df = df.iloc[::-1].reset_index(drop=True)           # reversed
    with pytest.raises(SchemaError):
        validate_frame(df, Schema(COLS))


def test_duplicate_dates_fail():
    df = good_frame()
    df.loc[df.index[5], "date"] = df.loc[df.index[4], "date"]
    with pytest.raises(SchemaError):
        validate_frame(df, Schema(COLS))


def test_too_few_rows_fails():
    with pytest.raises(SchemaError):
        validate_frame(good_frame(n=100), Schema(COLS, min_rows=250))


def test_percent_scale_is_caught():
    # The classic bug: source is in percent, code expects decimal. A 1%
    # day becomes 1.0, far outside [-0.5, 0.5]. Must fail, loudly.
    df = good_frame()
    df[list(COLS)] = df[list(COLS)] * 100.0
    with pytest.raises(SchemaError):
        validate_frame(df, Schema(COLS))


def test_missing_values_fail_by_default():
    df = good_frame()
    df.loc[df.index[10], "HML"] = np.nan
    with pytest.raises(SchemaError):
        validate_frame(df, Schema(COLS))
    # ... but are tolerated when the schema allows it
    validate_frame(df, Schema(COLS, allow_missing=True))


# -------------------------------------------------------------- manifest

def test_manifest_roundtrip_and_tamper_detection(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    f1 = raw / "french.csv"
    f1.write_bytes(b"date,Mkt_RF\n2001-01-02,0.001\n")
    f2 = raw / "nefin.csv"
    f2.write_bytes(b"date,Rm_minus_Rf\n2001-01-02,0.002\n")

    entries = [ManifestEntry.from_file("french", f1),
               ManifestEntry.from_file("nefin", f2)]
    man = tmp_path / "manifest.json"
    write_manifest(entries, man)

    payload = json.loads(man.read_text())
    assert payload["schema"] == "atlas-data-manifest/1"
    assert [e["source"] for e in payload["files"]] == ["french", "nefin"]

    # untouched: no problems
    assert verify_against_manifest(man, raw) == []

    # tamper with one byte: mismatch reported for exactly that file
    f1.write_bytes(b"date,Mkt_RF\n2001-01-02,0.999\n")
    problems = verify_against_manifest(man, raw)
    assert len(problems) == 1 and "french.csv" in problems[0]

    # delete the other: reported missing
    f2.unlink()
    problems = verify_against_manifest(man, raw)
    assert any("missing" in p and "nefin.csv" in p for p in problems)


def test_sha256_matches_hashlib(tmp_path):
    import hashlib
    p = tmp_path / "x.bin"
    payload = b"the quick brown fox" * 1000
    p.write_bytes(payload)
    assert sha256_file(p) == hashlib.sha256(payload).hexdigest()
