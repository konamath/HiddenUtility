"""End-to-end test of the orchestrator with a fake session: fetch_all
downloads (from canned bytes), validates, and writes a manifest; verify
confirms the frozen bytes and catches tampering. Fully offline.
"""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from data.collect import fetch_all, verify_all
from data.sources import FRENCH_FILES
from data.test_sources import FakeSession, _french_zip_bytes, _nefin_csv_bytes


def _full_session():
    """Canned bytes for both automatable sources, sized above the schema
    min_rows so validation passes end to end."""
    # French daily block needs >= 1000 rows to pass french_schema; build a
    # long synthetic daily block.
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2001-01-02", periods=1500)
    header = ",Mkt-RF,SMB,HML,RMW,CMA,RF"
    body = []
    for d in dates:
        vals = rng.normal(0, 0.5, 6)                 # percent-scale values
        body.append(d.strftime("%Y%m%d") + "," +
                    ",".join(f"{v:.2f}" for v in vals))
    csv = ("preamble\n\n" + header + "\n" + "\n".join(body) +
           "\n\nAnnual Factors: January-December\n" + header +
           "\n2001," + ",".join(["1.0"] * 6)).encode("latin-1")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("ff5_daily.CSV", csv)
    ff5 = buf.getvalue()

    # momentum file with a "Mom" column, same length
    body_m = []
    for d in dates:
        body_m.append(d.strftime("%Y%m%d") + f",{rng.normal(0,0.5):.2f}")
    csv_m = ("preamble\n\n,Mom\n" + "\n".join(body_m)).encode("latin-1")
    bm = io.BytesIO()
    with zipfile.ZipFile(bm, "w") as z:
        z.writestr("mom_daily.CSV", csv_m)
    mom = bm.getvalue()

    return FakeSession({
        FRENCH_FILES["ff5_daily"]: ff5,
        FRENCH_FILES["mom_daily"]: mom,
        "nefin_factors.csv": _nefin_csv_bytes(n=1500),
    })


def test_fetch_all_writes_manifest_and_verifies(tmp_path, capsys):
    raw = tmp_path / "raw"
    man = tmp_path / "manifest.json"
    entries = fetch_all(raw, man, session=_full_session())

    # three automatable files frozen: two French + NEFIN
    assert {e.source for e in entries} == {"french", "nefin"}
    assert len(entries) == 3
    assert man.exists()

    out = capsys.readouterr().out
    assert "manual steps" in out                 # instructions were printed
    assert "cboe_put.csv" in out                 # CBOE instruction present

    # verify passes on the freshly written files
    assert verify_all(raw, man) == 0

    # tamper: verify now fails
    (raw / "nefin_factors.csv").write_bytes(b"corrupted")
    assert verify_all(raw, man) == 1
