import os

import numpy as np
import pytest

from ellinv import survey

C = os.path.join(os.path.dirname(__file__), "..", "data", "cache")


def test_utc_to_tdb_offsets():
    assert (survey.utc_to_tdb(2460000.5) - 2460000.5) * 86400 == pytest.approx(69.184, abs=1e-3)
    assert (survey.utc_to_tdb(2451545.0) - 2451545.0) * 86400 == pytest.approx(64.184, abs=1e-3)


def test_calendar_jd():
    assert survey._jd(2000, 1, 1.5) == pytest.approx(2451545.0)
    assert survey._jd(1923, 8, 13.03437) == pytest.approx(2423644.53437, abs=1e-5)


@pytest.mark.skipif(not os.path.exists(os.path.join(C, "1000.rwo")), reason="no cached rwo")
def test_parse_rwo_dh2026_selection():
    txt = open(os.path.join(C, "1000.rwo")).read()
    ph = survey.parse_rwo(txt)
    assert set(ph.source) <= set(survey.DH2026_CODES.values())
    assert ph.jd_utc.max() < survey._jd(2024, 1, 1.0)
    # every kept magnitude has exactly two decimals in the file
    assert np.allclose(np.round(ph.mag, 2), ph.mag)
    one_decimal = survey.parse_rwo(txt, two_decimals=False)
    assert len(one_decimal.mag) > len(ph.mag)


@pytest.mark.skipif(not os.path.exists(os.path.join(C, "1000_gaia.csv")), reason="no cached Gaia")
def test_gaia_one_point_per_transit():
    txt = open(os.path.join(C, "1000_gaia.csv")).read()
    nrows = len(txt.strip().splitlines()) - 1
    ph = survey.parse_gaia(txt)
    assert 0 < len(ph.mag) < nrows
    assert np.all(np.diff(np.sort(ph.jd_utc)) > 0.01)


@pytest.mark.skipif(not os.path.exists(os.path.join(C, "100495_tess.lc")), reason="no cached TESS file")
def test_parse_tess_good_points_and_sectors():
    txt = open(os.path.join(C, "100495_tess.lc")).read()
    ph = survey.parse_tess(txt)
    flags = [int(l.split()[9]) for l in txt.splitlines() if l.strip()]
    assert len(ph.mag) == sum(f == 0 for f in flags)
    assert set(ph.source) == {"TESS"} and set(ph.observer) == {survey.TESS_HORIZONS_ID}
    assert all(b.startswith("S") for b in ph.band)
