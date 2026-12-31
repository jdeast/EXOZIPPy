"""The Gaia archive session and the DR4 epoch products
(utilities/gaiaarchive.py).  Offline: the epoch RVs and epoch photometry
are TOI-585's real DR4 DataLink VOTables (tests/fixtures/gaia_dr4, as the
archive delivered them on 2026-12-02), and the astroquery clients are
replaced by stubs wherever a request would be made.
"""

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from astropy.io.votable import parse
from astropy.table import Table

from exozippy.utilities import gaiaarchive as ga

FIX = Path(__file__).parent / "fixtures" / "gaia_dr4"
TOI585 = 5620894588719423616
RVS = FIX / f"EPOCH_PARAMETERS_RVS_SINGLE_Gaia_DR4_{TOI585}_DATAMODEL_GAIA.xml"
PHOT = FIX / f"EPOCH_PHOTOMETRY_Gaia_DR4_{TOI585}_DATAMODEL_GAIA.xml"
# A bright double-lined binary (gaiadr4.nss_two_body_orbit SB2, P = 5.51 d,
# K1 = 74.4, K2 = 88.2 km/s): its EPOCH_PARAMETERS_RVS_DOUBLE as delivered.
SB2 = 4589912359603418496
RVS2 = FIX / f"EPOCH_PARAMETERS_RVS_DOUBLE_Gaia_DR4_{SB2}_DATAMODEL_GAIA.xml"
SB2_P, SB2_K1, SB2_K2 = 5.514606978900061, 74.35820710310531, 88.15515759719321
# Gaia DR4 nss_two_body_orbit of TOI-585 (SB1): P and K1.
TOI585_P, TOI585_K1 = 5.54745720046746, 14.2553286177879


# ----------------------------------------------------------------------
# Epoch RVs
# ----------------------------------------------------------------------
def test_epoch_rvs_are_bjd_tcb_and_m_per_s_and_recover_the_dr4_orbit():
    """
    Given TOI-585's DR4 single-lined epoch RVs (36 valid transits),
    When they are read,
    Then the times are obs_time_rv + 2455197.5 (BJD_TCB), the RVs and errors
      are in m/s, and a sinusoid at the DR4 SB1 period has the DR4 K1 to
      within its scatter -- the file means what the header says.
    """
    raw = parse(str(RVS)).get_first_table().to_table()
    bjd, rv, err, n = ga.read_gaia_epoch_rvs(RVS.read_bytes(), TOI585)

    assert n == 36 and len(bjd) == 36
    np.testing.assert_allclose(
        bjd, np.sort(np.asarray(raw["obs_time_rv"])) + 2455197.5
    )
    assert np.all(err > 300) and np.all(err < 800)  # 0.4-0.7 km/s
    ph = 2 * np.pi * bjd / TOI585_P
    A = np.c_[np.ones_like(ph), np.sin(ph), np.cos(ph)]
    c = np.linalg.lstsq(A, rv, rcond=None)[0]
    assert np.hypot(c[1], c[2]) == pytest.approx(TOI585_K1 * 1000, rel=0.02)


def test_invalid_and_emission_line_epochs_are_dropped(tmp_path):
    """
    Given the same file with one transit flagged invalid and another with
      emission lines,
    When the RV file is written,
    Then both are left out and the header counts them.
    """
    vot = parse(str(RVS))
    arr = vot.get_first_table().array
    arr["rv_validity_flag"][0] = False
    arr["emission_lines"][1] = True
    buf = io.BytesIO()
    vot.to_xml(buf)

    out = tmp_path / "x.rv"
    n = ga.write_gaia_epoch_rvs(buf.getvalue(), out, TOI585)

    assert n == 34
    data = np.loadtxt(out)
    assert data.shape == (34, 3)
    assert "34 of 36 transits" in out.read_text()


def test_a_non_tcb_timesys_raises():
    text = RVS.read_text().replace('timescale="TCB"', 'timescale="TT"')
    with pytest.raises(ValueError, match="TCB"):
        ga.read_gaia_epoch_rvs(text.encode(), TOI585)


# ----------------------------------------------------------------------
# Epoch photometry
# ----------------------------------------------------------------------
def test_epoch_photometry_writes_three_normalized_light_curves(tmp_path):
    out = ga.write_gaia_epoch_photometry(PHOT.read_bytes(), tmp_path, TOI585)

    assert sorted(out) == ["bp", "g", "rp"]
    for band, (fname, n) in out.items():
        assert Path(fname).name.endswith(
            f".GaiaDR4_{band.upper()}.Gaia.Gaia{TOI585}.dat"
        )
        d = np.loadtxt(fname)
        assert len(d) == n > 50
        assert np.median(d[:, 1]) == pytest.approx(1.0)
        assert np.all(np.diff(d[:, 0]) >= 0)
        assert d[0, 0] > 2456800  # BJD, not days from 2010
        assert "time_scale: tcb" in Path(fname).read_text()


# ----------------------------------------------------------------------
# DataLink zips and DR3 -> DR4
# ----------------------------------------------------------------------
def _zip(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, b in members.items():
            z.writestr(n, b)
    return buf.getvalue()


def test_datalink_zip_unpacks_to_its_votable_or_none():
    assert ga.unpack_datalink_zip(_zip({"a.xml": b"<V/>"}), 1, "X") == b"<V/>"
    assert ga.unpack_datalink_zip(_zip({}), 1, "X") is None
    with pytest.raises(ValueError, match="expected one VOTable"):
        ga.unpack_datalink_zip(_zip({"a.xml": b"", "b.xml": b""}), 1, "X")


class _Archive:
    def __init__(self, table):
        self.table = table
        self.adql = []

    def query(self, adql):
        self.adql.append(adql)
        return self.table


def test_dr4_source_id_takes_the_probable_match():
    t = Table(
        {
            "source_id": [111, 222],
            "dr3_source_id": [5, 5],
            "angular_distance": [0.1, 5.0],
            "magnitude_difference": [3.0, 0.01],
            "probable_match": [False, True],
        }
    )
    sid, note = ga.dr4_source_id(_Archive(t), 5)
    assert sid == 222 and "probable match" in note and "2 DR4" in note
    with pytest.raises(ValueError, match="no DR4 source"):
        ga.dr4_source_id(_Archive(t[:0]), 5)


# ----------------------------------------------------------------------
# Login and the full-queue fallback
# ----------------------------------------------------------------------
def test_the_default_credentials_file_is_used_only_when_it_exists(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert ga.GaiaArchive().credentials_file is False
    (tmp_path / ".credentials").mkdir()
    (tmp_path / ".credentials" / "gaia.txt").write_text("u\np\n")
    assert ga.GaiaArchive().credentials_file == str(
        tmp_path / ".credentials" / "gaia.txt"
    )
    assert ga.GaiaArchive(credentials_file=False).credentials_file is False
    with pytest.raises(FileNotFoundError, match="does not exist"):
        ga.GaiaArchive(credentials_file=tmp_path / "nope")


class _Job:
    def __init__(self, result):
        self.result = result

    def get_results(self):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class _Gaia:
    def __init__(self, result):
        self.result = result

    def launch_job(self, adql):
        return _Job(self.result)


BUSY = RuntimeError(
    "Error 429: User (anonymous) has reached the maximum number of jobs"
)


def test_a_full_anonymous_queue_says_how_to_log_in(monkeypatch):
    a = ga.GaiaArchive(credentials_file=False, verbose=False)
    monkeypatch.setattr(a, "_connect", lambda login=True: None)
    a._gaia = _Gaia(BUSY)
    with pytest.raises(ga.GaiaArchiveBusy, match=r"\.credentials/gaia\.txt"):
        a.query("SELECT 1")


def test_a_full_logged_in_queue_falls_back_to_anonymous(monkeypatch):
    a = ga.GaiaArchive(credentials_file=False, verbose=False)
    a.logged_in = True
    a._gaia = _Gaia(BUSY)
    monkeypatch.setattr(a, "_connect", lambda login=True: None)

    def anonymous():
        a.logged_in = False
        a._gaia = _Gaia(Table({"x": [1]}))

    monkeypatch.setattr(a, "_anonymous", anonymous)
    assert list(a.query("SELECT 1")["x"]) == [1]
    assert a.logged_in is False


def test_other_errors_propagate(monkeypatch):
    a = ga.GaiaArchive(credentials_file=False, verbose=False)
    monkeypatch.setattr(a, "_connect", lambda login=True: None)
    a._gaia = _Gaia(RuntimeError("syntax error"))
    with pytest.raises(RuntimeError, match="syntax error"):
        a.query("SELECT")


# ----------------------------------------------------------------------
# Double-lined epoch RVs
# ----------------------------------------------------------------------
def test_double_lined_epoch_rvs_give_both_components_in_m_per_s(tmp_path):
    """
    Given a DR4 SB2's EPOCH_PARAMETERS_RVS_DOUBLE (56 transits, both
      components valid on each),
    When it is written,
    Then there is one RV file per component (_1 the primary, _2 the
      secondary) in BJD_TCB and m/s, and sinusoids at the DR4 period have
      the DR4 K1 and K2, in antiphase -- each file holds one star's lines.
    """
    out = ga.write_gaia_epoch_rvs_double(RVS2.read_bytes(), tmp_path, SB2)

    assert sorted(out) == [1, 2]
    fits = {}
    for k, (fname, n) in out.items():
        assert Path(fname).name == f"Gaia{SB2}.DR4.GaiaRVS_{k}.rv"
        d = np.loadtxt(fname)
        assert len(d) == n == 56
        assert d[0, 0] > 2456800
        ph = 2 * np.pi * d[:, 0] / SB2_P
        X = np.column_stack([np.ones_like(ph), np.cos(ph), np.sin(ph)])
        c, *_ = np.linalg.lstsq(X, d[:, 1], rcond=None)
        fits[k] = c
    K1 = np.hypot(*fits[1][1:]) / 1e3
    K2 = np.hypot(*fits[2][1:]) / 1e3
    assert K1 == pytest.approx(SB2_K1, rel=0.1)
    assert K2 == pytest.approx(SB2_K2, rel=0.1)
    # antiphase: the two sinusoids' unit vectors point opposite ways
    u1 = fits[1][1:] / np.hypot(*fits[1][1:])
    u2 = fits[2][1:] / np.hypot(*fits[2][1:])
    assert float(u1 @ u2) < -0.95
    assert "secondary component" in Path(out[2][0]).read_text()


def test_the_single_lined_reader_can_return_transit_ids():
    bjd, rv, err, n, tid = ga.read_gaia_epoch_rvs(
        RVS.read_bytes(), TOI585, transit_ids=True
    )
    assert len(tid) == len(bjd) and tid.dtype == np.int64
    assert len(set(tid.tolist())) == len(tid)
