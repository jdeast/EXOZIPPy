"""exozippy-prepplanet (utilities/prepplanet.py): names, TOI and Gaia DR4
starting values, the params/SED blocks and the starter fit.

Offline: SIMBAD, ExoFOP, mkticsed and the light-curve download are
replaced by stubs, the Gaia archive by a fake that answers from the real
DR4 rows of TOI-585 (copied from the archive on 2026-12-02) and the real
DataLink VOTables in tests/fixtures/gaia_dr4.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.table import Table

from exozippy.utilities import getdata, mkticsed
from exozippy.utilities import prepplanet as pp

FIX = Path(__file__).parent / "fixtures" / "gaia_dr4"
TOI585 = 5620894588719423616
TIC585 = "190990336"
RVS = FIX / f"EPOCH_PARAMETERS_RVS_SINGLE_Gaia_DR4_{TOI585}_DATAMODEL_GAIA.xml"
PHOT = FIX / f"EPOCH_PHOTOMETRY_Gaia_DR4_{TOI585}_DATAMODEL_GAIA.xml"

TOI_CSV = (
    "TIC ID,TOI,TESS Disposition,TFOPWG Disposition,Epoch (BJD),"
    "Period (days),Duration (hours),Depth (ppm)\n"
    f"{TIC585},585.01,PC,APC,2460009.617078,5.547255,4.835,11569\n"
    "999,999.01,PC,FP,2459000.0,1.0,1.0,100\n"
)

# gaiadr4.nss_two_body_orbit of TOI-585 (SB1) -- the archive's values.
NSS_585 = {
    "source_id": TOI585,
    "solution_type": "SB1",
    "significance": 115.248535,
    "period": 5.54745720046746,
    "t_periastron": 2.0111967717729136,
    "eccentricity": 0.012203214370518604,
    "arg_periastron": 347.0711042509868,
    "semi_amplitude_primary": 14.2553286177879,
    "center_of_mass_velocity": -4.722966004571731,
    "center_of_mass_velocity_error": 0.08923748,
    "inclination": np.nan,
    "pos_ascending_node": np.nan,
    "a_thiele_innes": np.nan,
    "b_thiele_innes": np.nan,
    "f_thiele_innes": np.nan,
    "g_thiele_innes": np.nan,
}
SOURCE_585 = {
    "source_id": TOI585,
    "ra": 134.373,
    "dec": -39.778,
    "ref_epoch": 2017.5,
    "parallax": 6.3,
    "parallax_error": 0.012,
    "tentative_parallax_bias": -0.02,
    "pmra": -15.2,
    "pmra_error": 0.01,
    "pmdec": 0.24,
    "pmdec_error": 0.01,
    "ruwe": 1.0,
    "phot_g_mean_mag": 9.33,
    "phot_g_mean_flux_over_error": 2000.0,
    "phot_bp_mean_mag": 9.6,
    "phot_bp_mean_flux_over_error": 1000.0,
    "phot_rp_mean_mag": 8.9,
    "phot_rp_mean_flux_over_error": 1000.0,
    "radial_velocity": -0.32,
    "radial_velocity_error": 2.16,
    "has_systemic_rv": False,
    "rv_assumed_sb2": False,
    "fraction_double_lined": 0.0,
}


def _table(d):
    return Table({k: [v] for k, v in d.items()})


class FakeArchive:
    """Answers the ADQL prepplanet sends, and the DataLink products."""

    def __init__(
        self,
        dr4=TOI585,
        astrometry=None,
        nss=(NSS_585,),
        neighbours=(),
        rvs=(),
    ):
        self.neighbours = list(neighbours)
        self.rvs = list(rvs)
        self.dr4 = dr4
        self.astrometry = astrometry
        self.nss = list(nss)
        self.adql = []
        self.datalinks = []

    def query(self, adql):
        self.adql.append(adql)
        if "dr3_neighbourhood" in adql:
            return Table(
                {
                    "source_id": [self.dr4],
                    "dr3_source_id": [TOI585],
                    "angular_distance": [0.1],
                    "magnitude_difference": [0.01],
                    "probable_match": [True],
                }
            )
        if "CONTAINS" in adql:
            return Table(
                {
                    "source_id": np.array(
                        [n[0] for n in self.neighbours], dtype=np.int64
                    ),
                    "phot_g_mean_mag": [n[2] for n in self.neighbours],
                    "sep": [n[1] for n in self.neighbours],
                }
            )
        if "gaiadr4.gaia_source" in adql:
            return _table(SOURCE_585)
        if "nss_two_body_orbit" in adql:
            if not self.nss:
                return Table({"source_id": np.array([], dtype=np.int64)})
            return Table(
                rows=[list(r.values()) for r in self.nss],
                names=list(self.nss[0]),
            )
        if "rvs_two_body_orbit" in adql and self.rvs:
            return Table(
                rows=[list(r.values()) for r in self.rvs],
                names=list(self.rvs[0]),
            )
        if "gaiadr3.gaia_source" in adql:
            return Table({"pmra": [-15.209], "pmdec": [0.244]})
        return Table({"source_id": np.array([], dtype=np.int64)})

    def datalink(self, source_id, retrieval_type, release="Gaia DR4"):
        self.datalinks.append(retrieval_type)
        return {
            "EPOCH_PARAMETERS_RVS_SINGLE": RVS.read_bytes(),
            "EPOCH_PHOTOMETRY": PHOT.read_bytes(),
            "EPOCH_ASTROMETRY": self.astrometry,
        }.get(retrieval_type)


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """No SIMBAD, ExoFOP, Vizier or MAST: stubs that record their calls."""
    calls = {"mkticsed": 0, "getdata": 0}

    def fake_mkticsed(tic, star_name, outpath, name, priorfile, sedfile):
        calls["mkticsed"] += 1
        Path(priorfile).write_text(
            "# mkticsed\nstar.Host.teff:\n    initval: 6100\n\n"
            "star.Host.parallax:\n    mu: 6.33\n    sigma: 0.02\n"
        )
        Path(sedfile).write_text("model: NextGen\nnstars: 1\nfilters:\n")
        return {"ticid": tic, "gaia_id": str(TOI585)}

    def fake_run(args):
        calls["getdata"] += 1
        Path(
            args.path, f"n20190228.TESS.TESS.{args.id}.S08.0120.SPOC.dat"
        ).write_text("2458500 1 0.001\n")

    monkeypatch.setattr(mkticsed, "mkticsed", fake_mkticsed)
    monkeypatch.setattr(getdata, "run", fake_run)
    monkeypatch.setattr(
        pp,
        "exofop_target",
        lambda t: {"tic": TIC585, "dr3": TOI585, "tois": [585]},
    )
    monkeypatch.setattr(
        pp,
        "resolve_names",
        lambda name, tic=None, source_id=None: {"tic": None, "dr3": None},
    )
    toi = tmp_path / "toi.csv"
    toi.write_text(TOI_CSV)
    return calls, toi


# ----------------------------------------------------------------------
# Pieces
# ----------------------------------------------------------------------
def test_thiele_innes_converts_to_the_campbell_elements_gaia_lists():
    """TOI-877's host, gaiadr4.nss_two_body_orbit OrbitalAlternative: the
    archive lists both A,B,F,G and (a0, i, omega, Omega); the conversion
    reproduces the latter."""
    a0, inc, w, W = pp.thiele_innes_to_campbell(
        0.10419923796859673,
        -1.8762843822723854,
        0.4600819294185955,
        -0.5432426792273013,
    )
    assert a0 == pytest.approx(1.9672203058296625, rel=1e-9)
    assert inc == pytest.approx(77.96927169466578, abs=1e-7)
    assert w == pytest.approx(162.39445430263572, abs=1e-7)
    assert W == pytest.approx(96.96279958435751, abs=1e-7)


def test_the_toi_table_is_filtered_to_the_tic_and_sorted():
    rows = pp.parse_toi_table(TOI_CSV, TIC585)
    assert [r["toi"] for r in rows] == ["585.01"]
    assert rows[0]["period"] == 5.547255 and rows[0]["disposition"] == "APC"


def test_nss_starts_are_in_exozippy_names_and_units():
    starts, _ = pp.nss_starts(NSS_585, 2017.5, "nss_two_body_orbit")
    s = {(c, p): v for c, p, v, _ in starts}
    e, w = NSS_585["eccentricity"], math.radians(NSS_585["arg_periastron"])
    assert s[("orbit", "secosw")] == pytest.approx(math.sqrt(e) * math.cos(w))
    assert s[("orbit", "sesinw")] == pytest.approx(math.sqrt(e) * math.sin(w))
    assert s[("planet", "K")] == pytest.approx(14255.3286177879)
    # t_periastron is days from ref_epoch J2017.5 (TCB): JD 2457936.875,
    # minus TCB - TDB (~20 s) for BJD_TDB.
    tp = 2457936.875 + NSS_585["t_periastron"]
    assert s[("orbit", "tp")] == pytest.approx(tp - 19.9 / 86400, abs=2e-5)
    assert ("orbit", "cosi") not in s  # an SB1 has no inclination


def test_the_block_is_replaced_not_duplicated_and_the_rest_kept(tmp_path):
    f = tmp_path / "x.params.yaml"
    f.write_text("star.A.teff:\n  initval: 5000\n")
    pp.write_block(f, ["a: 1"])
    pp.write_block(f, ["a: 2"])
    text = f.read_text()
    assert text.count(pp.BLOCK_BEGIN) == 1 and "a: 2" in text
    assert "a: 1" not in text and text.startswith("star.A.teff:")
    assert yaml.safe_load(text) == {"star.A.teff": {"initval": 5000}, "a": 2}


def test_a_key_set_outside_the_block_is_not_repeated():
    lines = pp.params_block(
        [("star.H.teff", 6000.0, "why"), ("orbit.b.period", 2.0, "toi")],
        [],
        {"star.H.teff"},
    )
    assert lines[0].startswith("# star.H.teff")
    assert "orbit.b.period:" in lines


# ----------------------------------------------------------------------
# The whole run
# ----------------------------------------------------------------------
def _run(tmp_path, toi, archive, **kw):
    return pp.prepplanet(
        "TOI-585",
        path=tmp_path / "toi585",
        toi_table=toi,
        archive=archive,
        **kw,
    )


def test_toi585_gets_toi_and_nss_starts_and_a_joint_starter_fit(
    offline, tmp_path
):
    """
    Given TOI-585 (TOI 585.01; Gaia DR4 SB1 at the same period) with DR4
      epoch RVs and photometry but no epoch astrometry,
    When prepplanet runs,
    Then the params block seeds b's period/tc/p from the TOI and e/omega/K
      from the NSS orbit (tp only as a comment: tc fixes the phase), the DR4
      catalogue values are all commented out, the SED gets commented DR4
      rows, and the starter fit has the transit, the SED and the GaiaRVS
      instrument (time_scale tcb), the DR4 photometry commented out.
    """
    calls, toi = offline
    rep = _run(tmp_path, toi, FakeArchive())
    d = tmp_path / "toi585"

    params = yaml.safe_load((d / "toi585.params.yaml").read_text())
    assert params["orbit.b.period"]["initval"] == 5.547255
    assert params["orbit.b.tc"]["initval"] == 2460009.617078
    assert params["planet.b.p"]["initval"] == pytest.approx(
        math.sqrt(11569e-6)
    )
    assert params["planet.b.K"]["initval"] == pytest.approx(14255.33, abs=0.01)
    assert "orbit.b.secosw" in params and "orbit.b.sesinw" in params
    assert "orbit.b.tp" not in params
    assert all(
        "mu" not in v and "sigma" not in v
        for k, v in params.items()
        if k.startswith(("orbit.", "planet."))
    )
    # mkticsed's DR3 parallax prior stays the only active one
    assert params["star.Host.parallax"] == {"mu": 6.33, "sigma": 0.02}
    text = (d / "toi585.params.yaml").read_text()
    assert "# star.Host.parallax: {mu: 6.32000" in text  # 6.3 - (-0.02)
    assert "# star.Host.rv: {mu: -4723.0" in text
    assert text.count("pending review of the DR4 papers") >= 4

    sed = (d / "toi585.sed.yaml").read_text()
    assert '# - name: "GAIA/GAIA4.G"' in sed
    assert yaml.safe_load(sed)["filters"] is None  # nothing enabled

    fit = yaml.safe_load((d / "toi585.yaml").read_text())
    assert [p["name"] for p in fit["planet"]] == ["b"]
    assert fit["rvinstrument"] == [
        {
            "name": "GaiaRVS",
            "file": f"Gaia{TOI585}.DR4.GaiaRVS.rv",
            "time_scale": "tcb",
        }
    ]
    assert "astrometryinstrument" not in fit
    assert fit["transit"][0]["band"] == "TESS"
    assert fit["transit"][0]["exptime_s"] == 120
    assert "GaiaDR4_G" in (d / "toi585.yaml").read_text()  # commented
    assert any("epoch astrometry" in m for m in rep.missed)
    assert calls == {"mkticsed": 1, "getdata": 1}


def test_a_second_run_is_idempotent(offline, tmp_path):
    calls, toi = offline
    _run(tmp_path, toi, FakeArchive())
    d = tmp_path / "toi585"
    before = {f.name: f.read_text() for f in d.iterdir()}
    _run(tmp_path, toi, FakeArchive())
    after = {f.name: f.read_text() for f in d.iterdir()}
    assert before == after
    assert calls["mkticsed"] == 1  # the existing files were kept


def test_an_unmatched_nss_orbit_is_its_own_companion(offline, tmp_path):
    """A DR4 orbit at no TOI's period (TOI-877's host: 1191 d) becomes
    companion B, seeded from the NSS solution, period and tp included."""
    calls, toi = offline
    nss = dict(
        NSS_585,
        period=1190.84,
        solution_type="Orbital",
        inclination=77.97,
        pos_ascending_node=96.96,
        semi_amplitude_primary=np.nan,
    )
    rvs = {
        "source_id": TOI585,
        "period": 1191.18,
        "semi_amplitude_primary": 7.0643573,
    }
    _run(tmp_path, toi, FakeArchive(nss=[nss], rvs=[rvs]))
    d = tmp_path / "toi585"
    params = yaml.safe_load((d / "toi585.params.yaml").read_text())
    assert params["orbit.B.period"]["initval"] == 1190.84
    assert params["orbit.B.cosi"]["initval"] == pytest.approx(
        math.cos(math.radians(77.97))
    )
    assert params["orbit.B.bigomega"]["initval"] == 96.96
    assert "orbit.B.tp" in params
    # K from the RVS-only orbit at the same period (astrometry has none)
    assert params["planet.B.K"]["initval"] == pytest.approx(7064.3573)
    fit = yaml.safe_load((d / "toi585.yaml").read_text())
    assert [p["name"] for p in fit["planet"]] == ["b", "B"]


def test_dr4_epoch_astrometry_goes_in_the_starter_fit(offline, tmp_path):
    """With the epoch astrometry in hand the fit gets the GaiaDR4
    instrument (gaia_epoch, source_id, epoch J2017.5 in BJD_TDB) and the
    star's ra/dec start is the file's reference point."""
    calls, toi = offline
    pre = (
        Path(__file__).parent.parent
        / "examples"
        / "HD114762"
        / ("Gaia3937211745905473024.DR4prerelease.epoch_astrometry.xml")
    )
    hd = 3937211745905473024
    _run(
        tmp_path,
        toi,
        FakeArchive(dr4=hd, astrometry=pre.read_bytes()),
        lightcurves=False,
    )
    d = tmp_path / "toi585"
    fit = yaml.safe_load((d / "toi585.yaml").read_text())
    (ast,) = fit["astrometryinstrument"]
    assert ast["data_format"] == "gaia_epoch" and ast["source_id"] == hd
    assert ast["epoch"] == pytest.approx(2457936.875 - 19.9 / 86400, abs=2e-5)
    params = yaml.safe_load((d / "toi585.params.yaml").read_text())
    assert params["star.Host.ra"]["initval"] == pytest.approx(198.0793, 1e-4)
    assert params["star.Host.pm_ra"]["initval"] == -15.209


def test_the_cli_parses(monkeypatch):
    seen = {}
    monkeypatch.setattr(pp, "prepplanet", lambda t, **kw: seen.update(kw, t=t))
    pp.main(["KELT-4A", "-p", "x", "--no-gaia-login", "--tic", "165297570"])
    assert seen["t"] == "KELT-4A" and seen["gaia_login"] is False
    assert seen["tic"] == "165297570" and seen["path"] == "x"


def test_a_close_neighbour_warns_that_the_gaia_rvs_may_be_blended(
    offline, tmp_path
):
    """A DR4 source within 2 arcsec (TOI-568's case: a scan-angle term in
    the epoch RVs) keeps GaiaRVS in the fit but warns, in the summary and
    above the instrument."""
    calls, toi = offline
    rep = _run(tmp_path, toi, FakeArchive(neighbours=[(42, 1.1, 10.5)]))
    assert any("may be blended" in m for m in rep.missed)
    text = (tmp_path / "toi585" / "toi585.yaml").read_text()
    assert "# WARNING: a neighbour within ~2.0 arcsec: Gaia DR4 42" in text
    assert yaml.safe_load(text)["rvinstrument"][0]["name"] == "GaiaRVS"
