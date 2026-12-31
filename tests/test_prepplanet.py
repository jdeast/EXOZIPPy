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

from exozippy.utilities import getdata, getroman, mkticsed
from exozippy.utilities import prepplanet as pp

FIX = Path(__file__).parent / "fixtures" / "gaia_dr4"
TOI585 = 5620894588719423616
TIC585 = "190990336"
RVS = FIX / f"EPOCH_PARAMETERS_RVS_SINGLE_Gaia_DR4_{TOI585}_DATAMODEL_GAIA.xml"
SB2 = 4589912359603418496
RVS2 = FIX / f"EPOCH_PARAMETERS_RVS_DOUBLE_Gaia_DR4_{SB2}_DATAMODEL_GAIA.xml"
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
        pairs=(),
        source=None,
        all_source_rvs=None,
        double=None,
    ):
        """``neighbours``: (source_id, sep [arcsec], G, PA [deg]) of
        gaia_source rows near the target; ``pairs``: nss_resolved_pair rows
        (their other member's G from ``neighbours``)."""
        self.source = dict(SOURCE_585, **(source or {}))
        self.all_source_rvs = all_source_rvs
        self.pairs = list(pairs)
        self.double = double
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
            ra0, dec0 = self.source["ra"], self.source["dec"]
            ras, decs = [], []
            for n in self.neighbours:
                pa = math.radians(n[3])
                ras.append(
                    ra0
                    + n[1] / 3600 * math.sin(pa) / math.cos(math.radians(dec0))
                )
                decs.append(dec0 + n[1] / 3600 * math.cos(pa))
            return Table(
                {
                    "source_id": np.array(
                        [n[0] for n in self.neighbours], dtype=np.int64
                    ),
                    "ra": np.array(ras, dtype=float),
                    "dec": np.array(decs, dtype=float),
                    "phot_g_mean_mag": np.array(
                        [n[2] for n in self.neighbours], dtype=float
                    ),
                }
            )
        if "nss_resolved_pair" in adql:
            if not self.pairs:
                return Table({"source_id": np.array([], dtype=np.int64)})
            return Table(
                rows=[list(r.values()) for r in self.pairs],
                names=list(self.pairs[0]),
            )
        if "gaiadr4.all_source_rvs" in adql:
            if not self.all_source_rvs:
                return Table({"source_id": np.array([], dtype=np.int64)})
            return _table(self.all_source_rvs)
        if "gaiadr4.gaia_source" in adql:
            for n in self.neighbours:
                if f"source_id = {n[0]}" in adql:
                    return Table(
                        {"source_id": [n[0]], "phot_g_mean_mag": [n[2]]}
                    )
            return _table(self.source)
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
            "EPOCH_PARAMETERS_RVS_DOUBLE": self.double,
        }.get(retrieval_type)


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """No SIMBAD, ExoFOP, Vizier or MAST: stubs that record their calls."""
    calls = {"mkticsed": 0, "getdata": 0}

    def fake_mkticsed(tic, star_name, outpath, name, priorfile, sedfile):
        calls["mkticsed"] += 1
        Path(priorfile).write_text(
            "# mkticsed\nstar.Host.teff:\n    initval: 6100\n\n"
            "star.Host.logmass:\n    initval: 0.0\n\n"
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
    # The Roman step always runs; offline, the star is outside the footprint.
    calls["roman"] = []
    monkeypatch.setattr(
        getroman,
        "search",
        lambda ra, dec, **kw: calls["roman"].append((ra, dec)) or [],
    )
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
      rows, and the starter fit has the transit, the SED, the GaiaRVS
      instrument (time_scale tcb) and the Gaia G epoch photometry (it covers
      transits), BP/RP commented out.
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
    # The G epoch photometry covers transits of 585.01 (6 of 101 epochs
    # within duration/2 + 0.05 d): in the fit, on the DR3 G curve with
    # Kepler limb darkening; BP and RP stay commented out.
    g = [t for t in fit["transit"] if t["name"] == "GaiaDR4_G"]
    assert g == [
        {
            "name": "GaiaDR4_G",
            "file": f"n20141103.GaiaDR4_G.Gaia.Gaia{TOI585}.dat",
            "band": "GaiaG",
            "time_scale": "tcb",
        }
    ]
    assert {
        "name": "GaiaG",
        "filter": "GAIA/GAIA3.G",
        "claret_filter": "Kepler",
    } in fit["band"]
    fit_text = (d / "toi585.yaml").read_text()
    assert '# - name: "GaiaDR4_BP"' in fit_text
    assert "6 of 101 epochs in a predicted transit window" in fit_text
    assert any("epoch astrometry" in m for m in rep.missed)
    assert calls == {
        "mkticsed": 1,
        "getdata": 1,
        "roman": [(134.373, -39.778)],
    }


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
        "semi_amplitude_primary": 0.070643573,  # a planet: m sin i ~ 4 MJ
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
    assert params["planet.B.K"]["initval"] == pytest.approx(70.643573)
    fit = yaml.safe_load((d / "toi585.yaml").read_text())
    assert [p["name"] for p in fit["planet"]] == ["b", "B"]
    assert fit["orbit"][1] == {
        "name": "B",
        "primary": ["Host"],
        "companion": ["B"],
    }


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
    # DR4 before DR3: the gaia_source pm (the SB1 orbit has no astrometry)
    assert params["star.Host.pm_ra"]["initval"] == -15.2
    assert params["star.Host.pm_dec"]["initval"] == 0.24


def test_the_cli_parses(monkeypatch):
    seen = {}
    monkeypatch.setattr(pp, "prepplanet", lambda t, **kw: seen.update(kw, t=t))
    pp.main(["KELT-4A", "-p", "x", "--no-gaia-login", "--tic", "165297570"])
    assert seen["t"] == "KELT-4A" and seen["gaia_login"] is False
    assert seen["tic"] == "165297570" and seen["path"] == "x"


def test_a_faint_neighbour_warns_but_keeps_the_gaia_rvs(offline, tmp_path):
    """A DR4 source within 2 arcsec whose predicted pull (kappa f rho) is
    below the RV errors keeps GaiaRVS in the fit, with the amplitude in
    the summary and above the instrument."""
    calls, toi = offline
    rep = _run(
        tmp_path, toi, FakeArchive(neighbours=[(42, 1.9, 9.33 + 8.0, 30.0)])
    )
    warn = [m for m in rep.missed if "may be blended" in m]
    assert len(warn) == 1 and "Gaia DR4 42 at 1900 mas, PA 30.0" in warn[0]
    assert "below the RV errors" in warn[0]
    text = (tmp_path / "toi585" / "toi585.yaml").read_text()
    assert "# WARNING: Gaia DR4 epoch RVs may be blended" in text
    assert "predicted RV term 0.17 km/s" in text
    assert yaml.safe_load(text)["rvinstrument"][0]["name"] == "GaiaRVS"


def test_a_bright_close_neighbour_takes_the_gaia_rvs_out(offline, tmp_path):
    """
    Given a resolved pair (nss_resolved_pair: 291 mas, the target the
      SECONDARY, so the PA flips) 0.84 mag fainter,
    When prepplanet runs,
    Then the predicted kappa f rho ~ 13.3 km/s exceeds the epoch errors, so
      GaiaRVS is written commented out with why, its gamma is not seeded
      (the config would refuse a key for an undeclared instrument), and the
      summary says so.
    """
    calls, toi = offline
    pair = {
        "source_id": 77,
        "source_id_secondary": TOI585,
        "separation": 291.0,
        "position_angle": 10.6,
    }
    rep = _run(
        tmp_path,
        toi,
        FakeArchive(
            pairs=[pair], neighbours=[(77, 0.291, 9.33 + 0.84, 190.6)]
        ),
    )
    warn = [m for m in rep.missed if "may be blended" in m]
    assert len(warn) == 1 and "PA 190.6 deg" in warn[0]  # 10.6 + 180
    assert "13.3" in warn[0] and "left OUT" in warn[0]
    d = tmp_path / "toi585"
    text = (d / "toi585.yaml").read_text()
    assert "rvinstrument" not in yaml.safe_load(text)
    assert '#   - name: "GaiaRVS"' in text or '# - name: "GaiaRVS"' in text
    assert "jdeast/EXOZIPPy#640" in text
    params = (d / "toi585.params.yaml").read_text()
    assert "rvinstrument.GaiaRVS.gamma:" not in params


def test_gaia_is_the_absolute_rv_reference(offline, tmp_path):
    """GaiaRVS's gamma is seeded from the DR4 systemic velocity (the NSS
    center_of_mass_velocity) and said to be the absolute systemic
    velocity; star.rv stays a comment pointing at the issue that would
    declare it."""
    calls, toi = offline
    _run(tmp_path, toi, FakeArchive())
    d = tmp_path / "toi585"
    params = yaml.safe_load((d / "toi585.params.yaml").read_text())
    assert params["rvinstrument.GaiaRVS.gamma"] == {"initval": -4723.0}
    text = (d / "toi585.params.yaml").read_text()
    assert "IS the systemic velocity (jdeast/EXOZIPPy#639)" in text
    assert "star.Host.rv" not in params
    assert "gamma IS the systemic velocity" in (d / "toi585.yaml").read_text()


def test_the_nss_proper_motion_is_preferred(offline, tmp_path):
    """An NSS orbit with an astrometric solution gives the pm start (it
    models the orbit), before gaia_source and DR3."""
    calls, toi = offline
    pre = (
        Path(__file__).parent.parent
        / "examples"
        / "HD114762"
        / ("Gaia3937211745905473024.DR4prerelease.epoch_astrometry.xml")
    )
    nss = dict(NSS_585, pmra=-6.43, pmdec=1.5)
    _run(
        tmp_path,
        toi,
        FakeArchive(
            dr4=3937211745905473024, astrometry=pre.read_bytes(), nss=[nss]
        ),
        lightcurves=False,
    )
    d = tmp_path / "toi585"
    params = yaml.safe_load((d / "toi585.params.yaml").read_text())
    assert params["star.Host.pm_ra"]["initval"] == -6.43
    assert params["star.Host.pm_dec"]["initval"] == 1.5
    assert (
        "nss_two_body_orbit SB1 pmra" in (d / "toi585.params.yaml").read_text()
    )


def test_toi585s_companion_is_a_star_but_stays_a_planet_body(
    offline, tmp_path
):
    """K1 = 14.26 km/s at 5.55 d about a 1 Msun host is m sin i = 0.13 Msun:
    a star.  It is also the TOI's transiting body, and a star cannot eclipse
    a star yet, so it stays planet b with a prominent warning."""
    calls, toi = offline
    rep = _run(tmp_path, toi, FakeArchive())
    d = tmp_path / "toi585"
    fit = (d / "toi585.yaml").read_text()
    assert "# WARNING: b IS A STAR" in fit and "jdeast/EXOZIPPy#630" in fit
    assert [p["name"] for p in yaml.safe_load(fit)["planet"]] == ["b"]
    assert any("b IS A STAR" in m for m in rep.missed)


def test_an_unmatched_stellar_companion_is_a_star_body(offline, tmp_path):
    """
    Given a DR4 orbit at no TOI's period whose K implies a stellar mass
      (K = 7.06 km/s at 1191 d, i = 78 deg, host 1 Msun: 0.45 Msun),
    When prepplanet runs,
    Then the companion is star B (mist off) on orbit B about the host, its
      mass seeds star.B.logmass, and there is no planet B and no K start.
    """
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
    fit = yaml.safe_load((d / "toi585.yaml").read_text())
    assert fit["star"] == [{"name": "Host"}, {"name": "B", "mist": False}]
    assert [p["name"] for p in fit["planet"]] == ["b"]
    assert {"name": "B", "primary": ["Host"], "companion": ["B"]} in fit[
        "orbit"
    ]
    params = yaml.safe_load((d / "toi585.params.yaml").read_text())
    assert "planet.B.K" not in params and "orbit.B.K" not in params
    m2 = 10 ** params["star.B.logmass"]["initval"]
    assert m2 == pytest.approx(0.45, abs=0.03)
    assert params["orbit.B.period"]["initval"] == 1190.84


def test_companion_mass_inverts_the_mass_function():
    # Jupiter about the Sun: K = 12.5 m/s at 11.86 yr
    m = pp.companion_mass(0.0125, 4332.6, 0.048, 1.0)
    assert m == pytest.approx(9.55e-4, rel=0.02)
    # and an equal-mass pair: K = 2 pi a sin i / (2 P) ...
    m2 = pp.companion_mass(14.255, 5.5475, 0.0, 1.0)
    fm = pp.MASS_FUNCTION_MSUN * 5.5475 * 14.255**3
    assert m2**3 / (1 + m2) ** 2 == pytest.approx(fm, rel=1e-9)


def test_a_double_lined_source_gets_both_components(offline, tmp_path):
    """
    Given a DR4 SB2 orbit at no TOI's period and the double-lined epoch
      RVs,
    When prepplanet runs,
    Then getdata writes GaiaRVS_1 and GaiaRVS_2, the companion is star B
      with m2 = m1 K1/K2, GaiaRVS_1 is in the fit, and GaiaRVS_2 is written
      on star B but commented out (one RV star per fit for now, #499),
      with the blended single-lined GaiaRVS off.
    """
    calls, toi = offline
    nss = dict(
        NSS_585,
        period=5.514606978900061,
        solution_type="SB2",
        semi_amplitude_primary=74.35820710310531,
        semi_amplitude_secondary=88.15515759719321,
    )
    toi.write_text(TOI_CSV.replace("5.547255", "3.1"))
    rep = _run(
        tmp_path,
        toi,
        FakeArchive(nss=[nss], double=RVS2.read_bytes(), dr4=SB2),
    )
    d = tmp_path / "toi585"
    assert any("GaiaRVS_1.rv" in m and "GaiaRVS_2.rv" in m for m in rep.got)
    assert (d / f"Gaia{SB2}.DR4.GaiaRVS_2.rv").exists()
    fit_text = (d / "toi585.yaml").read_text()
    fit = yaml.safe_load(fit_text)
    assert fit["star"][1] == {"name": "B", "mist": False}
    params = yaml.safe_load((d / "toi585.params.yaml").read_text())
    assert 10 ** params["star.B.logmass"]["initval"] == pytest.approx(
        74.358 / 88.155, rel=1e-3
    )
    assert fit["rvinstrument"] == [
        {
            "name": "GaiaRVS_1",
            "file": f"Gaia{SB2}.DR4.GaiaRVS_1.rv",
            "time_scale": "tcb",
        }
    ]
    assert "jdeast/EXOZIPPy#499" in fit_text
    assert '  #   star_ndx: "B"' in fit_text
    assert params["rvinstrument.GaiaRVS_1.gamma"]["initval"] == -4723.0


def test_all_source_rvs_flags_sb2_when_gaia_source_is_null(offline, tmp_path):
    """
    Given a gaia_source row whose double-lined flags are NULL and an
      all_source_rvs row flagging SB2,
    When prepplanet runs (both with double-lined RVs returned and when
      double-lined retrieval returns nothing),
    Then double_lined_evidence reports all_source_rvs, double-lined epoch
      RVs are requested, and the single-lined blended warning appears in
      the summary even if the fetch fails.
    """
    calls, toi = offline
    null_src = dict(
        source_id=SB2,
        rv_assumed_sb2=None,
        fraction_double_lined=None,
    )
    asr = {
        "source_id": SB2,
        "rv_nb_transits": 0,
        "rv_assumed_sb2": True,
        "fraction_double_lined": 0.5090909,
    }
    assert pp.double_lined_evidence(null_src, asr) == [
        "gaiadr4.all_source_rvs (rv_assumed_sb2 = True, "
        "fraction_double_lined = 0.509091)"
    ]
    assert pp.double_lined_evidence(null_src, None) == []

    # 1. Double-lined fetch succeeds.
    archive = FakeArchive(
        nss=[],
        source=null_src,
        all_source_rvs=asr,
        double=RVS2.read_bytes(),
        dr4=SB2,
    )
    rep = _run(tmp_path, toi, archive)
    assert "EPOCH_PARAMETERS_RVS_DOUBLE" in archive.datalinks
    assert any(
        "gaiadr4.all_source_rvs" in m and "blends both" in m for m in rep.got
    )
    assert any("GaiaRVS_1.rv" in m and "GaiaRVS_2.rv" in m for m in rep.got)

    # 2. Double-lined fetch fails (returns None) with valid single-lined RVs:
    #    blended warning still appears in summary, params, and starter fit.
    d2 = tmp_path / "fail"
    d2.mkdir()
    null_src_585 = dict(
        source_id=TOI585,
        rv_assumed_sb2=None,
        fraction_double_lined=None,
    )
    asr_585 = dict(asr, source_id=TOI585)
    archive_fail = FakeArchive(
        nss=[],
        source=null_src_585,
        all_source_rvs=asr_585,
        double=None,
        dr4=TOI585,
    )
    rep_fail = pp.prepplanet(
        "TOI-585",
        path=d2,
        toi_table=toi,
        archive=archive_fail,
        lightcurves=False,
    )
    assert "EPOCH_PARAMETERS_RVS_DOUBLE" in archive_fail.datalinks
    assert any(
        "gaiadr4.all_source_rvs" in m and "blends both" in m
        for m in rep_fail.missed
    )
    assert "blends both components" in (d2 / "fail.params.yaml").read_text()
    assert "blends both components" in (d2 / "fail.yaml").read_text()


def test_gaia_g_epochs_outside_every_transit_stay_out(offline, tmp_path):
    """With an ephemeris whose windows miss every G epoch, the G file is
    listed commented out with the count."""
    calls, toi = offline
    toi.write_text(
        TOI_CSV.replace("5.547255", "400.0").replace("4.835", "0.5")
    )
    rep = _run(tmp_path, toi, FakeArchive())
    text = (tmp_path / "toi585" / "toi585.yaml").read_text()
    fit = yaml.safe_load(text)
    assert all(t["name"] != "GaiaDR4_G" for t in fit["transit"])
    assert "0 of 101 epochs in a predicted transit window" in text
    assert '# - name: "GaiaDR4_G"' in text
    assert "GaiaG" not in str(fit.get("band"))
    assert any("0 of 101" in m for m in rep.missed)


def test_the_transit_window_grows_with_the_propagated_ephemeris():
    """
    Given one TOI (P = 10 d, tc = 2459000, duration 2.4 h, sigma_P = 1e-3
      d, sigma_tc = 1e-3 d) and epochs 0.06 d from a transit 100 cycles
      back,
    When the epochs in a window are counted,
    Then the window is 0.05 d + 3 x sqrt(1e-6 + (100 x 1e-3)^2) ~ 0.35 d,
      so they count; without the errors the 0.05-d margin gives 0.1 d, and
      an epoch 0.2 d off does not.
    """
    # TCB times: the TDB conversion moves them by ~20 s.
    tdb_minus_tcb = -19.9 / 86400
    t = np.array([2458000.06, 2458000.2]) - tdb_minus_tcb
    row = {
        "toi": "1.01",
        "period": 10.0,
        "epoch": 2459000.0,
        "duration_hr": 2.4,
        "period_err": 1e-3,
        "epoch_err": 1e-3,
    }
    n, notes = pp.gaia_transit_epochs(t, [row])
    assert n == 2 and "3-sigma ephemeris" in notes[0]
    row.update(period_err=float("nan"), epoch_err=float("nan"))
    n, notes = pp.gaia_transit_epochs(t, [row])
    assert n == 1 and "0.05 d margin" in notes[0]


def test_a_kept_fit_without_the_instance_comments_the_start_out(
    offline, tmp_path
):
    """A start naming an instance the user's (kept) fit config does not
    declare is written commented out: the config would raise on it."""
    calls, toi = offline
    d = tmp_path / "toi585"
    d.mkdir()
    (d / "toi585.yaml").write_text(
        'star:\n  - name: "Host"\nplanet:\n  - name: "b"\n'
    )
    _run(tmp_path, toi, FakeArchive())
    text = (d / "toi585.params.yaml").read_text()
    params = yaml.safe_load(text)
    assert "rvinstrument.GaiaRVS.gamma" not in params
    assert "the fit config declares no rvinstrument.GaiaRVS" in text
    assert "orbit.b.period" not in params  # no orbit block either
    assert "planet.b.p" in params


def test_the_roman_position_prefers_dr4_then_dr3_then_the_tic():
    """Given DR4, DR3 and TIC positions, when the Roman lookup position is
    chosen, then DR4 (at its ref_epoch, with its proper motion) wins, DR3
    is asked only without DR4, and the TIC position (J2000, no proper
    motion) is the last resort."""
    dr4 = {
        "ra": 10.0,
        "dec": -5.0,
        "pmra": 1.0,
        "pmdec": 2.0,
        "ref_epoch": 2017.5,
    }
    dr3 = {"ra": 10.1, "dec": -5.1, "pmra": 3.0, "pmdec": 4.0}
    asked = []

    def dr3_fn():
        asked.append(1)
        return dr3

    assert pp.roman_position(dr4, dr3_fn, {"ra": 1, "dec": 2}) == (
        10.0,
        -5.0,
        (1.0, 2.0),
        2017.5,
    )
    assert asked == []
    assert pp.roman_position(None, dr3_fn, None) == (
        10.1,
        -5.1,
        (3.0, 4.0),
        2016.0,
    )
    assert pp.roman_position(None, lambda: None, {"ra": 1.0, "dec": 2.0}) == (
        1.0,
        2.0,
        None,
        2000.0,
    )
    assert pp.roman_position(None, lambda: None, None) is None


def test_prepplanet_always_checks_the_roman_footprint(offline, tmp_path):
    calls, toi = offline
    pp.prepplanet(
        "TOI-585",
        path=tmp_path / "t",
        toi_table=toi,
        archive=FakeArchive(),
        lightcurves=False,
    )
    assert len(calls["roman"]) == 1
