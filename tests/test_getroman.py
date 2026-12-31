"""exozippy-getroman: Roman WFI catalog photometry -> SED rows.

Offline: the catalogs are synthetic parquet files with the columns and
metadata of the MAST romancal 1.2.0 Level-4 skycell catalogs, and the
archive search / download are replaced.
"""

import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from exozippy.utilities import gbtds_catalog as gb
from exozippy.utilities import getroman as gr

RA, DEC = 267.88258, -29.56547
ARCSEC = 1 / 3600.0
EE08 = 0.89


def ab_to_flux(m):
    return gr.AB_ZEROPOINT_NJY * 10 ** (-0.4 * np.asarray(m, dtype=float))


def write_catalog(
    path,
    filt="F146",
    time_mean="2026-09-29T12:00:00.000",
    n_field=400,
    target_mag=17.85,
    target_offset=(0.14, -0.05),
    zp=0.0,
    scatter=0.0,
    fwhm=0.165,
    seed=0,
    extra=None,
    psf_loss=0.0,
):
    """A catalog of ``n_field`` bright field stars on a fixed grid (the same
    stars in every catalog built with the same ``n_field``) plus the target
    ``target_offset`` arcsec (E, N) from (RA, DEC), all shifted by ``zp``
    mag and scattered by ``scatter`` mag.  ``extra``: more rows as
    (dE, dN, mag) arcsec offsets from the target position."""
    rng = np.random.default_rng(seed)
    side = int(math.ceil(math.sqrt(n_field)))
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    dE = (gx.ravel()[:n_field] - side / 2) * 2.0 + 5.0  # arcsec, avoid target
    dN = (gy.ravel()[:n_field] - side / 2) * 2.0 + 5.0
    base = 16.0 + (np.arange(n_field) % 30) * 0.1
    rows = [(e, n, m) for e, n, m in zip(dE, dN, base)]
    rows.append((target_offset[0], target_offset[1], target_mag))
    rows += list(extra or [])
    e = np.array([r[0] for r in rows])
    n = np.array([r[1] for r in rows])
    # Only the FIELD stars scatter: the target is the same star at the
    # same magnitude in every coadd, so a combined value can be checked.
    noise = (
        rng.normal(0, scatter, len(rows))
        if scatter > 0
        else np.zeros(len(rows))
    )
    noise[n_field] = 0.0
    mag = np.array([r[2] for r in rows]) + zp + noise
    flux = ab_to_flux(mag)  # the TRUE total flux
    k = len(rows)
    # Nearest-neighbor distances as the pipeline computes them.
    pos = np.column_stack([e, n])
    dd = np.hypot(*(pos[:, None, :] - pos[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(dd, np.inf)
    cols = {
        "ra": RA + e * ARCSEC / math.cos(math.radians(DEC)),
        "dec": DEC + n * ARCSEC,
        # The PSF fit loses ``psf_loss`` mag (the commissioning catalogs'
        # fault the aperture correction removes); the 0.8" aperture holds
        # EE08 of the true flux.
        "psf_flux": (flux * 10 ** (-0.4 * psf_loss)).astype("float32"),
        "psf_flux_err": (flux / 500).astype("float32"),
        "aper08_flux": (flux * EE08).astype("float32"),
        "nn_distance": dd.min(axis=1).astype("float32"),
        "psf_flags": np.zeros(k, "int32"),
        "warning_flags": np.zeros(k, "int32"),
        "image_flags": np.zeros(k, "int32"),
        "is_extended": np.zeros(k, bool),
        "psf_gof": np.ones(k, "float32"),
        "fwhm": np.full(k, fwhm, "float32"),
    }
    meta = {
        "roman.meta.instrument.optical_element": filt,
        "roman.meta.coadd_info.time_mean": time_mean,
        "source_catalog.ee_fractions": f"[0.518 0.693 0.826 {EE08} 0.943]",
        "source_catalog.aperture_radii.circle_arcsec": "[0.1 0.2 0.4 0.8 1.6]",
        "roman.meta.calibration_software_version": "1.2.0",
    }
    pq.write_table(pa.table(cols).replace_schema_metadata(meta), str(path))
    return path


def load(path, name):
    cols, info = gr.read_catalog(path)
    return (name, cols, info)


# ----------------------------------------------------------------------
# Pieces
# ----------------------------------------------------------------------
def test_ab_zero_point_is_3631_jy():
    """Given the catalogs' nJy, when converted, then 3631 Jy is magnitude 0
    and 1 nJy is 31.40 (the value STScI quotes)."""
    assert gr.flux_to_ab(3631e9) == pytest.approx(0.0, abs=1e-12)
    assert gr.flux_to_ab(1.0) == pytest.approx(31.40, abs=0.001)


def test_the_match_is_the_star_inside_the_radius(tmp_path):
    """Given the target 0.15" from the alert position (KMT-2019-BLG-0253's
    offset), when measured, then it is matched with its magnitude, and a
    neighbor 0.3" away makes it crowded."""
    path = write_catalog(
        tmp_path / "a_cat.parquet", extra=[(0.44, -0.05, 19.0)]
    )
    cols, info = gr.read_catalog(path)
    m = gr.measure(cols, info, "a", RA, DEC)
    assert m.sep == pytest.approx(math.hypot(0.14, 0.05), abs=1e-3)
    assert gr.flux_to_ab(m.flux) == pytest.approx(17.85, abs=1e-4)
    assert not m.clean
    assert any("neighbor" in p for p in m.problems)


def test_two_sources_inside_the_match_radius_are_ambiguous(tmp_path):
    path = write_catalog(
        tmp_path / "a_cat.parquet", extra=[(-0.05, 0.05, 18.5)]
    )
    cols, info = gr.read_catalog(path)
    m = gr.measure(cols, info, "a", RA, DEC)
    assert any(p.startswith("ambiguous: 2 sources") for p in m.problems)


def test_the_proper_motion_moves_the_position_to_the_coadd_epoch(tmp_path):
    """Given a star that was at the target position at 2016.0 and moves
    200 mas/yr east, when looked up at 2026.75 without and with its proper
    motion, then only the propagated position finds it."""
    dt = (
        2000.0
        + (
            __import__("astropy.time", fromlist=["Time"])
            .Time("2026-09-29T12:00:00")
            .mjd
            - 51544.5
        )
        / 365.25
        - 2016.0
    )
    path = write_catalog(
        tmp_path / "a_cat.parquet", target_offset=(0.2 * dt, 0.0)
    )
    cols, info = gr.read_catalog(path)
    assert not gr.measure(cols, info, "a", RA, DEC).matched
    m = gr.measure(
        cols, info, "a", RA, DEC, pm=(200.0, 0.0), coord_epoch=2016.0
    )
    assert m.matched and m.sep < 0.01


def test_an_out_of_focus_coadd_is_rejected_and_a_good_one_kept(tmp_path):
    """Given the filter's sharpest coadd, a good one 0.03 mag off with 0.04
    mag scatter, and an out-of-focus one 1.3 mag faint with 0.35 mag
    scatter (the 2026-09-15 visit), when checked, then only the last is
    rejected and the good one's offset is measured."""
    cats = [
        load(write_catalog(tmp_path / "ref_cat.parquet", fwhm=0.164), "ref"),
        load(
            write_catalog(
                tmp_path / "ok_cat.parquet",
                zp=0.03,
                scatter=0.04,
                fwhm=0.165,
                seed=1,
            ),
            "ok",
        ),
        load(
            write_catalog(
                tmp_path / "bad_cat.parquet",
                zp=1.3,
                scatter=0.35,
                fwhm=0.21,
                seed=2,
            ),
            "bad",
        ),
    ]
    q = gr.check_catalogs(cats)
    assert q["ref"][0] == ""
    assert q["ok"][0] == ""
    assert q["ok"][1] == pytest.approx(0.03, abs=0.01)
    assert q["bad"][0].startswith("image quality")


def test_visits_are_put_on_the_reference_zero_point(tmp_path):
    """Given two coadds whose whole photometry differs by 0.06 mag, when
    combined, then the target comes out at the REFERENCE coadd's
    magnitude, the 0.06 enters as zp_sys = 0.03 (rms about the mean), and
    err = sqrt(stat^2 + zp_sys^2 + floor^2)."""
    cats = [
        load(write_catalog(tmp_path / "ref_cat.parquet", fwhm=0.164), "ref"),
        load(
            write_catalog(tmp_path / "b_cat.parquet", zp=0.06, fwhm=0.17),
            "b",
        ),
    ]
    q = gr.check_catalogs(cats)
    ms = [gr.measure(c, i, n, RA, DEC) for n, c, i in cats]
    row = gr.combine(ms, quality=q, floor=0.05)["F146"]
    assert row.live
    assert row.mag == pytest.approx(17.85, abs=1e-3)
    assert row.zp_sys == pytest.approx(0.03, abs=1e-3)
    assert row.err == pytest.approx(
        math.sqrt(row.stat**2 + row.zp_sys**2 + 0.05**2), rel=1e-12
    )
    assert row.n_used == 2


# ----------------------------------------------------------------------
# SED file
# ----------------------------------------------------------------------
def _row(live=True, filt="F146", mag=17.84):
    return gr.Row(
        filter=filt,
        mag=mag,
        err=0.055,
        stat=0.02,
        n_used=10,
        n_matched=10,
        n_catalogs=15,
        chi2_red=1.2,
        zp_sys=0.01,
        n_extended=0,
        mjd_min=61312.5,
        mjd_max=61312.6,
        live=live,
        reasons=[] if live else ['1 catalog neighbor(s) within 0.4"'],
    )


SED = """# a hand-made SED file
model: NextGen
filters:
  - name: "Generic/Cousins.I"
    mag: 19.9
    err: 0.05
    magsys: Vega
    photType:
      pos: [Lens]
"""


def test_the_block_joins_the_filters_list_and_is_replaced_not_duplicated(
    tmp_path,
):
    sed = tmp_path / "e.sed.yaml"
    sed.write_text(SED)
    rows = {"F146": _row(), "F213": _row(live=False, filt="F213")}
    gr.write_sed(sed, rows, phot_type=["Source", "Lens"])
    gr.write_sed(sed, rows, phot_type=["Source", "Lens"])
    text = sed.read_text()
    assert text.count(gr.BLOCK_BEGIN) == 1
    assert text.startswith("# a hand-made SED file")
    got = yaml.safe_load(text)["filters"]
    assert [g["name"] for g in got] == ["Generic/Cousins.I", "Roman/WFI.F146"]
    assert got[1]["magsys"] == "AB"
    assert got[1]["photType"] == {"pos": ["Source", "Lens"]}
    assert '# NOT USED (1 catalog neighbor(s) within 0.4")' in text
    assert '# - name: "Roman/WFI.F213"' in text


def test_a_sed_file_whose_filters_are_not_last_is_left_untouched(tmp_path):
    sed = tmp_path / "e.sed.yaml"
    sed.write_text(SED.replace("model: NextGen\n", "") + "model: NextGen\n")
    before = sed.read_text()
    with pytest.raises(ValueError, match="'filters:' list"):
        gr.write_sed(sed, {"F146": _row()})
    assert sed.read_text() == before


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------
@pytest.fixture(autouse=True)
def outside_the_gbtds_catalog(monkeypatch):
    """Every test here is offline and about the MAST path: the GBTDS
    catalog (test_gbtds_catalog.py) never covers the position."""
    monkeypatch.setattr(
        gb.Release,
        "latest",
        classmethod(lambda cls: gb.Release(1, "0.0", "10.0/x", {})),
    )
    monkeypatch.setattr(
        gb, "coverage", lambda ra, dec, rel, cache: {f: 0 for f in gb.FILTERS}
    )


@pytest.fixture
def archive(monkeypatch, tmp_path):
    files = {
        "r_v02_f146": write_catalog(tmp_path / "c1.parquet", fwhm=0.164),
        "r_v02b_f146": write_catalog(
            tmp_path / "c2.parquet", zp=0.02, scatter=0.03, fwhm=0.165, seed=3
        ),
        "r_v01_f146": write_catalog(
            tmp_path / "c3.parquet", zp=1.5, scatter=0.4, fwhm=0.2, seed=4
        ),
        "r_v03_f213": write_catalog(
            tmp_path / "c4.parquet",
            filt="F213",
            target_mag=17.80,
            time_mean="2026-10-12T00:00:00.000",
        ),
    }
    rows = [
        {
            "fileSetName": k,
            "optical_element": k[-4:].upper(),
            "dataset_category": "skycell",
            "productLevel": "3, 4",
            "program": 1054,
            "exposure_start_time": "2026-09-29",
        }
        for k in files
    ] + [
        {
            "fileSetName": "r_det",
            "optical_element": "F146",
            "dataset_category": "detector",
            "productLevel": "2",
            "program": 1054,
            "exposure_start_time": "2026-09-29",
        }
    ]
    monkeypatch.setattr(gr, "search", lambda ra, dec, **kw: rows)
    monkeypatch.setattr(gr, "fetch_catalog", lambda fs, cache: files[fs])
    return files


def test_getroman_writes_live_rows_and_drops_the_bad_visit(archive, tmp_path):
    sed = tmp_path / "e.sed.yaml"
    sed.write_text(SED)
    out = gr.getroman(RA, DEC, sed=sed, phot_type=["Source", "Lens"])
    assert out["coverage"] == {"F146": 4, "F213": 1}
    assert out["gbtds"] is None and out["rows"] is out["mast_rows"]
    assert out["rows"]["F146"].n_used == 2
    assert out["rows"]["F146"].mag == pytest.approx(17.85, abs=0.005)
    assert [m.fileset for m in out["matches"] if m.rejected] == ["r_v01_f146"]
    got = yaml.safe_load(sed.read_text())["filters"]
    assert [g["name"] for g in got[1:]] == ["Roman/WFI.F146", "Roman/WFI.F213"]
    assert got[2]["mag"] == pytest.approx(17.80, abs=1e-3)
    # The pipeline version is in the block: the commissioning pipeline
    # will change, and a row must say which one made it.
    assert "# Catalogs made by romancal 1.2.0;" in sed.read_text()


def test_outside_the_footprint_nothing_is_fetched_or_written(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(gr, "search", lambda ra, dec, **kw: [])
    monkeypatch.setattr(
        gr,
        "fetch_catalog",
        lambda *a: pytest.fail("fetched outside the footprint"),
    )
    sed = tmp_path / "e.sed.yaml"
    sed.write_text(SED)
    out = gr.getroman(RA, DEC, sed=sed)
    assert out["rows"] == {} and out["sed"] is None
    assert sed.read_text() == SED


def test_an_archive_failure_is_reported_not_raised(monkeypatch):
    def boom(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr(gr, "search", boom)
    missed = []

    class R:
        def ok(self, m):
            pass

        def miss(self, m):
            missed.append(m)

    gr.getroman(RA, DEC, report=R())
    assert missed and "MAST Roman archive search" in missed[0]


def test_the_cli_parses(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        gr, "getroman", lambda ra, dec, **kw: seen.update(kw, ra=ra, dec=dec)
    )
    gr.main(
        [
            "--ra",
            "1.5",
            "--dec",
            "-2",
            "--phot-type",
            "Source, Lens",
            "--pmra",
            "3",
            "--pmdec",
            "-4",
            "--coord-epoch",
            "2016",
        ]
    )
    assert seen["ra"] == 1.5 and seen["phot_type"] == ["Source", "Lens"]
    assert seen["pm"] == (3.0, -4.0) and seen["coord_epoch"] == 2016.0


def test_the_psf_flux_is_tied_to_the_aperture_scale(tmp_path):
    """Given a catalog whose PSF fit loses 0.3 mag (the commissioning
    catalogs lose 0.13-0.43), when aperture-corrected on its isolated
    stars, then apcor = 0.3 and the target comes out at its true
    magnitude."""
    path = write_catalog(tmp_path / "a_cat.parquet", psf_loss=0.3)
    cols, info = gr.read_catalog(path)
    apcor, sd, n = gr.aperture_correction(cols, info)
    assert apcor == pytest.approx(0.3, abs=1e-4) and n >= gr.QA_MIN_STARS
    m = gr.measure(
        gr.apply_aperture_correction(cols, apcor), info, "a", RA, DEC
    )
    assert gr.flux_to_ab(m.flux) == pytest.approx(17.85, abs=1e-4)


def test_a_catalog_with_no_isolated_stars_is_rejected_not_used_raw(
    monkeypatch, tmp_path
):
    """Given a catalog with too few isolated bright stars to set an
    aperture correction (here only the target), when getroman runs, then
    it is rejected rather than read with its biased PSF flux."""
    path = write_catalog(tmp_path / "a_cat.parquet", n_field=0, psf_loss=0.3)
    monkeypatch.setattr(
        gr,
        "search",
        lambda ra, dec, **kw: [
            {
                "fileSetName": "r_x_f146",
                "optical_element": "F146",
                "dataset_category": "skycell",
                "productLevel": "3, 4",
            }
        ],
    )
    monkeypatch.setattr(gr, "fetch_catalog", lambda fs, cache: path)
    out = gr.getroman(RA, DEC)
    assert out["rows"] == {}
    assert out["matches"][0].rejected.startswith("no aperture correction")


def test_separations_cross_ra_zero():
    """
    Given a star at RA 359.99999 deg and a catalog source at 0.00001 deg,
    When their separation is computed,
    Then it is 0.072 arcsec, not a full turn.
    """
    sep = gr._sep_arcsec(359.99999, 0.0, np.array([1e-5]), 0.0)
    assert sep[0] == pytest.approx(0.072, rel=1e-4)
