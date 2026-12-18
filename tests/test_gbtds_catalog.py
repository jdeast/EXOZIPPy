"""The GBTDS Commissioning Catalog reader and getroman's use of it.

Offline: a small synthetic MATCHED_CAT.parquet with the release's layout
(sorted bright to faint in F146, then the stars F146 did not measure grouped
by their position filter; small row groups so the magnitude index is
exercised) and synthetic footprint files.
"""

import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from exozippy.utilities import gbtds_catalog as gb
from exozippy.utilities import getroman as gr

RA, DEC = 267.88262, -29.56548
ARCSEC = 1 / 3600.0
TARGET = {
    "F062": 20.60,
    "F087": 18.84,
    "F106": 18.08,
    "F129": 17.74,
    "F146": 17.73,
    "F158": 17.48,
    "F184": 17.52,
    "F213": 17.70,
}


def write_matched(path, n=6000, target=True, target_f146=True):
    """Field stars on a grid around (RA, DEC), F146 16-23, plus (optionally)
    the target 0.01" from the position; ~1/4 of the field stars lack F146."""
    rng = np.random.default_rng(1)
    side = int(math.ceil(math.sqrt(n)))
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    dE = (gx.ravel()[:n] - side / 2) * 0.5 + 0.25  # arcsec, never on target
    dN = (gy.ravel()[:n] - side / 2) * 0.5 + 0.25
    c = math.cos(math.radians(DEC))
    rows = []
    for k in range(n):
        m146 = rng.uniform(16, 23)
        mags = {f: m146 + rng.normal(0, 0.3) for f in gb.FILTERS}
        if k % 4 == 0:
            mags["F146"] = math.nan
        rows.append((RA + dE[k] * ARCSEC / c, DEC + dN[k] * ARCSEC, mags))
    if target:
        mags = dict(TARGET)
        if not target_f146:
            mags["F146"] = math.nan
        rows.append((RA + 0.01 * ARCSEC / c, DEC, mags))

    def key(r):
        m = r[2]
        if math.isfinite(m["F146"]):
            return (0, 0, m["F146"])
        pf = next(f for f in gb.MATCH_ORDER if math.isfinite(m[f]))
        return (1, gb.MATCH_ORDER.index(pf), m[pf])

    rows.sort(key=key)
    cols = {
        "id": [f"RGES{i:08d}" for i in range(len(rows))],
        "ra": [r[0] for r in rows],
        "dec": [r[1] for r in rows],
        "field": ["2"] * len(rows),
        "WFI_det": [3] * len(rows),
        "nfilt": [8] * len(rows),
        "pos_filt": [
            next(f for f in gb.MATCH_ORDER if math.isfinite(r[2][f]))
            for r in rows
        ],
    }
    for f in gb.FILTERS:
        cols[f"{f}_mag"] = [r[2][f] for r in rows]
        cols[f"{f}_q"] = [0.1] * len(rows)
        cols[f"{f}_cov"] = [1] * len(rows)
        cols[f"{f}_sat"] = [0] * len(rows)
    t = pa.table(cols)
    pq.write_table(t, path, row_group_size=250)
    return path


def footprints(dirpath, covered=True):
    """One square exposure per filter, 200" on a side, centered on the
    position (covered) or 1 deg away."""
    d = dirpath / "gbtds_v0.1"
    d.mkdir(parents=True, exist_ok=True)
    off = 0.0 if covered else 1.0
    t = np.linspace(0, 1, 32, endpoint=False)
    c = math.cos(math.radians(DEC))
    sq_e = np.concatenate([t, np.ones(32), 1 - t, np.zeros(32)]) - 0.5
    sq_n = np.concatenate([np.zeros(32), t, np.ones(32), 1 - t]) - 0.5
    for f in gb.FILTERS:
        np.savez(
            d / f"CAT.{f}.footprints.npz",
            ra=(RA + off + sq_e * 200 * ARCSEC / c)[None, :],
            dec=(DEC + sq_n * 200 * ARCSEC)[None, :],
            field=np.array(["2"]),
            det=np.array([3], dtype=np.int8),
            inset=np.float64(5),
        )


REL = gb.Release(24993197, "0.1", "10.5281/zenodo.24993197", {})


def test_coverage_counts_the_exposures_containing_the_position(tmp_path):
    footprints(tmp_path, covered=True)
    assert gb.coverage(RA, DEC, REL, tmp_path) == {f: 1 for f in gb.FILTERS}
    footprints(tmp_path / "far", covered=False)
    assert gb.coverage(RA, DEC, REL, tmp_path / "far") == {
        f: 0 for f in gb.FILTERS
    }


def test_the_lookup_reads_only_the_row_groups_near_the_prediction(tmp_path):
    cat = write_matched(tmp_path / "m.parquet")
    n_groups = pq.ParquetFile(cat).metadata.num_row_groups
    star = gb.lookup(RA, DEC, {"F146": 17.70}, cat)
    assert star is not None and star.sep == pytest.approx(0.01, abs=1e-3)
    assert star.mag == pytest.approx(TARGET)
    assert len(star.row_groups) <= 3 < n_groups


def test_a_poor_prediction_widens_the_window_until_it_finds_the_star(tmp_path):
    cat = write_matched(tmp_path / "m.parquet")
    star = gb.lookup(RA, DEC, {"F146": 18.6}, cat)  # 0.87 mag off
    assert star is not None and star.mag["F146"] == pytest.approx(17.73)


def test_a_star_without_f146_is_found_in_its_position_filter(tmp_path):
    cat = write_matched(tmp_path / "m.parquet", target_f146=False)
    assert gb.lookup(RA, DEC, {"F146": 17.7}, cat) is None
    star = gb.lookup(RA, DEC, {"F146": 17.7, "F213": 17.6}, cat)
    assert star is not None and "F146" not in star.mag
    assert star.mag["F213"] == pytest.approx(17.70)


def test_no_star_at_the_position_returns_none(tmp_path):
    cat = write_matched(tmp_path / "m.parquet", target=False)
    assert gb.lookup(RA, DEC, {"F146": 17.7}, cat) is None


@pytest.fixture
def gbtds(monkeypatch, tmp_path):
    """getroman with the MAST archive down and the synthetic GBTDS
    catalog: the user's --mag-guess carries the lookup."""

    def down(*a, **k):
        raise OSError("MAST down")

    monkeypatch.setattr(gr, "search", down)
    monkeypatch.setattr(gb.Release, "latest", classmethod(lambda cls: REL))
    footprints(tmp_path / "roman")
    return write_matched(tmp_path / "m.parquet")


SED = """model: NextGen
filters:
  - name: "Gaia/Gaia3.G"
    mag: 18.0
    err: 0.02
"""


def test_getroman_writes_the_gbtds_rows(gbtds, tmp_path):
    sed = tmp_path / "e.sed.yaml"
    sed.write_text(SED)
    out = gr.getroman(
        RA,
        DEC,
        sed=sed,
        phot_type=["Source", "Lens"],
        mag_guess={"F146": 17.7},
        gbtds_file=gbtds,
    )
    assert out["gbtds"] is not None
    got = yaml.safe_load(sed.read_text())["filters"]
    assert [g["name"] for g in got[1:]] == [
        f"Roman/WFI.{f}" for f in gb.FILTERS
    ]
    assert {g["name"][-4:]: g["mag"] for g in got[1:]} == pytest.approx(TARGET)
    errs = {g["name"][-4:]: g["err"] for g in got[1:]}
    assert errs == {f: gb.DEFAULT_ERRS[f] for f in gb.FILTERS}
    assert errs["F146"] == 0.06 and errs["F158"] == gb.DEFAULT_ERR
    assert all(g["photType"]["pos"] == ["Source", "Lens"] for g in got[1:])
    text = sed.read_text()
    assert "doi:10.5281/zenodo.24993197 v0.1" in text
    # rerun: the block is replaced, not duplicated
    # (with --gbtds-err, which sets every row's error)
    gr.getroman(
        RA,
        DEC,
        sed=sed,
        mag_guess={"F146": 17.7},
        gbtds_file=gbtds,
        gbtds_err=0.08,
    )
    got = yaml.safe_load(sed.read_text())["filters"]
    assert len(got) == 9
    assert all(g["err"] == 0.08 for g in got[1:])
    assert "err = 0.08 in every filter" in sed.read_text()


def test_without_a_prediction_the_gbtds_lookup_is_a_reported_miss(
    gbtds, tmp_path
):
    """MAST covered the position but matched nothing (a detection
    failure): with no --mag-guess there is nothing to search near."""
    missed = []

    class R:
        def ok(self, m):
            pass

        def miss(self, m):
            missed.append(m)

    out = {"matches": [], "rows": {}, "gbtds": None, "sed": None}
    assert not gr._write_gbtds(
        out,
        RA,
        DEC,
        None,
        None,
        tmp_path / "roman",
        None,
        None,
        gr.GBTDS_ANCHOR_RADIUS,
        gbtds,
        R(),
    )
    assert out["gbtds"] is None
    assert any("--mag-guess" in m for m in missed)


def test_no_mast_coverage_never_reads_the_gbtds_catalog(monkeypatch):
    monkeypatch.setattr(gr, "search", lambda ra, dec, **kw: [])
    monkeypatch.setattr(
        gb.Release,
        "latest",
        classmethod(lambda cls: pytest.fail("read the GBTDS record")),
    )
    out = gr.getroman(RA, DEC, mag_guess={"F146": 17.7})
    assert out["gbtds"] is None and out["rows"] == {}


def test_the_mag_guess_flag_parses_and_is_case_sensitive():
    assert gr._parse_mag_guess("F146=17.7, F158=17.5") == {
        "F146": 17.7,
        "F158": 17.5,
    }
    with pytest.raises(SystemExit):
        gr._parse_mag_guess("f146=17.7")


def test_the_prediction_undoes_the_aperture_correction():
    m = gr.Match("fs", "F146", 61000.0, sep=0.01)
    m.flux = gr.AB_ZEROPOINT_NJY * 10 ** (-0.4 * 17.6)  # corrected
    m.apcor = 0.25
    got = gr.gbtds_predictions([m])
    assert got["F146"] == pytest.approx(17.85 - gr.GBTDS_PREDICT_OFFSET)
    assert gr.gbtds_predictions([m], {"F213": 17.0}) == {"F213": 17.0}


def test_the_lookup_searches_at_the_mast_matched_star(gbtds, tmp_path):
    """An alert coordinate 0.15" off the star: the MAST catalogs match it
    (0.25" radius), and the GBTDS lookup then searches at the matched
    star's position with its tight radius."""
    c = math.cos(math.radians(DEC))
    star_ra = RA + 0.01 * ARCSEC / c
    req_ra, req_dec = star_ra + 0.15 * ARCSEC / c, DEC
    m = gr.Match("fs", "F146", 61000.0, sep=0.15)
    m.star_ra, m.star_dec = star_ra, DEC
    m.flux = gr.AB_ZEROPOINT_NJY * 10 ** (-0.4 * 17.88)
    assert gr.gbtds_anchor([m]) == pytest.approx((star_ra, DEC))
    sed = tmp_path / "e.sed.yaml"
    sed.write_text(SED)
    out = {"matches": [m], "rows": {}, "gbtds": None, "sed": None}

    class R:
        def ok(self, msg):
            pass

        def miss(self, msg):
            pytest.fail(msg)

    assert gr._write_gbtds(
        out,
        req_ra,
        req_dec,
        sed,
        None,
        tmp_path / "roman",
        None,
        None,
        gr.GBTDS_ANCHOR_RADIUS,
        gbtds,
        R(),
        match_radius=0.25,
    )
    assert out["gbtds"].mag["F146"] == pytest.approx(17.73)
    assert '0.150" from the requested position' in sed.read_text()
