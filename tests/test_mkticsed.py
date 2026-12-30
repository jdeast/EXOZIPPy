"""Tests for the mkticsed catalog-to-SED utility.

Every catalog query is monkeypatched with a synthetic astropy Table, so no
test here touches Vizier, MAST or IRSA. Assertions are on the rows actually
written into the .sed file, not on module internals.
"""

import numpy as np
import pytest
import yaml
from astropy.table import Table

from exozippy.components.sed.bc_grid import (
    DEFAULT_MODEL_ROOT,
    _load_alias_table,
    find_bc_table,
    read_bc_table,
    resolve_filter_name,
)
from exozippy.utilities import mkticsed as mk

# --- synthetic catalogs -------------------------------------------------------

TARGET_RA = 100.0
TARGET_DEC = 20.0
# A contaminant 30" away -- inside the default 120" cone, but not the target.
OTHER_RA = TARGET_RA + 30.0 / 3600.0 / np.cos(np.radians(TARGET_DEC))
OTHER_DEC = TARGET_DEC


def _tic_table():
    """One-row TICv8.2 result for TIC 12345678."""
    return Table(
        {
            "TIC": ["12345678"],
            "Disp": [""],
            "m_TIC": ["-1"],
            "RAJ2000": [TARGET_RA],
            "DEJ2000": [TARGET_DEC],
            "Mass": [1.0],
            "Rad": [1.0],
            "Teff": [5800.0],
            "[M/H]": [0.0],
            "e_[M/H]": [0.08],
            "E_B-V": [0.01],
            "s_E_B-V": [0.01],
            "GAIA": ["999"],
            "_2MASS": ["j2m"],
            "WISEA": ["wise"],
            "TYC": ["1234-5678-1"],
        }
    )


def _tycho_table(rows):
    """Tycho-2 cone result. `rows` = list of (ra, dec, BTmag, VTmag) tuples."""
    return Table(
        {
            "RAmdeg": [r[0] for r in rows],
            "DEmdeg": [r[1] for r in rows],
            "BTmag": [r[2] for r in rows],
            "e_BTmag": [0.03] * len(rows),
            "VTmag": [r[3] for r in rows],
            "e_VTmag": [0.03] * len(rows),
        }
    )


def _gaia_dr3_table(plx=4.587, e_plx=0.0143):
    """One-row Gaia DR3 cone result for the target, out of zero-point range.

    Solved = 3 keeps it outside the Lindegren+2021 prescription, so the
    zero point is 0 and the written prior is the raw catalog parallax --
    which keeps the assertions on the value/error, not on gaiadr3-zeropoint
    (an optional dependency).
    """
    return Table(
        {
            "Source": ["999"],
            "RA_ICRS": [TARGET_RA],
            "DE_ICRS": [TARGET_DEC],
            "Plx": [plx],
            "e_Plx": [e_plx],
            "Gmag": [10.0],
            "e_Gmag": [0.002],
            "BPmag": [10.4],
            "e_BPmag": [0.003],
            "RPmag": [9.5],
            "e_RPmag": [0.003],
            "RUWE": [1.0],
            "nueff": [1.5],
            "pscol": [1.4],
            "ELAT": [0.0],
            "Solved": [3],
            "pmRA": [10.0],
            "pmDE": [-5.0],
        }
    )


def _ucac_table(bmag=11.0, vmag=10.5, eg=3.0, er=3.0, ei=3.0):
    """One-row UCAC4/APASS cone result centered on the target.

    UCAC4 stores the APASS errors as hundredths of a magnitude; 99 is the
    catalog's "no data" sentinel.
    """
    return Table(
        {
            "RAJ2000": [TARGET_RA],
            "DEJ2000": [TARGET_DEC],
            "Bmag": [bmag],
            "e_Bmag": [3.0],
            "Vmag": [vmag],
            "e_Vmag": [3.0],
            "gmag": [10.8],
            "e_gmag": [eg],
            "rmag": [10.3],
            "e_rmag": [er],
            "imag": [10.1],
            "e_imag": [ei],
        }
    )


@pytest.fixture
def patched_catalogs(monkeypatch):
    """Route every network call through a dict of synthetic tables.

    Yields the dict; tests fill in the catalogs they care about and every
    other catalog resolves to None (not found).
    """
    catalogs = {}

    def fake_query_id(catalog, target_id):
        return catalogs.get(catalog)

    def fake_query_region(catalog, ra, dec, radius_arcmin):
        return catalogs.get(catalog)

    monkeypatch.setattr(mk, "query_id", fake_query_id)
    monkeypatch.setattr(mk, "query_region", fake_query_region)
    monkeypatch.setattr(mk, "schlegel_av", lambda ra, dec: 0.5)

    catalogs["IV/39/tic82"] = _tic_table()
    return catalogs


# --- .sed reader --------------------------------------------------------------


def _read_sed_rows(path):
    """Parse a written .sed YAML into {band_name: (mag, err)} for live rows.

    Commented-out (disabled) entries are deliberately excluded -- they are not
    part of the fit.
    """
    rows = {}
    name = None
    entry = {}
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("- name:"):
            if name is not None:
                rows[name] = (entry.get("mag"), entry.get("err"))
            name = stripped.split(":", 1)[1].strip().strip('"')
            entry = {}
        elif name is not None and stripped.startswith(("mag:", "err:")):
            field, val = stripped.split(":", 1)
            entry[field.strip()] = float(val)
    if name is not None:
        rows[name] = (entry.get("mag"), entry.get("err"))
    return rows


def _run(tmp_path, **kwargs):
    """Run mkticsed into tmp_path and return the parsed .sed rows."""
    mk.mkticsed(
        ticid="12345678",
        star_name="Host",
        outpath=str(tmp_path),
        ucac=True,
        tycho=True,
        **kwargs,
    )
    return _read_sed_rows(tmp_path / f"{tmp_path.name}.sed.yaml")


def _read_priors(path):
    """Parse a written params YAML into {param path: {field: value}}.

    Through the YAML loader itself, so a field that would not parse in a
    real params file (the citation list) fails here too.
    """
    return yaml.safe_load(path.read_text())


def _prior_notes(path):
    """The commented header lines of a written params YAML."""
    return [
        ln.lstrip("# ").rstrip()
        for ln in path.read_text().splitlines()
        if ln.startswith("#")
    ]


# --- 2.5.5: APASS-vs-Tycho dedup must use the matched Tycho row ---------------


def test_apass_dedup_uses_matched_tycho_row_not_row_zero(
    tmp_path, patched_catalogs
):
    """
    Given a Tycho cone whose row 0 is a 30" contaminant and whose *matched*
      (nearest) row is the target, and an APASS B/V that duplicates the
      matched star's BT/VT,
    When mkticsed writes the SED,
    Then the duplicate APASS B and V rows are dropped (the dedup compared
      against the matched star, not against row 0).
    """
    # Arrange: row 0 = contaminant (BT 15), row 1 = target (BT 11, VT 10.5).
    patched_catalogs["I/259/TYC2"] = _tycho_table(
        [
            (OTHER_RA, OTHER_DEC, 15.0, 14.5),
            (TARGET_RA, TARGET_DEC, 11.0, 10.5),
        ]
    )
    patched_catalogs["UCAC4"] = _ucac_table(bmag=11.0, vmag=10.5)

    # Act
    rows = _run(tmp_path, priorfile=str(tmp_path / "p.yaml"))

    # Assert: the Tycho rows are the matched star's, and APASS B/V are deduped.
    assert rows["TYCHO/TYCHO.B"][0] == pytest.approx(11.0)
    assert rows["TYCHO/TYCHO.V"][0] == pytest.approx(10.5)
    assert "Generic/Bessell.B" not in rows
    assert "Generic/Bessell.V" not in rows


def test_apass_kept_when_only_unmatched_tycho_row_duplicates_it(
    tmp_path, patched_catalogs
):
    """
    Given a Tycho cone whose row 0 is a contaminant that happens to share the
      APASS B/V magnitudes, while the matched row is a different star,
    When mkticsed writes the SED,
    Then the APASS B and V rows survive -- an unrelated star must not suppress
      the target's photometry.
    """
    # Arrange: row 0 = contaminant with the same mags as APASS; row 1 = target.
    patched_catalogs["I/259/TYC2"] = _tycho_table(
        [
            (OTHER_RA, OTHER_DEC, 11.0, 10.5),
            (TARGET_RA, TARGET_DEC, 15.0, 14.5),
        ]
    )
    patched_catalogs["UCAC4"] = _ucac_table(bmag=11.0, vmag=10.5)

    # Act
    rows = _run(tmp_path, priorfile=str(tmp_path / "p.yaml"))

    # Assert
    assert rows["TYCHO/TYCHO.B"][0] == pytest.approx(15.0)
    assert rows["Generic/Bessell.B"][0] == pytest.approx(11.0)
    assert rows["Generic/Bessell.V"][0] == pytest.approx(10.5)


# --- 2.5.6: the 99 "no data" sentinel must gate g/r/i too ---------------------


def test_apass_gri_with_sentinel_error_is_skipped(tmp_path, patched_catalogs):
    """
    Given APASS g/r/i whose UCAC4 errors are the 99 "no data" sentinel,
    When mkticsed writes the SED,
    Then no SDSS g/r/i rows are written (pre-fix they were written with a
      fabricated 0.99 mag error).
    """
    # Arrange
    patched_catalogs["UCAC4"] = _ucac_table(eg=99.0, er=99.0, ei=99.0)

    # Act
    rows = _run(tmp_path, priorfile=str(tmp_path / "p.yaml"))

    # Assert
    assert "SLOAN/SDSS.g" not in rows
    assert "SLOAN/SDSS.r" not in rows
    assert "SLOAN/SDSS.i" not in rows


def test_apass_gri_with_real_errors_is_written(tmp_path, patched_catalogs):
    """
    Given APASS g/r/i with genuine UCAC4 errors (hundredths of a magnitude),
    When mkticsed writes the SED,
    Then the SDSS g/r/i rows are written with those errors -- the sentinel
      guard must not swallow real data.
    """
    # Arrange: 3 hundredths -> 0.03 mag, above the 0.02 floor.
    patched_catalogs["UCAC4"] = _ucac_table(eg=3.0, er=3.0, ei=5.0)

    # Act
    rows = _run(tmp_path, priorfile=str(tmp_path / "p.yaml"))

    # Assert
    assert rows["SLOAN/SDSS.g"] == (pytest.approx(10.8), pytest.approx(0.03))
    assert rows["SLOAN/SDSS.r"] == (pytest.approx(10.3), pytest.approx(0.03))
    assert rows["SLOAN/SDSS.i"] == (pytest.approx(10.1), pytest.approx(0.05))


def test_apass_bv_sentinel_error_is_skipped(tmp_path, patched_catalogs):
    """
    Given APASS B/V errors of 99 and no Tycho counterpart,
    When mkticsed writes the SED,
    Then no Bessell B/V rows are written -- the pre-existing B/V sentinel
      guard is pinned alongside the new g/r/i one.
    """
    # Arrange
    ucac = _ucac_table(bmag=11.0, vmag=10.5)
    ucac["e_Bmag"] = [99.0]
    ucac["e_Vmag"] = [99.0]
    patched_catalogs["UCAC4"] = ucac

    # Act
    rows = _run(tmp_path, priorfile=str(tmp_path / "p.yaml"))

    # Assert
    assert "Generic/Bessell.B" not in rows
    assert "Generic/Bessell.V" not in rows


def test_apass_bv_kept_when_no_tycho_source_exists(tmp_path, patched_catalogs):
    """
    Given APASS B/V photometry and no Tycho-2 source anywhere in the cone,
    When mkticsed writes the SED,
    Then the Bessell B and V rows are written -- with no Tycho counterpart
      there is nothing to deduplicate against, so the NaN reference must not
      suppress them (mkticsed.pro uses a -99 sentinel and keeps them).
    """
    # Arrange: no "I/259/TYC2" entry at all -> the query returns None.
    patched_catalogs["UCAC4"] = _ucac_table(bmag=11.0, vmag=10.5)

    # Act
    rows = _run(tmp_path, priorfile=str(tmp_path / "p.yaml"))

    # Assert
    assert rows["Generic/Bessell.B"] == (
        pytest.approx(11.0),
        pytest.approx(0.03),
    )
    assert rows["Generic/Bessell.V"] == (
        pytest.approx(10.5),
        pytest.approx(0.03),
    )


# --- 3.9: the astrometric prior belongs in parallax space ---------------------


def _elbadry_f(g):
    """El-Badry, Rix & Heintz 2021 Eq. 16, written out independently of
    mkticsed so a typo in its coefficients cannot pass by agreeing with
    itself."""
    return (
        0.21 * np.exp(-(((g - 12.65) / 0.90) ** 2))
        + 1.141
        + 0.0040 * g
        - 0.00062 * g**2
    )


@pytest.mark.parametrize(
    "gmag, expected",
    [
        (12.65, _elbadry_f(12.65)),  # the peak, ~1.30
        (10.0, _elbadry_f(10.0)),
        (18.0, _elbadry_f(18.0)),
        (5.0, _elbadry_f(7.0)),  # held at the calibrated edge
        (21.0, 1.0),  # the fit dips below 1 here; never shrink an error
        (22.0, 1.0),
    ],
)
def test_elbadry_inflation_follows_eq16_inside_its_range(gmag, expected):
    """
    Given a Gaia G magnitude,
    When the El-Badry+2021 inflation factor is evaluated,
    Then it matches their Eq. 16, held at the edge outside 7 < G < 21 and
    never below 1.
    """
    # Act / Assert
    assert mk.elbadry_inflation(gmag) == pytest.approx(expected, rel=1e-9)


def test_high_ruwe_parallax_carries_an_underestimate_warning(
    tmp_path, patched_catalogs
):
    """
    Given a Gaia DR3 row with RUWE > 1.4,
    When mkticsed writes the params file,
    Then the header warns that the inflated uncertainty is likely still
    too small.
    """
    # Arrange
    table = _gaia_dr3_table()
    table["RUWE"] = [2.3]
    patched_catalogs["I/355/gaiadr3"] = table
    priorfile = tmp_path / "p.yaml"

    # Act
    _run(tmp_path, priorfile=str(priorfile))
    notes = " ".join(_prior_notes(priorfile))

    # Assert
    assert "RUWE = 2.30 > 1.4" in notes


def test_gaia_parallax_written_as_a_parallax_prior(tmp_path, patched_catalogs):
    """
    Given a Gaia DR3 row with a positive parallax,
    When mkticsed writes the params file,
    Then it carries a Gaussian prior on star.<name>.parallax whose mu is
      the (zero-point-corrected) measurement in mas and whose sigma is
      sqrt((f(G) e_Plx)^2 + 0.01^2), f the El-Badry+2021 inflation -- and
      no distance prior, which was a
      first-order propagation of a nonlinear map (EXOFASTv2's
      mkticsed.pro writes `parallax`, never a distance prior).
    """
    # Arrange
    patched_catalogs["I/355/gaiadr3"] = _gaia_dr3_table(
        plx=4.587, e_plx=0.0143
    )
    priorfile = tmp_path / "p.yaml"

    # Act
    _run(tmp_path, priorfile=str(priorfile))
    priors = _read_priors(priorfile)

    # Assert
    assert "star.Host.parallax" in priors
    assert priors["star.Host.parallax"]["mu"] == pytest.approx(4.587)
    assert priors["star.Host.parallax"]["sigma"] == pytest.approx(
        np.hypot(_elbadry_f(10.0) * 0.0143, 0.01), abs=1e-5
    )
    # The fixture is outside the zero-point range (Solved = 3), so the
    # citation names the catalog (mission + DR3 papers, as Gaia's credit
    # instructions require) and the inflation, but not Lindegren+2021.
    assert priors["star.Host.parallax"]["citation"] == [
        "GaiaCollaboration:2016",
        "GaiaCollaboration:2023",
        "ElBadry:2021",
    ]
    assert "star.Host.distance" not in priors


def test_negative_parallax_is_still_written_as_a_prior(
    tmp_path, patched_catalogs
):
    """
    Given a Gaia DR3 row whose parallax is negative,
    When mkticsed writes the params file,
    Then the prior is written live with the negative mu (in parallax
      space `distance` is the sampled, positive-bounded coordinate, so a
      Gaussian centred below zero is a finite one-sided penalty), no
      distance seed is written -- nothing may invert a negative parallax
      -- and the header says so.
    """
    # Arrange
    patched_catalogs["I/355/gaiadr3"] = _gaia_dr3_table(plx=-0.5, e_plx=0.2)
    priorfile = tmp_path / "p.yaml"

    # Act
    _run(tmp_path, priorfile=str(priorfile))
    priors = _read_priors(priorfile)
    notes = " ".join(_prior_notes(priorfile))

    # Assert
    assert priors["star.Host.parallax"]["mu"] == pytest.approx(-0.5)
    assert priors["star.Host.parallax"]["sigma"] == pytest.approx(
        np.hypot(_elbadry_f(10.0) * 0.2, 0.01), abs=1e-5
    )
    assert "star.Host.distance" not in priors
    assert "NEGATIVE" in notes


def test_stromgren_feh_header_note_spells_casagrande_correctly(
    tmp_path, patched_catalogs
):
    """
    Given a TIC row with no [M/H] and a Paunzen+2015 Stromgren row inside
      the calibration range of Casagrande+2011 eq. 2,
    When mkticsed writes the params file,
    Then a [Fe/H] prior is written AND the emitted header note names
      "Casagrande" -- the author's actual name.  The header is user-facing
      output, so a misspelling there ("Cassegrande", until 2026-08) ships to
      every user of the tool and into every paper written from it.
    """
    # Arrange: TIC with a missing [M/H] so the Stromgren pathway is reached.
    tic = _tic_table()
    tic["[M/H]"] = [np.nan]
    patched_catalogs["IV/39/tic82"] = tic
    patched_catalogs["J/A+A/580/A23/catalog"] = Table(
        {
            "RAJ2000": [TARGET_RA],
            "DEJ2000": [TARGET_DEC],
            "b-y": [0.40],
            "e_b-y": [0.005],
            "m1": [0.20],
            "e_m1": [0.005],
            "c1": [0.35],
            "e_c1": [0.005],
        }
    )
    priorfile = tmp_path / "p.yaml"

    # Act
    _run(tmp_path, priorfile=str(priorfile))
    priors = _read_priors(priorfile)
    notes = " ".join(_prior_notes(priorfile))

    # Assert
    assert "star.Host.feh" in priors
    assert "Casagrande+2011" in notes
    assert "Cassegrande" not in notes


def test_a_neighbors_stromgren_feh_is_not_the_targets(
    tmp_path, patched_catalogs
):
    """
    Given a TIC row with no [M/H], and a Paunzen+2015 star 60 arcsec away
      inside the default 120 arcsec search radius,
    When mkticsed writes the params file,
    Then the neighbor's metallicity is not written: [Fe/H] gets the wide
      prior.  EXOFASTv2 accepts only a Tycho-2 ID match.
    """
    # Arrange
    tic = _tic_table()
    tic["[M/H]"] = [np.nan]
    patched_catalogs["IV/39/tic82"] = tic
    patched_catalogs["J/A+A/580/A23/catalog"] = Table(
        {
            "RAJ2000": [TARGET_RA],
            "DEJ2000": [TARGET_DEC + 60.0 / 3600.0],
            "b-y": [0.40],
            "e_b-y": [0.005],
            "m1": [0.20],
            "e_m1": [0.005],
            "c1": [0.35],
            "e_c1": [0.005],
        }
    )
    priorfile = tmp_path / "p.yaml"

    # Act
    _run(tmp_path, priorfile=str(priorfile))
    priors = _read_priors(priorfile)

    # Assert
    assert priors["star.Host.feh"]["mu"] == 0.0
    assert priors["star.Host.feh"]["sigma"] == 1.0
    assert "Casagrande" not in " ".join(_prior_notes(priorfile))


def test_no_gaia_dr2_is_queried_or_written(tmp_path, patched_catalogs):
    """
    Given a Gaia DR2 row on the target but no DR3 one (DR2 was dropped on
      2026-12-02, DR4 release day),
    When mkticsed writes the params file,
    Then no parallax prior is written from it and DR2 is no catalog of
      mkticsed's any more.
    """
    # Arrange
    patched_catalogs["I/345/gaia2"] = Table(
        {"Source": ["999"], "Plx": [2.0], "e_Plx": [0.05], "Gmag": [14.0]}
    )
    priorfile = tmp_path / "p.yaml"

    # Act
    _run(tmp_path, priorfile=str(priorfile))
    priors = _read_priors(priorfile)

    # Assert
    assert "star.Host.parallax" not in priors
    assert all(c.vizier != "I/345/gaia2" for c in mk.CATALOGS.values())
    assert "Lindegren+2018" not in " ".join(_prior_notes(priorfile))


# --- 4.12: the per-catalog error floors, match radii and rejection gates ------
#
# These pin the numbers the CATALOGS table drives. They are deliberately
# written out here rather than read back from mkticsed.CATALOGS: a test that
# consults the table it is testing pins nothing.


def _all_catalogs(err=1e-6):
    """Every photometric catalog, one row on the target, all errors = `err`.

    UCAC4 errors are in hundredths of a magnitude, so its `err` is scaled up
    by 100 to land on the same magnitude as everyone else's.
    """
    return {
        "I/355/gaiadr3": Table(
            {
                "Source": ["999"],
                "RA_ICRS": [TARGET_RA],
                "DE_ICRS": [TARGET_DEC],
                "Plx": [4.0],
                "e_Plx": [0.01],
                "Solved": [3],
                "Gmag": [10.0],
                "e_Gmag": [err],
                "BPmag": [10.4],
                "e_BPmag": [err],
                "RPmag": [9.5],
                "e_RPmag": [err],
            }
        ),
        "II/246/out": Table(
            {
                "_2MASS": ["j2m"],
                "RAJ2000": [TARGET_RA],
                "DEJ2000": [TARGET_DEC],
                "Jmag": [9.0],
                "e_Jmag": [err],
                "Hmag": [8.7],
                "e_Hmag": [err],
                "Kmag": [8.6],
                "e_Kmag": [err],
            }
        ),
        "II/328/allwise": Table(
            {
                "AllWISE": ["wise"],
                "RAJ2000": [TARGET_RA],
                "DEJ2000": [TARGET_DEC],
                "W1mag": [8.5],
                "e_W1mag": [err],
                "W2mag": [8.4],
                "e_W2mag": [err],
                "W3mag": [8.3],
                "e_W3mag": [err],
                "W4mag": [8.2],
                "e_W4mag": [err],
            }
        ),
        "I/259/TYC2": Table(
            {
                "RAmdeg": [TARGET_RA],
                "DEmdeg": [TARGET_DEC],
                "BTmag": [11.5],
                "e_BTmag": [err],
                "VTmag": [10.9],
                "e_VTmag": [err],
            }
        ),
        "UCAC4": Table(
            {
                "RAJ2000": [TARGET_RA],
                "DEJ2000": [TARGET_DEC],
                # distinct from BT/VT above, or the dedup drops them
                "Bmag": [12.5],
                "e_Bmag": [err * 100.0],
                "Vmag": [11.9],
                "e_Vmag": [err * 100.0],
                "gmag": [10.8],
                "e_gmag": [err * 100.0],
                "rmag": [10.3],
                "e_rmag": [err * 100.0],
                "imag": [10.1],
                "e_imag": [err * 100.0],
            }
        ),
        "II/168/ubvmeans": Table(
            {
                "RAJ2000": [TARGET_RA],
                "DEJ2000": [TARGET_DEC],
                "Vmag": [10.6],
                "e_Vmag": [err],
                "B-V": [0.6],
                "e_B-V": [err],
                "U-B": [0.1],
                "e_U-B": [err],
            }
        ),
        "II/312/ais": Table(
            {
                "RAJ2000": [TARGET_RA],
                "DEJ2000": [TARGET_DEC],
                "FUV": [18.5],
                "e_FUV": [err],
                "NUV": [16.2],
                "e_NUV": [err],
            }
        ),
    }


# band -> the error floor its catalog imposes, in magnitudes.
EXPECTED_FLOORS = {
    "GAIA/GAIA3.G": 0.02,
    "GAIA/GAIA3.Gbp": 0.02,
    "GAIA/GAIA3.Grp": 0.02,
    "2MASS/2MASS.J": 0.02,
    "2MASS/2MASS.H": 0.02,
    "2MASS/2MASS.Ks": 0.02,
    "WISE/WISE.W1": 0.03,
    "WISE/WISE.W2": 0.03,
    "WISE/WISE.W3": 0.03,
    "WISE/WISE.W4": 0.10,
    "TYCHO/TYCHO.B": 0.02,
    "TYCHO/TYCHO.V": 0.02,
    "SLOAN/SDSS.g": 0.02,
    "SLOAN/SDSS.r": 0.02,
    "SLOAN/SDSS.i": 0.02,
    # written by UCAC4/APASS and again by Mermilliod; both floor at 0.02
    "Generic/Bessell.B": 0.02,
    "Generic/Bessell.V": 0.02,
    "Generic/Bessell.U": 0.02,
    "GALEX/GALEX.FUV": 0.10,
    "GALEX/GALEX.NUV": 0.10,
}


@pytest.mark.parametrize("band", sorted(EXPECTED_FLOORS))
def test_each_catalog_applies_its_own_error_floor(
    band, tmp_path, patched_catalogs
):
    """
    Given every catalog reporting a negligible uncertainty,
    When mkticsed writes the SED,
    Then each band carries its own catalog's error floor -- WISE W4 and both
      GALEX bands at 0.10 mag, WISE W1-W3 at 0.03, everything else at 0.02.
    """
    # Arrange
    patched_catalogs.update(_all_catalogs(err=1e-6))

    # Act
    rows = _run(
        tmp_path, priorfile=str(tmp_path / "p.yaml"), merm=True, galex=True
    )

    # Assert
    assert rows[band][1] == pytest.approx(EXPECTED_FLOORS[band])


def test_a_real_error_above_the_floor_is_used_as_reported(
    tmp_path, patched_catalogs
):
    """
    Given uncertainties comfortably above every floor,
    When mkticsed writes the SED,
    Then the catalog's own error is written, not the floor -- the floor must
      raise a too-small error, never replace a real one.
    """
    # Arrange: 0.15 mag clears the 0.10 W4/GALEX floor as well as the 0.02s.
    patched_catalogs.update(_all_catalogs(err=0.15))

    # Act
    rows = _run(
        tmp_path, priorfile=str(tmp_path / "p.yaml"), merm=True, galex=True
    )

    # Assert
    for band in EXPECTED_FLOORS:
        if band in ("Generic/Bessell.U", "Generic/Bessell.B"):
            continue  # Mermilliod adds its colors' errors in quadrature
        assert rows[band][1] == pytest.approx(0.15), band


def test_ucac_errors_are_hundredths_of_a_magnitude(tmp_path, patched_catalogs):
    """
    Given a UCAC4/APASS error of 7 (the catalog's units),
    When mkticsed writes the SED,
    Then the SED row carries 0.07 mag -- the x0.01 conversion is applied
      before the floor, and only for this catalog.
    """
    # Arrange
    catalogs = _all_catalogs()
    catalogs["UCAC4"]["e_gmag"] = [7.0]
    patched_catalogs.update(catalogs)

    # Act
    rows = _run(tmp_path, priorfile=str(tmp_path / "p.yaml"))

    # Assert
    assert rows["SLOAN/SDSS.g"][1] == pytest.approx(0.07)


@pytest.mark.parametrize(
    "band,err,kept",
    [
        # Gaia, 2MASS and WISE reject an error of 1 mag or more.
        ("GAIA/GAIA3.G", 0.999, True),
        ("GAIA/GAIA3.G", 1.0, False),
        ("2MASS/2MASS.J", 0.999, True),
        ("2MASS/2MASS.J", 1.0, False),
        ("WISE/WISE.W1", 0.999, True),
        ("WISE/WISE.W1", 1.0, False),
        # Tycho-2 and GALEX have no such gate.
        ("TYCHO/TYCHO.B", 3.0, True),
        ("GALEX/GALEX.FUV", 3.0, True),
    ],
)
def test_the_implausible_error_gate_is_per_catalog(
    band, err, kept, tmp_path, patched_catalogs
):
    """
    Given one catalog reporting an implausibly large uncertainty,
    When mkticsed writes the SED,
    Then the row survives or not according to that catalog's own gate.
    """
    # Arrange
    catalogs = _all_catalogs()
    col = {
        "GAIA/GAIA3.G": ("I/355/gaiadr3", "e_Gmag"),
        "2MASS/2MASS.J": ("II/246/out", "e_Jmag"),
        "WISE/WISE.W1": ("II/328/allwise", "e_W1mag"),
        "TYCHO/TYCHO.B": ("I/259/TYC2", "e_BTmag"),
        "GALEX/GALEX.FUV": ("II/312/ais", "e_FUV"),
    }[band]
    catalogs[col[0]][col[1]] = [err]
    patched_catalogs.update(catalogs)

    # Act
    rows = _run(tmp_path, priorfile=str(tmp_path / "p.yaml"), galex=True)

    # Assert
    assert (band in rows) is kept


def test_gaia_rejects_its_minus_nine_magnitude_sentinel(
    tmp_path, patched_catalogs
):
    """
    Given a Gaia band whose magnitude is the catalog's absent-band sentinel,
    When mkticsed writes the SED,
    Then that band is dropped while the neighbouring real bands survive --
      the sentinel test is Gaia's alone, keyed on mag > -9.
    """
    # Arrange
    catalogs = _all_catalogs()
    catalogs["I/355/gaiadr3"]["BPmag"] = [-99.0]
    patched_catalogs.update(catalogs)

    # Act
    rows = _run(tmp_path, priorfile=str(tmp_path / "p.yaml"))

    # Assert
    assert "GAIA/GAIA3.Gbp" not in rows
    assert "GAIA/GAIA3.G" in rows
    assert "GAIA/GAIA3.Grp" in rows


@pytest.mark.parametrize(
    "catalog,offset_arcsec,kept",
    [
        # Gaia DR3 accepts a positional fallback only inside 1"
        ("gaia3", 0.5, True),
        ("gaia3", 1.5, False),
        # 2MASS inside 2"
        ("2mass", 1.5, True),
        ("2mass", 2.5, False),
        # AllWISE inside 15" -- its beam is wide, so its match radius is too
        ("wise", 10.0, True),
        ("wise", 20.0, False),
        # Tycho-2 has no ID to match on and takes the nearest row, whatever
        # the separation
        ("tycho", 60.0, True),
    ],
)
def test_positional_fallback_radius_is_per_catalog(
    catalog, offset_arcsec, kept
):
    """
    Given a cone result whose only row misses the cross-match ID and sits a
      given distance from the target,
    When _match_row looks for the target,
    Then the row is accepted only within that catalog's own match radius.
    """
    # Arrange
    cat = mk.CATALOGS[catalog]
    ra = TARGET_RA + offset_arcsec / 3600.0 / np.cos(np.radians(TARGET_DEC))
    table = Table({cat.ra_col: [ra], cat.dec_col: [TARGET_DEC]})

    # Act
    row, _ = mk._match_row(table, TARGET_RA, TARGET_DEC, cat, "no-such-id")

    # Assert
    assert (row >= 0) is kept


def test_the_id_cross_match_beats_the_nearer_star():
    """
    Given a cone whose row 0 is nearer the target but carries another ID,
    When _match_row looks for the target,
    Then the ID match wins, and it reports no separation (none was measured).
    """
    # Arrange
    table = Table(
        {
            "_2MASS": ["other", "j2m"],
            "RAJ2000": [TARGET_RA, OTHER_RA],
            "DEJ2000": [TARGET_DEC, OTHER_DEC],
        }
    )

    # Act
    row, sep = mk._match_row(
        table, TARGET_RA, TARGET_DEC, mk.CATALOGS["2mass"], "j2m"
    )

    # Assert
    assert row == 1
    assert not np.isfinite(sep)


# --- target-name resolution ---------------------------------------------------


@pytest.mark.parametrize(
    "target", ["402026209", "TIC402026209", "TIC 402026209", " tic 402026209 "]
)
def test_a_tic_id_resolves_without_asking_simbad(target, monkeypatch):
    """
    Given a TIC ID in any of its spellings,
    When resolve_ticid is called,
    Then the numeric ID comes back and SIMBAD is never queried.
    """

    # Arrange
    def no_simbad(name):
        raise AssertionError(f"SIMBAD queried for {name!r}")

    monkeypatch.setattr(mk, "simbad_ids", no_simbad)

    # Act / Assert
    assert mk.resolve_ticid(target) == "402026209"


def test_a_star_name_resolves_to_its_tic_id_through_simbad(monkeypatch):
    """
    Given a name SIMBAD knows (as getdata accepts, e.g. TOI-1234),
    When resolve_ticid is called,
    Then the TIC ID among SIMBAD's identifiers is returned.
    """
    # Arrange
    monkeypatch.setattr(
        mk,
        "simbad_ids",
        lambda name: ["TOI-1234", "Gaia DR3 1", "TIC 90504905", "2MASS J1"],
    )

    # Act / Assert
    assert mk.resolve_ticid("TOI-1234") == "90504905"


@pytest.mark.parametrize(
    "ids, message",
    [
        (["Gaia DR3 1"], "no TIC ID"),
        (["TIC 1", "TIC 2"], "several TIC IDs"),
    ],
)
def test_a_name_without_one_tic_id_exits_naming_the_target(
    ids, message, monkeypatch
):
    """
    Given a name whose SIMBAD identifiers hold zero or several TIC IDs,
    When resolve_ticid is called,
    Then it exits with an error naming the target rather than guessing.
    """
    # Arrange
    monkeypatch.setattr(mk, "simbad_ids", lambda name: ids)

    # Act
    with pytest.raises(SystemExit) as exc:
        mk.resolve_ticid("Some Star")

    # Assert
    assert message in str(exc.value)
    assert "Some Star" in str(exc.value)


# --- output file names --------------------------------------------------------


def test_outputs_are_named_after_the_output_directory(
    tmp_path, patched_catalogs
):
    """
    Given a fit directory named like ~/modeling/toi1234,
    When mkticsed runs there with no --name,
    Then it writes toi1234.params.yaml and toi1234.sed.yaml (and, with
    --exofast, toi1234.sed.txt), matching exozippy-exofast2exozippy.
    """
    # Arrange
    fitdir = tmp_path / "toi1234"
    fitdir.mkdir()

    # Act
    mk.mkticsed(ticid="12345678", outpath=str(fitdir), exofast=True)

    # Assert
    assert sorted(p.name for p in fitdir.iterdir()) == [
        "toi1234.params.yaml",
        "toi1234.sed.txt",
        "toi1234.sed.yaml",
    ]


def test_name_overrides_the_output_file_names(tmp_path, patched_catalogs):
    """
    Given an explicit name,
    When mkticsed runs,
    Then the outputs carry that name instead of the directory's.
    """
    # Act
    mk.mkticsed(ticid="12345678", outpath=str(tmp_path), name="wasp4")

    # Assert
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "wasp4.params.yaml",
        "wasp4.sed.yaml",
    ]


# --- 1.9.1: every row carries its catalog's TRUE magnitude system -------------

# The catalogs mkticsed reads, by the system they publish in: APASS g'r'i'
# (UCAC4) and GALEX are AB; everything else is Vega.
_AB_ROWS = {
    "SLOAN/SDSS.g",
    "SLOAN/SDSS.r",
    "SLOAN/SDSS.i",
    "GALEX/GALEX.FUV",
    "GALEX/GALEX.NUV",
}


def test_every_written_row_states_its_native_magnitude_system(
    tmp_path, patched_catalogs
):
    """
    Given every catalog returning photometry (GALEX and Mermilliod enabled),
    When mkticsed writes the SED,
    Then EVERY row -- live and commented-out, Vega included -- carries an
      explicit magsys, AB for the APASS g'r'i' and GALEX rows and Vega for
      the rest (JDE 2026-10-01: an absent key reads as unconsidered).

    Pre-fix every row was tagged Vega, and the tag was suppressed when it
    was Vega -- so the AB rows were written AS Vega.
    """
    # Arrange
    patched_catalogs.update(_all_catalogs(err=0.05))

    # Act
    mk.mkticsed(
        ticid="12345678",
        star_name="Host",
        outpath=str(tmp_path),
        ucac=True,
        tycho=True,
        merm=True,
        galex=True,
    )
    path = tmp_path / f"{tmp_path.name}.sed.yaml"
    live = yaml.safe_load(path.read_text())["filters"]

    # Assert
    assert {r["name"] for r in live} >= _AB_ROWS
    for r in live:
        expected = "AB" if r["name"] in _AB_ROWS else "Vega"
        assert r["magsys"] == expected, r["name"]
    text = path.read_text()
    assert text.count("# - name:") == text.count("#   magsys:")


# --- Gaia DR3 photometry must be written with the DR3 filter curves ----------

_GAIA_DR3_ROWS = {
    "GAIA/GAIA3.G": 10.0,
    "GAIA/GAIA3.Gbp": 10.4,
    "GAIA/GAIA3.Grp": 9.5,
}


def _mist_column(svo_id):
    """The BC-grid column an SVO filter id resolves to (filternames.txt)."""
    return resolve_filter_name(svo_id, _load_alias_table(), "MIST")


def test_gaia_dr3_photometry_is_written_with_the_dr3_filter_curves(
    tmp_path, patched_catalogs
):
    """
    Given a Gaia DR3 match with G, BP and RP,
    When mkticsed writes the SED,
    Then the three magnitudes are written against the DR3 curves
      (GAIA/GAIA3.*, BC columns Gaia_*_EDR3), no row names a DR2 curve
      (GAIA/GAIA2r.*), and the header makes no "<1 mmag" claim.

    Pre-fix the DR3 magnitudes were written against GAIA/GAIA2r.*, with a
    header note that the curves agree to <1 mmag; in the shipped BC grid
    they differ by 0.03-0.07 mag in G at A_V = 6 (the test below).
    """
    # Arrange
    patched_catalogs["I/355/gaiadr3"] = _gaia_dr3_table()

    # Act
    rows = _run(tmp_path, priorfile=str(tmp_path / "p.yaml"))
    text = (tmp_path / f"{tmp_path.name}.sed.yaml").read_text()

    # Assert
    for band, mag in _GAIA_DR3_ROWS.items():
        assert rows[band][0] == pytest.approx(mag), band
        assert _mist_column(band).endswith("_EDR3")
    assert "GAIA2r" not in text
    assert "mmag" not in text


def test_bc_grid_distinguishes_the_dr2_and_dr3_gaia_curves_when_reddened():
    """
    Given the shipped NextGen GAIA BC table,
    When the DR3 (GAIA/GAIA3.*) and DR2 (GAIA/GAIA2r.*) columns are compared
      for solar-metallicity FGK dwarfs,
    Then they differ by several hundredths of a magnitude in G for a
      reddened star (A_V = 6) -- the two curves are NOT interchangeable, and
      a DR3 magnitude written against a DR2 curve is biased.

    Guards the claim mkticsed used to make ("<1 mmag for typical stars"):
    it holds only for G of an unreddened star.
    """
    # Arrange
    path = find_bc_table(DEFAULT_MODEL_ROOT, "NextGen", "GAIA")
    cols = {
        b: (
            _mist_column(f"GAIA/GAIA3.{b}"),
            _mist_column(f"GAIA/GAIA2r.{b}"),
        )
        for b in ("G", "Gbp", "Grp")
    }
    df = read_bc_table(
        path,
        columns=["teff", "logg", "feh", "alpha", "Av"]
        + [c for pair in cols.values() for c in pair],
        where={"feh": (0.0, 0.0), "logg": (4.5, 4.5)},
    )
    df = df[(df["alpha"] == 0.0) & df["teff"].between(4000.0, 6500.0)]

    def delta(band, av):
        sel = df[df["Av"] == av]
        assert len(sel) > 0, f"no A_V = {av} nodes"
        dr3, dr2 = cols[band]
        return (sel[dr3] - sel[dr2]).abs()

    # Act / Assert
    # Unreddened G: the old claim holds, to ~2 mmag ...
    assert delta("G", 0.0).max() < 0.003
    # ... but reddened G does not: > 0.03 mag across FGK at A_V = 6,
    assert delta("G", 6.0).min() > 0.03
    # and BP and RP differ by > 0.01 mag there too.
    assert delta("Gbp", 6.0).min() > 0.01
    assert delta("Grp", 6.0).min() > 0.01
