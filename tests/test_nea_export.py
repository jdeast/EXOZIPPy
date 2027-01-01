"""``<prefix>_nea.csv``: the NASA Exoplanet Archive delivery file
(``outputs/nea.py``, ported from EXOFASTv2's ``csv2nea.pro``).

Two defects of the IDL original are pinned here, on NUMBERS read back from
the written file (docs/testing.md, "covering a code path is not testing its
numbers"):

(a) csv2nea matched a results row to a map entry by AND-ing an array over the
    map with one over the results file, so rows matched essentially at
    random.  The fixture puts planet c on orbit 0 and planet b on orbit 1 --
    each planet's orbit element differs from its own index and from its
    neighbor's -- so a cell read at the wrong element cannot pass.
(b) A conversion-0 map row that was not handled kept the PREVIOUS row's value
    and errors.  The fixture has map entries whose Parameter is missing,
    inactive, or non-finite right after entries that ARE filled, and asserts
    those columns are absent rather than repeating their neighbor.

Plus the unit conversions (astropy, from the Parameter's own per-element
unit), the forced 1-sigma width, fixed values, and a round trip against the
same fit's ``<prefix>_results.csv``.
"""

import csv
import logging
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
import yaml

from exozippy import reporting
from exozippy.components.parameter import Parameter, PosteriorSummary
from exozippy.outputs import nea
from exozippy.outputs.latex import build_csv_output

N_DRAWS = 4001
RNG = np.random.default_rng(20270101)
COMPONENTS_DIR = Path(nea.__file__).resolve().parents[1] / "components"


def _param(label, unit, draws=None, names=None, initval=None, mask=None):
    """A Parameter with ``draws`` (n_elements x n_draws, user units) as its
    posterior, or held fixed at ``initval`` when ``draws`` is None."""
    n = len(names) if names else 1
    if initval is None:
        initval = [1.0] * n if n > 1 else 1.0
    p = Parameter(
        label=label,
        unit=unit,
        internal_unit=unit[0] if isinstance(unit, list) else unit,
        init_scale=0.1,
        latex=label,
        description=label,
        initval=initval,
        shape=(n,) if n > 1 else (),
        names=names,
        mask=mask,
    )
    if draws is not None:
        draws = np.asarray(draws, dtype=float)
        p.posterior = draws if n > 1 else draws.reshape(-1)
    return p


def _skewed(median, lo_width, hi_width, n=N_DRAWS):
    """Draws with a deliberately ASYMMETRIC interval, so a swapped err1/err2
    cannot round into agreement."""
    z = RNG.standard_normal(n)
    return median + np.where(z < 0, lo_width * z, hi_width * z)


class _Comp:
    def __init__(self, params, objects):
        for i, p in enumerate(params):
            setattr(self, f"p{i}", p)
        self._objects = objects

    def archive_objects(self, system):
        return self._objects


class _System:
    """What ``nea.collect`` and ``build_csv_output`` read off a System."""

    def __init__(self, comps):
        self.active_components = {f"c{i}": c for i, c in enumerate(comps)}

    def get_all_components(self):
        return list(self.active_components.values())

    def get_parameter_lookup(self):
        out = {}
        for c in self.active_components.values():
            for v in c.__dict__.values():
                if isinstance(v, Parameter):
                    out[v.label] = v
        return out


@pytest.fixture
def fit():
    """Two planets (b on orbit 1, c on orbit 0), one host star."""
    period = np.vstack(
        [_skewed(10.0, 0.001, 0.004), _skewed(3.0, 0.0002, 0.0001)]
    )
    ecc = np.vstack([_skewed(0.10, 0.02, 0.05), _skewed(0.30, 0.04, 0.01)])
    tt0 = np.vstack(
        [_skewed(2459000.5, 0.001, 0.002), _skewed(2459100.25, 0.0004, 0.0003)]
    )
    radius = np.vstack([_skewed(1.2, 0.05, 0.11), _skewed(2.0, 0.3, 0.1)])
    t14 = np.vstack(
        [_skewed(0.125, 0.002, 0.004), _skewed(0.08, 0.001, 0.002)]
    )
    delta = np.vstack(
        [_skewed(0.01, 0.001, 0.002), _skewed(0.0004, 1e-5, 3e-5)]
    )
    fave_bad = np.vstack([_skewed(100.0, 3.0, 9.0), np.full(N_DRAWS, np.nan)])
    params = {
        "orbit.period": _param("orbit.period", "d", period, names=["c", "b"]),
        "orbit.ecc": _param("orbit.ecc", "", ecc, names=["c", "b"]),
        # the transit midpoint at the optimal epoch (orbit.md)
        "orbit.tt0": _param("orbit.tt0", "d", tt0, names=["c", "b"]),
        # planet c's radius is in earthRad: a per-element unit override
        "planet.radius": _param(
            "planet.radius",
            ["jupiterRad", "earthRad"],
            radius,
            names=["b", "c"],
        ),
        "planet.t14": _param("planet.t14", "d", t14, names=["b", "c"]),
        "planet.delta": _param("planet.delta", "", delta, names=["b", "c"]),
        # c's fave is non-finite: blank with a WARNING, never b's value
        "planet.fave": _param("planet.fave", "", fave_bad, names=["b", "c"]),
        # b's K is INACTIVE (not part of its parameterization)
        "planet.K": _param(
            "planet.K",
            "m/s",
            np.vstack([_skewed(50.0, 2.0, 5.0), _skewed(7.0, 1.0, 2.0)]),
            names=["b", "c"],
            mask=[False, True],
        ),
        "star.teff": _param("star.teff", "K", _skewed(5800.0, 50.0, 120.0)),
        "star.luminosity": _param(
            "star.luminosity", "solLum", _skewed(1.5, 0.1, 0.3)
        ),
        "star.feh": _param("star.feh", "dex", _skewed(0.1, 0.05, 0.08)),
        "star.rv": _param("star.rv", "m/s", _skewed(-12345.0, 40.0, 90.0)),
        # held fixed: a value with no errors
        "star.age": _param("star.age", "Gyr", None, initval=4.5),
    }
    planets = _Comp(
        [params[k] for k in params if k.split(".")[0] in ("planet", "orbit")],
        [
            {
                "kind": "planet",
                "name": "b",
                "elements": {"planet": 0, "orbit": 1},
                "host": "A",
            },
            {
                "kind": "planet",
                "name": "c",
                "elements": {"planet": 1, "orbit": 0},
                "host": "A",
            },
        ],
    )
    stars = _Comp(
        [params[k] for k in params if k.startswith("star.")],
        [{"kind": "star", "name": "A", "elements": {"star": 0}}],
    )
    return _System([planets, stars]), params


def _parse(path):
    """The NEA file as {object name: {column: value}}, read the way the
    archive reads it: an object's rows follow its name row."""
    objects = {}
    current = None
    for row in csv.reader(
        ln for ln in Path(path).read_text().splitlines() if ln and ln[0] != "#"
    ):
        key, value = row
        if key in ("pl_defaultname", "st_name"):
            current = objects.setdefault(value, {})
            continue
        assert key not in current, f"{key} written twice for one object"
        current[key] = value
    return objects


def _interval(draws, unit_from, unit_to):
    """Median, err_plus, err_minus of ``draws`` CONVERTED first -- the
    no-shortcut reference the writer's quantile-end conversion must match."""
    conv = u.Unit(unit_from).to(u.Unit(unit_to), np.asarray(draws))
    q_lo, q_hi = reporting.quantiles(reporting.SIGMA_WIDTHS[1])
    med = np.quantile(conv, 0.5)
    return med, np.quantile(conv, q_hi) - med, med - np.quantile(conv, q_lo)


def _assert_cell(obj, column, draws, unit_from, unit_to):
    med, ep, em = _interval(draws, unit_from, unit_to)
    expect = PosteriorSummary(median=med, err_minus=em, err_plus=ep).format(2)
    assert obj[column] == expect.median, column
    assert obj[column + "err1"] == expect.err_plus, column
    assert obj[column + "err2"] == "-" + expect.err_minus, column


def _write(system, tmp_path):
    path = nea.build_nea_output(system, tmp_path / "toy_nea.csv", "TOY")
    assert path is not None
    return _parse(path)


def test_each_planet_reads_its_own_orbit_element(fit, tmp_path):
    """
    Given planet b on orbit 1 and planet c on orbit 0 (bug class (a)),
    When the NEA file is written,
    Then each planet's orbit columns carry ITS orbit's numbers and its
      planet columns its own element's.
    """
    system, p = fit
    objs = _write(system, tmp_path)

    b, c = objs["TOY b"], objs["TOY c"]
    _assert_cell(b, "pl_orbper", p["orbit.period"].posterior[1], "d", "d")
    _assert_cell(c, "pl_orbper", p["orbit.period"].posterior[0], "d", "d")
    _assert_cell(b, "pl_orbeccen", p["orbit.ecc"].posterior[1], "", "")
    _assert_cell(c, "pl_orbeccen", p["orbit.ecc"].posterior[0], "", "")
    _assert_cell(b, "pl_tranmid", p["orbit.tt0"].posterior[1], "d", "d")
    _assert_cell(
        b,
        "pl_radj",
        p["planet.radius"].posterior[0],
        "jupiterRad",
        "jupiterRad",
    )
    _assert_cell(
        c, "pl_radj", p["planet.radius"].posterior[1], "earthRad", "jupiterRad"
    )


def test_a_missing_cell_never_inherits_its_neighbor(fit, tmp_path, caplog):
    """
    Given cells that follow a filled cell in the map but are not measured
      for this object -- an INACTIVE element (b's K), a non-finite posterior
      (c's fave), a map entry whose Parameter the fit lacks (pl_orbsmax),
      and a planet-only column on no Parameter at all (bug class (b)),
    When the NEA file is written,
    Then those columns are ABSENT, not a copy of the previous row, and only
      the non-finite one warns.
    """
    system, p = fit
    with caplog.at_level(logging.WARNING, logger="exozippy.outputs.nea"):
        objs = _write(system, tmp_path)

    b, c = objs["TOY b"], objs["TOY c"]
    assert "pl_rvamp" not in b
    _assert_cell(c, "pl_rvamp", p["planet.K"].posterior[1], "m/s", "m/s")
    assert "pl_insol" not in c
    _assert_cell(b, "pl_insol", p["planet.fave"].posterior[0], "", "")
    for obj in (b, c):
        assert "pl_orbsmax" not in obj
        assert "pl_eqt" not in obj
    warned = [r.getMessage() for r in caplog.records]
    assert len(warned) == 1 and "planet.c.fave" in warned[0], warned


def test_units_are_converted_through_astropy_per_element(fit, tmp_path):
    """
    Given radius in jupiterRad (b) and earthRad (c), t14 in days, a
      fractional depth and a luminosity in solLum,
    When the NEA file is written,
    Then each lands in the archive's unit, the logarithmic st_lum
      included, with errors equal to those of the converted draws.
    """
    system, p = fit
    objs = _write(system, tmp_path)

    b, c, star = objs["TOY b"], objs["TOY c"], objs["TOY"]
    _assert_cell(
        b, "pl_rade", p["planet.radius"].posterior[0], "jupiterRad", "earthRad"
    )
    _assert_cell(
        c, "pl_rade", p["planet.radius"].posterior[1], "earthRad", "earthRad"
    )
    _assert_cell(b, "pl_trandur", p["planet.t14"].posterior[0], "d", "h")
    _assert_cell(c, "pl_trandep", p["planet.delta"].posterior[1], "", "%")
    _assert_cell(
        star, "st_lum", p["star.luminosity"].posterior, "solLum", "dex(solLum)"
    )
    _assert_cell(star, "st_radv", p["star.rv"].posterior, "m/s", "km/s")
    _assert_cell(star, "st_teff", p["star.teff"].posterior, "K", "K")
    _assert_cell(star, "st_met", p["star.feh"].posterior, "dex", "dex")
    assert star["st_metratio"] == "[Fe/H]"
    assert "st_metratioerr1" not in star
    assert star["host_star"] == "1"


def test_errors_are_one_sigma_whatever_the_run_reports(fit, tmp_path):
    """
    Given a run reporting 95% intervals,
    When the NEA file is written,
    Then its errors are still the 68.27% ones the template states, and the
      run's width is restored afterwards.
    """
    system, p = fit
    with reporting.use_credible_interval(0.95):
        objs = _write(system, tmp_path)
        assert reporting.get_credible_interval() == 0.95

    _assert_cell(objs["TOY"], "st_teff", p["star.teff"].posterior, "K", "K")


def test_a_fixed_value_has_no_errors_and_is_marked(fit, tmp_path):
    """
    Given a star age held fixed at 4.5 Gyr,
    When the NEA file is written,
    Then st_age is 4.5 with blank errors and a comment saying it was fixed.
    """
    system, _ = fit
    objs = _write(system, tmp_path)
    text = (tmp_path / "toy_nea.csv").read_text()

    assert objs["TOY"]["st_age"] == "4.5"
    assert objs["TOY"]["st_ageerr1"] == ""
    assert objs["TOY"]["st_ageerr2"] == ""
    assert "# st_age was held fixed in the fit" in text


def test_round_trip_against_the_results_csv(fit, tmp_path):
    """
    Given the same fit's <prefix>_results.csv,
    When its rows are converted to the archive's units by hand,
    Then every NEA cell whose unit is unchanged equals the results.csv row
      exactly, and every converted one agrees to within its rounding.
    """
    system, p = fit
    csv_path = tmp_path / "toy_results.csv"
    build_csv_output(system, csv_path)
    rows = {
        r[0]: r[1:]
        for r in csv.reader(
            ln for ln in csv_path.read_text().splitlines() if ln[0] != "#"
        )
    }
    objs = _write(system, tmp_path)

    # identity units: the exact strings of results.csv
    value, up, low = rows["orbit.b.period"]
    assert objs["TOY b"]["pl_orbper"] == value
    assert objs["TOY b"]["pl_orbpererr1"] == up
    assert objs["TOY b"]["pl_orbpererr2"] == "-" + low
    value, up, low = rows["star.teff"]
    assert objs["TOY"]["st_teff"] == value
    # a converted one: hours from the days in results.csv
    value, up, low = rows["planet.b.t14"]
    hours = u.day.to(u.hour)
    assert float(objs["TOY b"]["pl_trandur"]) == pytest.approx(
        float(value) * hours, rel=1e-2
    )
    assert float(objs["TOY b"]["pl_trandurerr1"]) == pytest.approx(
        float(up) * hours, rel=5e-2
    )


def test_a_system_with_no_planet_writes_nothing(tmp_path):
    """
    Given a system whose only archive object is a star,
    When build_nea_output runs,
    Then it returns None and writes no file (the template is a planet
      delivery).
    """
    star = _Comp(
        [_param("star.teff", "K", _skewed(5000.0, 10.0, 20.0))],
        [{"kind": "star", "name": "A", "elements": {"star": 0}}],
    )
    out = tmp_path / "none_nea.csv"

    assert nea.build_nea_output(_System([star]), out, "X") is None
    assert not out.exists()


def test_a_host_that_is_not_a_declared_star_raises(tmp_path):
    planet = _Comp(
        [],
        [{"kind": "planet", "name": "b", "elements": {}, "host": "Q"}],
    )
    with pytest.raises(ValueError, match="'Q'"):
        nea.build_nea_output(_System([planet]), tmp_path / "x.csv", "X")


def test_the_shipped_map_names_real_parameters_in_convertible_units():
    """
    Given nea_map.yaml,
    When each entry is checked against its component's defaults.yaml,
    Then the Parameter exists there and its declared unit converts to the
      archive's -- so a renamed parameter cannot leave a column silently
      blank forever.
    """
    nea_map = nea.load_map()
    assert set(nea_map) == {"planet", "star"}
    for entries in nea_map.values():
        for e in entries:
            comp, name = e.parameter.split(".")
            defaults = yaml.safe_load(
                (COMPONENTS_DIR / comp / "defaults.yaml").read_text()
            )[comp]
            assert name in defaults, e.parameter
            declared = u.Unit(defaults[name].get("unit") or "")
            declared.to(e.unit, 1.0)  # raises if not convertible


def test_a_map_listing_a_column_twice_raises(tmp_path):
    bad = tmp_path / "map.yaml"
    bad.write_text(
        "planet:\n"
        "  - {column: pl_orbper, parameter: orbit.period, unit: d}\n"
        "  - {column: pl_orbper, parameter: orbit.period, unit: h}\n"
    )
    with pytest.raises(ValueError, match="listed twice"):
        nea.load_map(bad)
