"""exozippy.utilities.exofast2exozippy: the EXOFASTv2 driver conventions it
must reproduce.

Each test converts a small synthetic driver end to end with ``convert`` and
reads the emitted YAML back:

  - the path idiom every EXOFASTv2 example driver uses (getenv, filepath,
    string concatenation, an ``if n_elements(x) eq 0`` default) and arrays
    of path globs;
  - EXOFASTv2's numbering: transit files in sorted-filename order, bands by
    SORTED unique name, an unsuffixed prior as instance 0;
  - circular=, mistsedfile=, the MIST tracks, the SED floors, and an
    absolute prefix kept out of the EXOFASTv2 fit's own directory;
  - /fitslope and /fitquad as a Taylor orbit (orbit type linear/quadratic),
    and a priors.final's section headers re-pointing priors written for a
    different set of data files;
  - FITDILUTE / SEDDEBLEND and dilute priors, and priorfile LINKS
    (``age_1 age 0``) as params-file links.
"""

import math

import pytest
import yaml

from exozippy.utilities import exofast2exozippy as e2z

_DRIVER = """\
pro fit, maxsteps=maxsteps, outpath=outpath
path = filepath('', root_dir=getenv('E2Z_TEST_ROOT'), subdir=['data'])
if n_elements(outpath) eq 0 then outpath = '/abs/elsewhere/'
exofastv2, nplanets=1, tranpath=[path+'n2020*.dat', path+'n2019*.dat'], $
   rvpath=path+'*.rv', priorfile='fit.priors', mistsedfile=path+'star.sed', $
   prefix=outpath+'run.', circular=[1], teffsedfloor=0.03, $
   fehsedfloor=0.08, maxsteps=maxsteps
end
"""

_PRIORS = """\
teff 5700 100
u1 0.31 0.1
u1_2 0.22 0.1
"""


@pytest.fixture
def converted(tmp_path, monkeypatch):
    """Convert _DRIVER: three transits (two bands on one FLWO night, listed
    by globs in reverse date order), one RV file and a MIST sed file, all
    under $E2Z_TEST_ROOT/data. Returns (config, params, warnings, infos)."""
    return _convert(tmp_path, monkeypatch, _DRIVER)


def _convert(
    tmp_path,
    monkeypatch,
    driver,
    priors=_PRIORS,
    priorfile_override=None,
    sed="J2M 10.0 0.02 0.02\n",
    transit_files=(
        "n20200101.TESS.TESS.dat",
        "n20190101.Sloanz.FLWO.dat",
        "n20190101.Sloang.FLWO.dat",
    ),
    file_text=None,
):
    """Convert ``driver`` against _DRIVER's data files and ``priors``.
    ``file_text`` maps a transit file name to its contents (default: one
    point at 2458484.5)."""
    data = tmp_path / "data"
    data.mkdir()
    for name in transit_files:
        (data / name).write_text(
            (file_text or {}).get(name, "2458484.5 1.0 0.001\n")
        )
    (data / "HIRES.rv").write_text("2458484.5 0.0 5.0\n")
    (data / "star.sed").write_text(sed)
    (tmp_path / "fit.pro").write_text(driver)
    (tmp_path / "fit.priors").write_text(priors)
    monkeypatch.setenv("E2Z_TEST_ROOT", str(tmp_path))
    monkeypatch.setattr(e2z, "WARNINGS", [])
    monkeypatch.setattr(e2z, "INFOS", [])

    out = tmp_path / "out"
    out.mkdir()
    e2z.convert(
        tmp_path / "fit.pro", out, "t", priorfile_override=priorfile_override
    )

    config = yaml.safe_load((out / "t.yaml").read_text())
    params = yaml.safe_load((out / "t.params.yaml").read_text())
    return config, params, list(e2z.WARNINGS), list(e2z.INFOS)


def test_the_example_driver_path_idiom_finds_every_data_file(converted):
    """
    Given a driver that builds its paths with filepath(getenv(...)) and
    string concatenation, and lists its transits as an array of globs,
    When it is converted,
    Then every data file is found and nothing is left unevaluated.
    """
    # ARRANGE
    config, _, warnings, _ = converted

    # ACT
    files = [t["file"] for t in config["transit"]]

    # ASSERT
    assert len(files) == 3
    assert config["rvinstrument"][0]["file"] == "HIRES.rv"
    assert config["sed"]["file"] == "t.sed.yaml"
    assert not [w for w in warnings if "could not evaluate" in w]


def test_transits_are_numbered_in_sorted_filename_order(converted):
    """
    Given transit globs listed in reverse date order,
    When the driver is converted,
    Then the transits come out in sorted-filename order (exofastv2's
    numbering), and two bands on one night are told apart by band.
    """
    # ARRANGE
    config, _, _, _ = converted

    # ACT
    names = [t["name"] for t in config["transit"]]

    # ASSERT
    assert names == [
        "FLWO_UT20190101_Sloang",
        "FLWO_UT20190101_Sloanz",
        "TESS_UT20200101",
    ]


def test_limb_darkening_priors_index_bands_by_sorted_name(converted):
    """
    Given priors u1 (no suffix) and u1_2 over bands Sloang, Sloanz, TESS,
    When the driver is converted,
    Then u1 lands on band 0 and u1_2 on band 2 of the SORTED band list --
    an unsuffixed prior is instance 0, never "every band".
    """
    # ARRANGE
    _, params, _, _ = converted

    # ACT
    u1 = {k: v["mu"] for k, v in params.items() if k.endswith(".u1")}

    # ASSERT
    assert u1 == {"band.Sloang.u1": 0.31, "band.TESS.u1": 0.22}


def test_circular_pins_the_eccentricity_pair_at_zero(converted):
    """
    Given circular=[1],
    When the driver is converted,
    Then orbit.b.secosw and orbit.b.sesinw are both pinned at zero.
    """
    # ARRANGE
    _, params, _, _ = converted

    # ACT
    pins = {k: params[k] for k in ("orbit.b.secosw", "orbit.b.sesinw")}

    # ASSERT
    for fields in pins.values():
        assert fields == {"initval": 0.0, "sigma": 0.0}


def test_mist_driver_gets_an_evolutionary_model_and_sed_floors(converted):
    """
    Given a MIST fit (no /nomist) with mistsedfile=, teffsedfloor= and
    fehsedfloor=,
    When the driver is converted,
    Then the star is mist: True with an evolutionarymodel block, the
    teffsed floor is carried into the sed: block, and fehsedfloor is
    reported as having no EXOZIPPy equivalent.
    """
    # ARRANGE
    config, _, warnings, _ = converted

    # ACT
    evol = config["evolutionarymodel"]

    # ASSERT
    assert config["star"][0]["mist"] is True
    assert evol == [
        {"star": "A", "constrain": ["feh", "radius", "teff", "age"]}
    ]
    assert config["sed"]["teffsedfloor"] == 0.03
    assert "fbolsedfloor" not in config["sed"]
    assert any("fehsedfloor" in w for w in warnings)


def test_an_absolute_prefix_is_kept_out_of_the_exofast_fit_directory(
    converted,
):
    """
    Given a prefix built from the driver's absolute outpath default,
    When the driver is converted,
    Then the EXOZIPPy prefix keeps only the file stem under fitresults/.
    """
    # ARRANGE
    config, _, _, infos = converted

    # ACT
    prefix = config["prefix"]

    # ASSERT
    assert prefix == "fitresults/run"
    assert any("absolute prefix" in i for i in infos)


def test_an_unset_driver_keyword_is_never_concatenated_into_a_path():
    """
    Given a driver keyword with no default (a run-time pass-through),
    When an expression concatenates it with a string,
    Then the expression is reported unevaluated rather than turned into a
    path that starts with the keyword's name.
    """
    # ARRANGE
    variables = {"outpath": e2z._PassThrough("outpath")}
    before = len(e2z.WARNINGS)

    # ACT
    val = e2z._parse_idl_value("outpath+'run.'", variables)

    # ASSERT
    assert val == "outpath+'run.'"
    assert "could not evaluate" in e2z.WARNINGS[-1]
    del e2z.WARNINGS[before:]


def _driver_with(extra):
    """_DRIVER with ``extra`` keywords appended to the exofastv2 call."""
    tail = "fehsedfloor=0.08, maxsteps=maxsteps"
    assert _DRIVER.count(tail) == 1
    return _DRIVER.replace(tail, f"{tail}, {extra}")


def test_fitspline_array_is_per_transit_in_sorted_filename_order(
    tmp_path, monkeypatch
):
    """
    Given fitspline=[0,1,0] and splinespace=0.5 (mkss.pro: per-transit
    arrays, in the sorted-filename order the transits are numbered in),
    When the driver is converted,
    Then only the second file in sorted order (n20190101.Sloanz) gets
    fitspline: true and splinespace: 0.5, and fitspline is no longer
    reported as untranslated.
    """
    # ARRANGE / ACT
    config, _, warnings, _ = _convert(
        tmp_path,
        monkeypatch,
        _driver_with("fitspline=[0,1,0], splinespace=0.5"),
    )

    # ASSERT
    by_file = {t["file"]: t for t in config["transit"]}
    assert by_file["n20190101.Sloanz.FLWO.dat"]["fitspline"] is True
    assert by_file["n20190101.Sloanz.FLWO.dat"]["splinespace"] == 0.5
    for name in ("n20190101.Sloang.FLWO.dat", "n20200101.TESS.TESS.dat"):
        assert "fitspline" not in by_file[name]
        assert "splinespace" not in by_file[name]
    assert not any("fitspline" in w or "splinespace" in w for w in warnings)


def test_fitspline_flag_applies_to_every_transit(tmp_path, monkeypatch):
    """
    Given the scalar flag /fitspline and no splinespace,
    When the driver is converted,
    Then every transit gets fitspline: true and no splinespace key (the
    component's default is EXOFASTv2's 0.75 d).
    """
    config, _, _, _ = _convert(
        tmp_path, monkeypatch, _driver_with("/fitspline")
    )
    assert [t.get("fitspline") for t in config["transit"]] == [True] * 3
    assert not any("splinespace" in t for t in config["transit"])


def test_splinespace_without_fitspline_is_moot(tmp_path, monkeypatch):
    """
    Given splinespace=0.5 but no fitspline,
    When the driver is converted,
    Then no transit gets either key and the conversion says it was moot.
    """
    config, _, _, infos = _convert(
        tmp_path, monkeypatch, _driver_with("splinespace=0.5")
    )
    assert not any(
        "fitspline" in t or "splinespace" in t for t in config["transit"]
    )
    assert any("splinespace=0.5" in i and "moot" in i for i in infos)


@pytest.mark.parametrize(
    "extra, key",
    [
        ("fitspline=dofit", "fitspline"),
        ("fitspline=[0,dofit,0]", "fitspline"),
        ("/fitspline, splinespace=ss", "splinespace"),
    ],
)
def test_unevaluable_fitspline_value_raises(tmp_path, monkeypatch, extra, key):
    """
    Given a fitspline or splinespace the converter cannot evaluate (an
    undefined IDL variable, kept as a string),
    When the driver is converted,
    Then the conversion raises naming the keyword, instead of a truthy
    string silently turning the spline on (fitspline) or a bare float()
    ValueError (splinespace).
    """
    with pytest.raises(ValueError, match=rf"^{key}="):
        _convert(tmp_path, monkeypatch, _driver_with(extra))


def test_fitspline_length_mismatch_raises(tmp_path, monkeypatch):
    """
    Given fitspline=[0,1] for three transit files,
    When the driver is converted,
    Then the conversion raises naming the keyword and both counts.
    """
    with pytest.raises(ValueError, match=r"fitspline=.*2 entries for 3"):
        _convert(tmp_path, monkeypatch, _driver_with("fitspline=[0,1]"))


# ---------------------------------------------------------------------------
# /fitslope, /fitquad -> a Taylor orbit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "flag, otype",
    [("/fitslope", "constant_acceleration"), ("/fitquad", "constant_jerk")],
)
def test_an_rv_trend_becomes_a_taylor_orbit(
    tmp_path, monkeypatch, flag, otype
):
    """
    Given /fitslope (or /fitquad), an RVEPOCH, and slope/quad priors,
    When the driver is converted,
    Then a `trend` orbit of type linear (quadratic) is added with the star as
      its primary and RVEPOCH as its epoch, the slope prior lands on
      orbit.trend.gammadot unchanged, and the quad prior on gammaddot at
      TWICE its value -- EXOFASTv2's QUAD is the coefficient of (t - t0)^2,
      gammaddot the second derivative.  Nothing is warned about.
    """
    priors = _PRIORS + "slope -1.5\nquad 0.002 0.001\n"
    config, params, warnings, _ = _convert(
        tmp_path,
        monkeypatch,
        _driver_with(f"{flag}, rvepoch=2458500.0"),
        priors=priors,
    )
    trend = config["orbit"][-1]
    assert trend == {
        "name": "trend",
        "type": otype,
        "primary": ["A"],
        "epoch": 2458500.0,
    }
    assert params["orbit.trend.gammadot"] == {"initval": -1.5}
    assert params["orbit.trend.gammaddot"] == {
        "initval": 0.004,
        "mu": 0.004,
        "sigma": 0.002,
    }
    assert not [w for w in warnings if "slope" in w or "quad" in w]


def test_an_rv_trend_without_rvs_is_moot(tmp_path, monkeypatch):
    """
    Given /fitslope but no RV files,
    Then no trend orbit is emitted, and the note says why.
    """
    driver = _driver_with("/fitslope").replace("rvpath=path+'*.rv', ", "")
    config, _, _, infos = _convert(tmp_path, monkeypatch, driver)
    assert [o["name"] for o in config["orbit"]] == ["b"]
    assert any("moot" in i and "fitslope" in i for i in infos)


# ---------------------------------------------------------------------------
# A priors.final's section headers outrank a stale _N index
# ---------------------------------------------------------------------------

# Written by a run on ONLY the TESS file and one FLWO band: its transit 0 is
# TESS and its band 0 is TESS, while this conversion numbers the TESS file 2
# and the TESS band 2 (Sloang, Sloanz, TESS sorted).
_STALE_PRIORS = """\
teff 5700 100
# TESS
u1_0 0.31 0.1
# TESS UT 2020-01-01 (TESS)
variance_0 1e-6
# FLWO UT 2019-01-02 (z')
f0_1 1.001
"""


def test_section_headers_re_point_stale_indices(tmp_path, monkeypatch):
    """
    Given a priors.final whose _N indices were written for another file
      set, with EXOFASTv2's own section headers,
    When it is converted,
    Then each prior lands on the instance its header NAMES (the TESS band,
      the TESS transit) -- not on whatever this conversion numbers _N --
      and a prior whose header names a dataset this conversion lacks is
      dropped with a warning instead of landing on an unrelated file.
    """
    _, params, warnings, infos = _convert(
        tmp_path, monkeypatch, _DRIVER, priors=_STALE_PRIORS
    )
    assert params["band.TESS.u1"]["mu"] == 0.31
    assert "band.Sloang.u1" not in params
    assert "transit.TESS_UT20200101.jitter_variance" in params
    assert not any(k.endswith(".baseline") for k in params)
    assert any("re-pointed" in i for i in infos)
    assert any("names no transit" in w for w in warnings)


def test_a_transit_header_is_matched_on_its_band(tmp_path, monkeypatch):
    """
    Given priors under '# FLWO UT 2019-01-01 (z')' -- the second of two
      FLWO files from that night (Sloang is transit 0, Sloanz transit 1),
      written with the index of the first,
    When it is converted,
    Then they land on the z' file, not on the first FLWO file of the night.
    """
    priors = "teff 5700 100\n# FLWO UT 2019-01-01 (z')\nf0_0 1.003\n"
    _, params, _, _ = _convert(tmp_path, monkeypatch, _DRIVER, priors=priors)
    assert (
        params["transit.FLWO_UT20190101_Sloanz.baseline"]["initval"] == 1.003
    )
    assert "transit.FLWO_UT20190101_Sloang.baseline" not in params


def test_a_transit_header_whose_band_matches_no_file_drops_the_prior(
    tmp_path, monkeypatch
):
    """
    Given a prior under '# FLWO UT 2019-01-01 (r')' -- FLWO observed that
      night, but in g' and z' only,
    When it is converted,
    Then the prior is dropped with a "names no transit" warning rather
      than landing on either FLWO file of the night.
    """
    priors = "teff 5700 100\n# FLWO UT 2019-01-01 (r')\nf0_0 1.003\n"
    _, params, warnings, _ = _convert(
        tmp_path, monkeypatch, _DRIVER, priors=priors
    )
    assert not any(k.endswith(".baseline") for k in params)
    assert any("names no transit" in w for w in warnings)


# Two files from one telescope, night AND band: one header names both.
_TWIN_FILES = (
    "n20200101.TESS.TESS.dat",
    "n20190101.Sloanz.FLWO.a.dat",
    "n20190101.Sloanz.FLWO.b.dat",
)
_TWIN_A = "transit.FLWO_UT20190101_Sloanz.baseline"
_TWIN_B = "transit.FLWO_UT20190101_Sloanz_1.baseline"


def _ambiguity_warnings(warnings):
    return [w for w in warnings if "names 2 transits" in w]


def test_an_ambiguous_transit_header_keeps_a_matching_index(
    tmp_path, monkeypatch
):
    """
    Given two FLWO z' files from one night (transits 0 and 1) and a prior
      f0_1 under their shared header '# FLWO UT 2019-01-01 (z')',
    When it is converted,
    Then the prior stays on transit 1 -- its own index is one of the
      files the header names -- and a warning names both candidates.
    """
    priors = "teff 5700 100\n# FLWO UT 2019-01-01 (z')\nf0_1 1.003\n"
    _, params, warnings, infos = _convert(
        tmp_path,
        monkeypatch,
        _DRIVER,
        priors=priors,
        transit_files=_TWIN_FILES,
    )
    assert params[_TWIN_B]["initval"] == 1.003
    assert _TWIN_A not in params
    assert not any("re-pointed" in i for i in infos)
    (w,) = _ambiguity_warnings(warnings)
    assert "assigned to transit 1 (FLWO_UT20190101_Sloanz_1)" in w
    assert "transit 0 (FLWO_UT20190101_Sloanz)" in w


def test_an_ambiguous_transit_header_writes_the_other_candidate_commented(
    tmp_path, monkeypatch
):
    """
    Given two FLWO z' files from one night (transits 0 and 1) and a prior
      f0_2 under their shared header -- an index that is neither,
    When it is converted,
    Then the prior lands on the first candidate (transit 0), a warning
      names both, and the params file carries the same entry for transit 1
      commented out directly after the active one.
    """
    priors = "teff 5700 100\n# FLWO UT 2019-01-01 (z')\nf0_2 1.003\n"
    _, params, warnings, _ = _convert(
        tmp_path,
        monkeypatch,
        _DRIVER,
        priors=priors,
        transit_files=_TWIN_FILES,
    )
    assert params[_TWIN_A]["initval"] == 1.003
    assert _TWIN_B not in params
    (w,) = _ambiguity_warnings(warnings)
    assert "assigned to transit 0 (FLWO_UT20190101_Sloanz)" in w
    assert "transit 1 (FLWO_UT20190101_Sloanz_1)" in w
    text = (tmp_path / "out" / "t.params.yaml").read_text()
    active = text.index(f"\n{_TWIN_A}:\n  initval: 1.003\n")
    commented = text.index(f"\n# {_TWIN_B}:\n#   initval: 1.003\n")
    assert active < commented
    assert "\n\n" not in text[active + 1 : commented]


def test_sed_star_columns_become_blends_and_contrasts(tmp_path, monkeypatch):
    """
    Given a two-star sed file with readsedfile.pro's star column -- '0,1'
      (both stars blended) and '0-1' (a contrast, star 0 minus star 1) --
    When it is converted,
    Then the blend row is pos: [A, B] and the contrast row pos: [A],
      neg: [B]; neither is left without a photType, which would fit the
      contrast's -3.3 as an apparent magnitude.
    """
    _convert(
        tmp_path,
        monkeypatch,
        _driver_with("nstars=2"),
        sed="J2M 10.0 0.02 0.02 0,1\nI -3.3 0.1 0.1 0-1\n",
    )
    rows = yaml.safe_load((tmp_path / "out" / "t.sed.yaml").read_text())[
        "filters"
    ]
    assert [r["photType"] for r in rows] == [
        {"pos": ["A", "B"]},
        {"pos": ["A"], "neg": ["B"]},
    ]
    assert rows[1]["mag"] == -3.3


def test_an_unreadable_sed_star_column_drops_the_row(tmp_path, monkeypatch):
    _, _, warnings, _ = _convert(
        tmp_path,
        monkeypatch,
        _driver_with("nstars=2"),
        sed="J2M 10.0 0.02 0.02 0,1\nI -3.3 0.1 0.1 0-1-2\n",
    )
    rows = yaml.safe_load((tmp_path / "out" / "t.sed.yaml").read_text())[
        "filters"
    ]
    assert len(rows) == 1
    assert any("row dropped" in w for w in warnings)


def test_priorfile_override_replaces_the_drivers(tmp_path, monkeypatch):
    """
    Given --priorfile naming another file,
    When the driver is converted,
    Then that file's priors are used, and the note says which file won.
    """
    other = tmp_path / "run.priors.final"
    other.write_text("teff 6100 80\n")
    _, params, _, infos = _convert(
        tmp_path, monkeypatch, _DRIVER, priorfile_override=other
    )
    assert params["star.A.teff"]["mu"] == 6100
    assert any("--priorfile" in i for i in infos)


def test_multi_planet_conversions_point_each_planet_at_its_orbit(
    tmp_path, monkeypatch
):
    """
    Given nplanets=2,
    Then each planet is named by its own orbit block's companion group --
      the one spelling of membership; the planet blocks carry no index.
    """
    driver = _DRIVER.replace("nplanets=1", "nplanets=2").replace(
        "circular=[1]", "circular=[1,0]"
    )
    config, _, _, _ = _convert(tmp_path, monkeypatch, driver)
    assert config["planet"] == [{"name": "b"}, {"name": "c"}]
    groups = [
        (o["name"], o["primary"], o["companion"]) for o in config["orbit"]
    ]
    host = config["star"][0]["name"]
    assert groups == [("b", [host], ["b"]), ("c", [host], ["c"])]


# --------------------------------------------------------------------------
# The Claret limb-darkening prior -> band.star_constrains_ld (opt-in).
# --------------------------------------------------------------------------
def test_the_claret_prior_is_written_as_an_explicit_tie_on_every_band(
    converted,
):
    """
    Given a driver without /noclaret (EXOFASTv2 applies the Claret prior to
    every transit band),
    When it is converted,
    Then every band block carries star_constrains_ld: true -- EXOZIPPy's tie
    is opt-in, so the conversion must say so -- and the old "not
    implemented" warning is gone.
    """
    config, _, warnings, _ = converted

    assert config["band"]
    assert all(b["star_constrains_ld"] is True for b in config["band"])
    assert not any("Claret" in w for w in warnings)


def test_noclaret_turns_the_tie_off_explicitly(tmp_path, monkeypatch):
    """
    Given /noclaret,
    When the driver is converted,
    Then every band block writes star_constrains_ld: false -- the tie is on
    by default, as in EXOFASTv2, so /noclaret must be said -- and the choice
    is reported.
    """
    config, _, _, infos = _convert(
        tmp_path, monkeypatch, _driver_with("/noclaret")
    )

    assert config["band"]
    assert all(b["star_constrains_ld"] is False for b in config["band"])
    assert any("/noclaret" in i for i in infos)


def test_a_host_outside_the_tables_gets_the_tie_off_with_a_reason(
    tmp_path, monkeypatch
):
    """
    Given a driver without /noclaret whose host starts at Teff 3200 K,
    below the Claret tables' 3500 K,
    When it is converted,
    Then every band is written star_constrains_ld: false (the tie would
    raise at startup) and the conversion warns, naming the band.
    """
    config, _, warnings, _ = _convert(
        tmp_path, monkeypatch, _DRIVER, priors="teff 3200 100\n"
    )

    assert all(b["star_constrains_ld"] is False for b in config["band"])
    assert any(
        "teff = 3200" in w and "star_constrains_ld: false" in w
        for w in warnings
    )


# Transits in sorted-filename order: 0 FLWO Sloang, 1 FLWO Sloanz, 2 TESS.
_FLWO_G = "transit.FLWO_UT20190101_Sloang"
_FLWO_Z = "transit.FLWO_UT20190101_Sloanz"
_TESS = "transit.TESS_UT20200101"


def test_fitdilute_and_a_dilute_prior_translate(tmp_path, monkeypatch):
    """
    Given fitdilute=[0,0,1] and a 'dilute_2 0 0.02' prior on one star,
    When the driver is converted,
    Then only the TESS file fits its dilution, the prior lands on it as a
      Gaussian, no seddeblend is written (one star) and nothing about
      dilution is reported as untranslated.
    """
    config, params, warnings, _ = _convert(
        tmp_path,
        monkeypatch,
        _driver_with("fitdilute=[0,0,1]"),
        priors=_PRIORS + "dilute_2 0 0.02\n",
    )
    by_name = {t["name"]: t for t in config["transit"]}
    assert by_name["TESS_UT20200101"]["fitdilute"] is True
    assert "fitdilute" not in by_name["FLWO_UT20190101_Sloang"]
    assert all("seddeblend" not in t for t in config["transit"])
    assert params[f"{_TESS}.dilute"] == {
        "initval": 0.0,
        "mu": 0.0,
        "sigma": 0.02,
    }
    assert not any("dilut" in w for w in warnings)


def test_a_dilute_prior_on_an_unfit_transit_is_dropped(tmp_path, monkeypatch):
    _, params, warnings, _ = _convert(
        tmp_path, monkeypatch, _DRIVER, priors=_PRIORS + "dilute_0 0 0.02\n"
    )
    assert f"{_FLWO_G}.dilute" not in params
    assert any("does not fit its dilution" in w for w in warnings)


_LINKED_PRIORS = """\
# star 0
age 4.4
# star 1
age_1 age 0
initfeh_1 initfeh_0 0.1
# TESS UT 2020-01-01 (TESS)
variance_2 1e-6

dilute_0 0 0.02
dilute_1 dilute_0 0
"""


def test_priorfile_links_become_params_links(tmp_path, monkeypatch):
    """
    Given two stars, fitdilute=[1,1,0] and EXOFASTv2's linked prior lines
      ('age_1 age 0', 'initfeh_1 initfeh_0 0.1', 'dilute_1 dilute_0 0'),
      the dilute block after a blank line below a transit's section,
    When the driver is converted,
    Then width 0 is a hard link, width > 0 a soft link, the blank line
      keeps the dilute lines from being re-pointed onto the TESS file, and
      no file gets seddeblend (EXOFASTv2 did not deblend).
    """
    config, params, warnings, _ = _convert(
        tmp_path,
        monkeypatch,
        _driver_with("nstars=2, fitdilute=[1,1,0]"),
        priors=_LINKED_PRIORS,
    )
    assert params["star.B.age"] == {"initval": "star.A.age", "sigma": 0.0}
    assert params["star.B.initfeh"] == {
        "initval": "star.A.initfeh",
        "sigma": 0.1,
    }
    assert params[f"{_FLWO_G}.dilute"]["sigma"] == 0.02
    assert params[f"{_FLWO_Z}.dilute"] == {
        "initval": f"{_FLWO_G}.dilute",
        "sigma": 0.0,
    }
    assert f"{_TESS}.dilute" not in params
    assert all("seddeblend" not in t for t in config["transit"])
    assert not any("not understood" in w for w in warnings)


_BOUND_PRIORS = """\
# star 0
age 4.4
# star 1
initfeh_1 initfeh_0 0
age_1 age_0 0
Av_1 Av_0 0
distance_1 distance_0 0
"""


def test_a_bound_companion_becomes_a_static_orbit(tmp_path, monkeypatch):
    """
    Given EXOFASTv2's bound-companion spelling -- star 1's distance,
    initfeh, age and Av hard-linked (width 0) to star 0's,
    When the driver is converted,
    Then the pair is a `type: static` orbit A-B (whose groups link exactly
      those parameters, orbit.md) and none of the four is written as a
      params-file link on star B, with no warning.
    """
    config, params, warnings, _ = _convert(
        tmp_path,
        monkeypatch,
        _driver_with("nstars=2"),
        priors=_BOUND_PRIORS,
    )
    static = [o for o in config["orbit"] if o.get("type") == "static"]
    assert static == [
        {"name": "AB", "type": "static", "primary": ["A"], "companion": ["B"]}
    ]
    for param in ("initfeh", "age", "av", "distance"):
        assert f"star.B.{param}" not in params
    assert not any("static orbit" in w for w in warnings)


def test_a_static_orbit_warns_about_a_tie_exofast_did_not_make(
    tmp_path, monkeypatch
):
    """
    Given star 1's distance hard-linked to star 0's but its age left free,
    When the driver is converted,
    Then it is still a static orbit (bound means one distance) and a warning
      names the age tie the orbit adds.
    """
    priors = _BOUND_PRIORS.replace("age_1 age_0 0\n", "")
    config, params, warnings, _ = _convert(
        tmp_path, monkeypatch, _driver_with("nstars=2"), priors=priors
    )
    assert any(o.get("type") == "static" for o in config["orbit"])
    assert any("star.B.age" in w and "left age free" in w for w in warnings)


def test_a_start_only_distance_link_is_not_a_bound_pair(tmp_path, monkeypatch):
    """
    Given star 1's distance linked to star 0's as a START only (no width:
      an unbound neighbor started at the host's distance),
    When the driver is converted,
    Then no orbit pairs them and the link is kept as written.
    """
    priors = "distance_1 distance_0\n"
    config, params, _, _ = _convert(
        tmp_path, monkeypatch, _driver_with("nstars=2"), priors=priors
    )
    assert not any(o.get("type") == "static" for o in config["orbit"])
    assert params["star.B.distance"] == {"initval": "star.A.distance"}


def test_seddeblend_rows_are_stars(tmp_path, monkeypatch):
    """
    Given seddeblend=[[1,1,1],[1,0,1]] (IDL: one inner list per STAR, so
      transits 0 and 2 blend both stars, transit 1 only star A),
    When the driver is converted,
    Then transits 0 and 2 deblend [A, B] and transit 1, with no companion,
      gets no seddeblend.
    """
    config, _, _, _ = _convert(
        tmp_path,
        monkeypatch,
        _driver_with("nstars=2, seddeblend=[[1,1,1],[1,0,1]]"),
    )
    deb = [t.get("seddeblend") for t in config["transit"]]
    assert deb == [["A", "B"], None, ["A", "B"]]


def test_a_band_name_fitdilute_fits_only_that_band(tmp_path, monkeypatch):
    """
    Given fitdilute=['TESS'] (the band-name spelling),
    When the driver is converted,
    Then only the TESS transit fits its dilution: the converter translates
      the intent, not mkss.pro's keyword_set(['TESS']) = 1, which fits
      every transit's.
    """
    config, _, _, infos = _convert(
        tmp_path, monkeypatch, _driver_with("fitdilute=['TESS']")
    )
    fit = {t["band"]: t.get("fitdilute", False) for t in config["transit"]}
    assert fit.pop("TESS") is True
    assert fit and not any(fit.values())
    assert any("TESS transits only" in i for i in infos)


def test_exptime_in_minutes_becomes_exptime_s_in_seconds(
    tmp_path, monkeypatch
):
    """
    Given exptime=[30,2,1] and ninterp=[10,1,1] (EXOFASTv2: MINUTES, one
    entry per transit in sorted-filename order),
    When the driver is converted,
    Then each transit gets exptime_s in SECONDS (1800, 120, 60) beside its
    ninterp, and no transit carries the retired minutes key exptime: --
    the unit is converted at the boundary, so no minutes value can reach a
    config that reads seconds.
    """
    config, _, _, _ = _convert(
        tmp_path,
        monkeypatch,
        _driver_with("exptime=[30,2,1], ninterp=[10,1,1]"),
    )

    by_file = {t["file"]: t for t in config["transit"]}
    # sorted-filename order: Sloang, Sloanz, TESS
    assert by_file["n20190101.Sloang.FLWO.dat"]["exptime_s"] == 1800.0
    assert by_file["n20190101.Sloanz.FLWO.dat"]["exptime_s"] == 120.0
    assert by_file["n20200101.TESS.TESS.dat"]["exptime_s"] == 60.0
    assert by_file["n20190101.Sloang.FLWO.dat"]["ninterp"] == 10
    assert not any("exptime" in t for t in config["transit"])


def test_longcadence_is_keplers_exposure_in_seconds(tmp_path, monkeypatch):
    """
    Given /longcadence (mkss.pro: exptime 29.425 min, ninterp 10 everywhere),
    When the driver is converted,
    Then every transit gets exptime_s: 1765.5 and ninterp: 10.
    """
    config, _, _, _ = _convert(
        tmp_path, monkeypatch, _driver_with("/longcadence")
    )

    assert [t["exptime_s"] for t in config["transit"]] == [1765.5] * 3
    assert [t["ninterp"] for t in config["transit"]] == [10] * 3


def test_a_longcadence_array_is_per_transit(tmp_path, monkeypatch):
    """
    Given longcadence=[0,0,1] (NTRANSITS, sorted-filename order),
    When the driver is converted,
    Then only the last file is smeared: a list is truthy whatever it holds,
      so the 1-minute files used to be averaged over 30 minutes as well.
    """
    config, _, _, _ = _convert(
        tmp_path, monkeypatch, _driver_with("longcadence=[0,0,1]")
    )

    by_file = {t["file"]: t for t in config["transit"]}
    assert by_file["n20200101.TESS.TESS.dat"]["exptime_s"] == 1765.5
    assert by_file["n20200101.TESS.TESS.dat"]["ninterp"] == 10
    for name in ("n20190101.Sloang.FLWO.dat", "n20190101.Sloanz.FLWO.dat"):
        assert "exptime_s" not in by_file[name]
        assert "ninterp" not in by_file[name]


def test_a_noclaret_array_is_per_transit(tmp_path, monkeypatch):
    """
    Given noclaret=[0,1,0] (NTRANSITS, sorted-filename order),
    When the driver is converted,
    Then only the second file's band loses the Claret tie.
    """
    config, _, _, _ = _convert(
        tmp_path, monkeypatch, _driver_with("noclaret=[0,1,0]")
    )

    assert {b["name"]: b["star_constrains_ld"] for b in config["band"]} == {
        "Sloang": True,
        "Sloanz": False,
        "TESS": True,
    }


@pytest.mark.parametrize("flag", ["/nomist", "nomist=1", "nomist=[1,1]"])
def test_a_scalar_star_flag_covers_every_star(tmp_path, monkeypatch, flag):
    """
    Given /nomist on a two-star fit (mkss.pro: "if set as a keyword, disable
      for all stars"),
    When the driver is converted,
    Then neither star is put on MIST tracks; only the first used to be freed.
    """
    config, _, _, _ = _convert(
        tmp_path, monkeypatch, _driver_with(f"nstars=2, {flag}")
    )

    assert [s["mist"] for s in config["star"]] == [False, False]
    assert "evolutionarymodel" not in config


def test_an_unevaluable_exptime_raises(tmp_path, monkeypatch):
    """
    Given exptime=myexp, a driver variable the converter cannot evaluate,
    When the driver is converted,
    Then it raises naming exptime, rather than writing a value whose unit
    and size are unknown.
    """
    with pytest.raises(ValueError, match="exptime"):
        _convert(tmp_path, monkeypatch, _driver_with("exptime=myexp"))


# ---------------------------------------------------------------------------
# Per-epoch offsets: TTVS / TIVS / TDELTAVS and the ttv_N/tiv_N/tdeltav_N
# priors (components/planet/ttv.md, "The EXOFASTv2 converter")
# ---------------------------------------------------------------------------

# tc and period starts that put the FLWO night (2458484.5) at epoch 0 and
# spread the TESS file over epochs 365..367.
_EPHEM = "tc 2458484.5 0.01\nperiod 1.0 0.001\n"
_TESS_3 = "".join(f"{2458484.5 + e} 1.0 0.001\n" for e in (365, 366, 367))
_FILES = {"n20200101.TESS.TESS.dat": _TESS_3}


def _epoch_convert(tmp_path, monkeypatch, extra, priors=""):
    return _convert(
        tmp_path,
        monkeypatch,
        _driver_with(extra),
        priors=_PRIORS + _EPHEM + priors,
        file_text=_FILES,
    )


def test_a_one_transit_file_maps_its_ttv_one_to_one(tmp_path, monkeypatch):
    """
    Given ttvs=[1,0,0] (the FLWO g file, one transit, epoch 0) and the
      prior 'ttv_0 0.001 0.002',
    When the driver is converted,
    Then planet b gets ttv: true with ttv_epochs: [0], the prior lands on
      planet.b.ttv_0 unchanged (days are days), and ttvs is no longer
      reported as untranslated.
    """
    config, params, warnings, _ = _epoch_convert(
        tmp_path, monkeypatch, "ttvs=[1,0,0]", "ttv_0 0.001 0.002\n"
    )
    (planet,) = config["planet"]
    assert planet["ttv"] is True
    assert planet["ttv_epochs"] == [0]
    assert params["planet.b.ttv_0"] == {
        "initval": 0.001,
        "mu": 0.001,
        "sigma": 0.002,
    }
    assert not any("ttv" in w for w in warnings)


def test_a_multi_transit_file_gets_one_offset_per_epoch_and_warns(
    tmp_path, monkeypatch
):
    """
    Given ttvs=[0,0,1] on the TESS file, whose points fall on epochs 365,
      366 and 367, and a 'ttv_2' prior on it,
    When the driver is converted,
    Then the three epochs are listed, a warning says EXOFASTv2 gave the
      file one TTV where EXOZIPPy gives each epoch its own, and the prior
      is dropped (it has no single epoch) with a warning.
    """
    config, params, warnings, _ = _epoch_convert(
        tmp_path, monkeypatch, "ttvs=[0,0,1]", "ttv_2 0.0 0.01\n"
    )
    assert config["planet"][0]["ttv_epochs"] == [365, 366, 367]
    assert any("spans epochs [365, 366, 367]" in w for w in warnings)
    assert any("'ttv_2' dropped" in w for w in warnings)
    assert not any(k.startswith("planet.b.ttv") for k in params)


def test_every_file_flagged_leaves_the_epoch_list_out(tmp_path, monkeypatch):
    """
    Given the scalar tdeltavs=1 (every transit file),
    When the driver is converted,
    Then planet b gets tdeltav: true and NO tdeltav_epochs, so every
      observed epoch carries one (and EXOZIPPy projects out the mean).
    """
    config, _, _, _ = _epoch_convert(tmp_path, monkeypatch, "tdeltavs=1")
    planet = config["planet"][0]
    assert planet["tdeltav"] is True
    assert "tdeltav_epochs" not in planet


def test_tiv_and_tdeltav_priors_convert_to_cosi_and_depth(
    tmp_path, monkeypatch
):
    """
    Given tivs and tdeltavs on the FLWO g file, the starts cosi 0.05 and
      p 0.1, and the priors 'tiv_0 0.01 0.002' (radians added to i, as
      EXOFASTv2 does) and 'tdeltav_0 0.005 0.001' (added to Rp/R*, as
      exofast_chi2v2.pro does despite the name),
    When the driver is converted,
    Then planet.b.tiv_0 is cos(i + 0.01) - cos(i) with the width scaled by
      |sin(i + tiv)|, and planet.b.tdeltav_0 is (p + 0.005)^2 - p^2 with
      the width scaled by 2(p + tdeltav).
    """
    _, params, _, _ = _epoch_convert(
        tmp_path,
        monkeypatch,
        "tivs=[1,0,0], tdeltavs=[1,0,0]",
        "cosi 0.05\np 0.1\ntiv_0 0.01 0.002\ntdeltav_0 0.005 0.001\n",
    )
    inc = math.acos(0.05)
    tiv = params["planet.b.tiv_0"]
    assert tiv["mu"] == pytest.approx(math.cos(inc + 0.01) - 0.05, rel=1e-12)
    assert tiv["sigma"] == pytest.approx(
        0.002 * abs(math.sin(inc + 0.01)), rel=1e-12
    )
    tdv = params["planet.b.tdeltav_0"]
    assert tdv["mu"] == pytest.approx(0.105**2 - 0.1**2, rel=1e-12)
    assert tdv["sigma"] == pytest.approx(0.001 * 2 * 0.105, rel=1e-12)


def test_a_tiv_prior_without_an_inclination_start_is_dropped(
    tmp_path, monkeypatch
):
    """
    Given a tiv_0 prior but no cosi/inclination start to convert it at,
    When the driver is converted,
    Then the prior is dropped with a warning naming the missing start.
    """
    _, params, warnings, _ = _epoch_convert(
        tmp_path, monkeypatch, "tivs=[1,0,0]", "tiv_0 0.01 0.002\n"
    )
    assert "planet.b.tiv_0" not in params
    assert any("'tiv_0' dropped" in w and "cosi" in w for w in warnings)


def test_a_zero_width_offset_prior_leaves_its_epoch_out(tmp_path, monkeypatch):
    """
    Given ttvs=[1,0,1] and 'ttv_0 0 0' (EXOFASTv2: that file's TTV pinned
      at zero),
    When the driver is converted,
    Then epoch 0 is left out of ttv_epochs (EXOZIPPy's equivalent of a
      zero pin) and no params entry pins a derived offset.
    """
    config, params, _, _ = _epoch_convert(
        tmp_path, monkeypatch, "ttvs=[1,0,1]", "ttv_0 0 0\n"
    )
    assert config["planet"][0]["ttv_epochs"] == [365, 366, 367]
    assert "planet.b.ttv_0" not in params


def test_two_files_on_one_transit_share_one_offset(tmp_path, monkeypatch):
    """
    Given ttvs=[1,1,0] on the two FLWO files of one night (both epoch 0)
      and a ttv prior on each,
    When the driver is converted,
    Then epoch 0 gets one offset, the first prior is kept, and the second
      is dropped with a warning that names the shared epoch.
    """
    _, params, warnings, _ = _epoch_convert(
        tmp_path,
        monkeypatch,
        "ttvs=[1,1,0]",
        "ttv_0 0.001 0.002\nttv_1 0.003 0.002\n",
    )
    assert params["planet.b.ttv_0"]["mu"] == 0.001
    assert any("'ttv_1' dropped" in w and "epoch 0" in w for w in warnings)


def test_a_misshapen_ttvs_array_raises(tmp_path, monkeypatch):
    """
    Given ttvs with two entries for three transit files,
    When the driver is converted,
    Then it raises, as EXOFASTv2 refuses to start.
    """
    with pytest.raises(ValueError, match="NTRANSITS x NPLANETS"):
        _epoch_convert(tmp_path, monkeypatch, "ttvs=[1,0]")
